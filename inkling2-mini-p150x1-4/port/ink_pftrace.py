"""bsfp4 TR4: traced prefill chunks (local visits traced, the 8 global visits eager; Prefill subclass).

A chunk with p0 >= WIN and a full M rows has the class (M, p0 % WIN): every local visit's ops and shapes depend only on
that class (ring slot of the chunk, A = WIN, KVPF's (p0 / 32) % slots), so each local visit is captured once per class
as its own trace (its controller inputs mlist + layer()). Before the capture the visit runs once eagerly (so every
cached constant is uploaded outside the capture), its mutable state (K / V ring caches, conv histories) is restored,
the capture records it and one replay computes it. Replays of later chunks of the class write only the device inputs:
the embedding-normed h of the chunk and the eager global visits' outputs are copied into the tensors the traces read
(pins), (the local band index table is constant per class). Every tensor a trace reads stays alive (st["keep"]); its freed intermediates are reused by later
allocations, so no eager tensor survives a replay (_fresh before every eager part; pins are written before they are
read in every chunk, and only traces of the chunk's own class replay in it).
Chunks with p0 < WIN, partial chunks, record / all_logits runs stay eager. INK_PFT=0: all eager."""
import math
import os, time
import torch
import ttnn
import ink_w as W
from ink_tt import BF16, F32, TILE
from ink_prefill import Prefill, RM


def _tensors(o, out, seen):
    if isinstance(o, ttnn.Tensor):
        if id(o) not in seen:
            seen.add(id(o))
            out.append(o)
    elif isinstance(o, dict):
        for v in o.values():
            _tensors(v, out, seen)
    elif isinstance(o, (list, tuple)):
        for v in o:
            _tensors(v, out, seen)


class PrefillT(Prefill):
    ROWS = False
    def __init__(self, m):
        super().__init__(m)
        self.TI = {}           # M -> {p0 % WIN: local band table} (made before the first capture of M)
        self.T = {}            # class -> {"trace": {v: id}, "out": {v: h}, "blk": {v: block_in}, "pin": {name: t}, "keep": [...]}
        self.tstats = {"eager": 0, "capture": 0, "replay": 0}
        self.split_v = set(int(x) for x in os.environ.get("PFT_SPLIT", "").split(",") if x)   # timing probe only
        self.TF = {}           # (M, p0) -> (local, global) index tables of a first chunk (p0 < WIN), made before any capture
        self.TG = {}           # global-visit traces: (M, p0 % WIN, bucket, v) -> (trace id, out)
        self.GB = {}           # (M, bucket) -> the global index table of that bucket's geometry (made before any capture)
        self._taup = {}        # M -> the tau rows pin (made before any capture)
        self._plan = []        # this call's chunks [(p0, n)]

    _CONST = ("_qcols", "_pdev", "_ks", "_e16", "_e17", "_zblk", "_shm")    # weight / shape constants (data-free)

    def _data_fresh(self):
        """the per-chunk data caches (rms rows of states by id, fp32 copies, stacks) must not cross an eager / traced
        boundary: a cached eager tensor read by a trace would be the capture chunk's value forever."""
        self._rc, self._keep, self._stk, self._rf = {}, [], {}, {}

    def _const_save(self):
        self._const = {k: (dict(v) if isinstance(v, dict) else v) for k in self._CONST for v in [getattr(self, k, None)]}

    def _const_load(self):
        """memory rule: after a capture all free DRAM is some trace's scratch, so constants made after it would be
        overwritten by a replay: every chunk reuses the constants that existed before the first capture."""
        for k, v in self._const.items():
            setattr(self, k, dict(v) if isinstance(v, dict) else v)

    def _all_state(self):
        ts = []
        for v in range(len(self.m.vis)):
            ts += self._state(v)
        return ts

    def _snap_state(self):
        """the state a pre-run must restore: _all_state without the global (linear, length L) K/V caches. A pre-run chunk
        writes only rows >= this call's start, and every row a real chunk reads (< its p0) is rewritten by the real
        chunks before (in order); the local caches are rings (a pre-run may overwrite older rows) and stay in. bsfp4: the
        clones of the global caches doubled them (1 card, 128k: OOM in _upfront). INK_PFT_SNAPKV=1: the old full snapshot."""
        if os.environ.get("INK_PFT_SNAPKV", "0") == "1":
            return self._all_state()
        ts = []
        for v, (l, p) in enumerate(self.m.vis):
            st = self._state(v)
            ts += st if l in W.LOCAL else st[2:]
        return ts

    def _state(self, v):
        m = self.m
        ts = [m.K[v], m.V[v]]
        for c in m.conv[v].values():
            ts += list(getattr(c, "hist", []) or [])
            if getattr(c, "h3", None) is not None:
                ts.append(c.h3)
        return ts

    def __call__(self, ids, chunk=None, record=None, all_logits=False):
        c = chunk or int(os.environ.get("INK_PF_CHUNK", "512"))
        p = self.m.pos
        self._plan = [(p + i, min(c, len(ids) - i)) for i in range(0, len(ids), c)]
        # bsfp4: a call with more global buckets than INK_PFT_GBMAX runs all its chunks eager (1 card, 32k: eager 693 vs
        # 561 tok/s with the first chunks traced and the later ones eager: the captures / pre-run cost more than they save)
        self._call_eager = (self._gtr_on() and os.environ.get("INK_PFT_GEAGER", "1") == "1"
                            and len(self._plan_buckets(c)) > int(os.environ.get("INK_PFT_GBMAX", "12")))
        if self._call_eager:
            return super().__call__(ids, chunk, record, all_logits)
        if (not self.T_const_ok() and os.environ.get("INK_PFT", "1") == "1" and os.environ.get("INK_PFT_FIRST", "1") == "1"
                and record is None and not all_logits and len(ids) >= c and c % 32 == 0 and not self.ROWS):
            self._upfront(ids, c)
        return super().__call__(ids, chunk, record, all_logits)

    def _upfront(self, ids, M):
        """TR4c: before any capture of this process, every geometry of the call's full chunks is run once eagerly
        (state snapshot / restore): the first chunks (p0 < WIN, each its own class), one chunk at p0 >= WIN, the other
        global buckets (global visits only); then every per-class / per-bucket input table and the tau pin are
        allocated. After this no constant and no input is allocated after a capture."""
        m, d = self.m, self.d
        dev = d.dev
        p_start = m.pos
        toks = ids[:M]
        snap = [ttnn.clone(t) for t in self._snap_state()]
        full = [p0_ for p0_, n_ in self._plan if n_ == M]
        first = [p0_ for p0_ in full if p0_ < W.WIN and p0_ % 32 == 0]
        later = [p0_ for p0_ in full if p0_ >= W.WIN]
        eager_chunk = super(PrefillT, self).chunk
        for p0_ in first + later[:1]:
            m.pos = p0_
            eager_chunk(toks)
        _rd0 = self._gread()   # did later[0]'s eager pre-run read a global index table (BiasT / FPA don't)?
        self.M = M
        if later and self._gtr_on() and len(self._plan_buckets(M)) <= int(os.environ.get("INK_PFT_GBMAX", "12")):
            # (long prompts: more buckets than the trace region holds -> their global visits stay eager)
            for b_, p0b in sorted(self._plan_buckets(M).items()):
                rd = _rd0
                if p0b != later[0]:
                    self._gpre(toks, p0b)
                    rd = self._gread()
                self.p0, self.n = p0b, M
                self.GB[(M, b_)] = self._idx(False) if rd else None
        self._taup[M] = d.up(torch.ones(1, M, 1, 1), F32)
        self._tau32p = getattr(self, "_tau32p", {})
        self._tau32p[M] = d.up(torch.ones(1, 1, M, 32), F32)
        self.n = M
        if later and M not in self.TI:
            tabs = {}
            for k in range(W.WIN // math.gcd(M, W.WIN)):
                r = (later[0] + k * M) % W.WIN
                self.p0 = W.WIN + r
                tabs[r] = self._idx(True)
            self.TI[M] = tabs
        for p0_ in first:
            self.p0 = p0_
            self.TF[(M, p0_)] = (self._idx(True), self._idx(False))
        for s_, t_ in zip(snap, self._snap_state()):
            ttnn.copy(s_, t_)
        ttnn.synchronize_device(dev)
        del snap
        m.pos = p_start
        self._const_save()

    def _gread(self):
        """bsfp4: whether the eager chunk / global pre-run just run read the global index table (LazyIdx builds it only
        on a read; BiasT / FPA never read it). Unread: no device table per bucket (128k: up to ~1 GB each), no uploads.
        INK_PFT_GBTAB=1: always allocate (the old behaviour)."""
        return os.environ.get("INK_PFT_GBTAB", "0") == "1" or False in getattr(self, "idx", {})

    def _gb_needed(self, gkey):
        """the bucket's host global table must be written: before its global traces exist (the capture chunk may read
        it), or when one of them reads it (the embedding / BGK bias paths; BiasT and FPA don't). INK_PFT_GBSKIP=0: always."""
        if not hasattr(self, "_gb_cap"):
            self._gb_cap, self._gb_need = set(), set()
        return os.environ.get("INK_PFT_GBSKIP", "1") != "1" or gkey not in self._gb_cap or gkey in self._gb_need

    def _gtr_on(self):
        return os.environ.get("INK_PFT_GLOBAL", "1") == "1" and int(os.environ.get("INK_PF_GBUCKET", "1024")) > 0

    def _plan_buckets(self, M):
        """{bucket: first p0} of this call's full chunks of size M at p0 >= WIN."""
        G = int(os.environ.get("INK_PF_GBUCKET", "1024"))
        out = {}
        for p0_, n_ in self._plan:
            if n_ == M and p0_ >= W.WIN:
                out.setdefault((p0_ - W.WIN) // G, p0_)
        return out

    def _idx(self, loc, host=False):
        """the index tables are full-chunk tables (attention): with the row split, built at Mf even while self.M = R
        (the eager global visits of a traced chunk build theirs after the switch to R: slice past the padded shape)."""
        if self.ROWS and getattr(self, "Mf", None) is not None and self.M != self.Mf:
            M_ = self.M
            self.M = self.Mf
            try:
                return super()._idx(loc, host)
            finally:
                self.M = M_
        return super()._idx(loc, host)

    def _tau(self, M):
        """traced chunks: the pinned tau rows (written before the chunk's replays); else the eager upload."""
        t = self._taup.get(M)
        if t is not None and getattr(self, "_cp_frozen", False):
            return t
        return super()._tau(M)

    def _tau32(self, M):
        t = getattr(self, "_tau32p", {}).get(M)
        if t is not None and getattr(self, "_cp_frozen", False):
            return t
        return super()._tau32(M)

    def _tau32_host(self, p0, M):
        pos = torch.arange(p0, p0 + M).float()
        tau = 1.0 + W.LS_ALPHA * torch.log(torch.clamp((pos + 1) / W.LS_FLOOR, min=1.0))
        return ttnn.from_torch(tau.reshape(1, 1, M, 1).repeat(1, 1, 1, 32), dtype=F32, layout=TILE)

    def _tau_host(self, p0, M):
        pos = torch.arange(p0, p0 + M).float()
        tau = 1.0 + W.LS_ALPHA * torch.log(torch.clamp((pos + 1) / W.LS_FLOOR, min=1.0))
        return ttnn.from_torch(tau.reshape(1, M, 1, 1), dtype=F32, layout=TILE)

    def _gpre(self, toks, p0b):
        """eager run of only the global visits of a chunk at p0b (the shapes of that bucket): every constant of that
        geometry exists before the first capture. Local visits are skipped (their output = their input)."""
        m, d = self.m, self.d
        n = len(toks)
        M = self.M
        self.n, self.p0 = n, p0b
        self._cp_frozen = False
        self.chunk_params()
        self._data_fresh()
        emb = torch.zeros(1, 1, M, W.H)
        emb[0, 0, :n] = torch.stack([m.emb_sl[int(t)] for t in toks]).float()
        x = d.up(emb, BF16)
        if self.ROWS:
            x = self._part(x)
        self.idx = __import__('ink_prefill').LazyIdx(self)   # ink2 S140: built only when read
        if self.ROWS:
            self.Mf, self.Rr = M, M // self.N
            self.M = self.Rr
        h = self.wnorm(x, m.embed_norm)
        blocks = []
        pre_h = pre_blocks = prev_blocks = prev_h = None
        for v, (l, p) in enumerate(m.vis):
            if l == W.LOOP0:
                if p == 0:
                    pre_h, pre_blocks = h, list(blocks)
                else:
                    prev_blocks = blocks[len(pre_blocks) + 1:]
                    prev_h = h
                    h, blocks = pre_h, list(pre_blocks)
            if m.L[l]["local"]:
                self._block_in = h
            else:
                self._data_fresh()
                h = self._visit(v, l, p, h, blocks, prev_blocks, prev_h)
                self._data_fresh()
            if l % W.NBLK == 0:
                blocks.append(self._block_in)
        self.M = M

    def T_const_ok(self):
        return getattr(self, "_const", None) is not None

    def _visit(self, v, l, p, h, blocks, prev_blocks, prev_h):
        m = self.m
        mlist = self.attn_res(m.msg_q[l - W.LOOP0], prev_blocks + [prev_h]) if p > 0 else None
        return self.layer(v, l, h, blocks, mlist)

    def _pin(self, st, name, t, capture):
        if capture:
            st["pin"][name] = t
            return t
        ttnn.copy(t, st["pin"][name])
        return st["pin"][name]

    def chunk(self, toks, record=None, all_logits=False):
        m, d = self.m, self.d
        n = len(toks)
        q = 32 * (self.N if self.ROWS else 1)   # PrefillRowsT: M rounded to 32 N (row shards of R = M / N)
        M = max(q, -(-n // q) * q)
        p0 = m.pos
        firstc = p0 < W.WIN and (M, p0) in self.TF
        if (getattr(self, "_call_eager", False) or os.environ.get("INK_PFT", "1") != "1" or record is not None or all_logits or n != M or (p0 < W.WIN and not firstc)
                or (self._nmesh() > 1 and os.environ.get("INK_PFT_MESH", "1") != "1")
                or (p0 >= W.WIN and self._gtr_on() and os.environ.get("INK_PFT_GEAGER", "1") == "1"
                    and len(self._plan_buckets(M)) > int(os.environ.get("INK_PFT_GBMAX", "12")))):
            # bsfp4: more global buckets than traced ones (long prompts): the later chunks run eager (12k, 1 card: 964 tok/s
            # vs 651 with eager global visits between the local replays; INK_PFT_GEAGER=0 keeps that mixed path)
            self.tstats["eager"] += 1
            # KVPF global buffers in an eager chunk: cached with kmax 2 (ink2 83a2ea2: every kb row the SDPA reads is
            # rewritten by each build, so a cached kb in trace scratch is safe, and kmax 2 bounds it: keep-all grew by a
            # geometry per chunk, 17.6 GB at 128k). INK_PFT_KBFRESH=1: fresh device-zeroed buffers once per chunk (342ee2e).
            # (INK_PF_FPA_CSRC=1 builds skip the band / far copies: such a kb is valid only for its FPA reader.)
            self._kb_fresh = {} if os.environ.get("INK_PFT_KBFRESH", "0") == "1" else None
            self._kb_eager = True
            try:
                return super().chunk(toks, record, all_logits)
            finally:
                for t_ in [t for ts_ in (self._kb_fresh or {}).values() for t in ts_]:
                    ttnn.deallocate(t_)
                self._kb_fresh = None
                self._kb_eager = False
        key = (M, ("f", p0)) if firstc else (M, p0 % W.WIN)
        st = self.T.get(key)
        capture = st is None
        if capture:
            st = {"trace": {}, "out": {}, "blk": {}, "pin": {}, "keep": []}
            self.T[key] = st
        self.tstats["capture" if capture else "replay"] += 1
        _tm = [time.perf_counter()] if os.environ.get("INK_PFT_TIME") == "1" and not capture else None   # bsfp4 probe: host phases of a replay chunk
        dev = d.dev
        if capture and not self.T_const_ok():   # eager pre-run of the whole chunk: every constant exists before the first capture
            snap = [ttnn.clone(t) for t in self._snap_state()]
            super().chunk(toks)
            _rd0 = self._gread()
            m.pos = p0
            if self._gtr_on() and len(self._plan_buckets(M)) <= int(os.environ.get("INK_PFT_GBMAX", "12")):   # the other buckets' global geometries, then the per-bucket inputs (before any capture)
                self.M = M
                for b_, p0b in sorted(self._plan_buckets(M).items()):
                    rd = _rd0
                    if p0b != p0:
                        self._gpre(toks, p0b)
                        rd = self._gread()
                    self.p0, self.n = p0b, M
                    self.GB[(M, b_)] = self._idx(False) if rd else None
                self._taup[M] = d.up(torch.ones(1, M, 1, 1), F32)
                self._tau32p = getattr(self, "_tau32p", {})
                self._tau32p[M] = d.up(torch.ones(1, 1, M, 32), F32)
                self.p0, self.n = p0, n
            for s_, t_ in zip(snap, self._snap_state()):
                ttnn.copy(s_, t_)
            ttnn.synchronize_device(dev)
            del snap
            self._const_save()
        self._const_load()
        self.n, self.M, self.p0 = n, M, p0
        if self.ROWS:   # PrefillRows: Mf = the full chunk (attention, MoE, convs), Rr = this card's rows
            self.Mf, self.Rr = M, M // self.N
        self._cp_frozen = False
        self.chunk_params()          # the chunk's position words, written before any replay of this chunk
        self._cp_frozen = True
        gkey = gtab = None
        if firstc:   # a first chunk: its own tables (values fixed by p0), tau rows written
            gkey, gtab = (M, ("f", p0), "f"), self.TF[(M, p0)][1]
            ttnn.copy_host_to_device_tensor(self._tau_host(p0, M), self._taup[M]); ttnn.copy_host_to_device_tensor(self._tau32_host(p0, M), self._tau32p[M])
        else:
            if M in self._taup:   # bsfp4: the tau pins hold this chunk's rows on every chunk (the eager global visits of a
                # chunk past the INK_PFT_GBMAX buckets read them too: they kept the first chunk's 1.0 = no log scaling > 8k)
                ttnn.copy_host_to_device_tensor(self._tau_host(p0, M), self._taup[M]); ttnn.copy_host_to_device_tensor(self._tau32_host(p0, M), self._tau32p[M])
            b_ = (p0 - W.WIN) // int(os.environ.get("INK_PF_GBUCKET", "1024"))
            if self._gtr_on() and M in self._taup and (M, b_) in self.GB:
                gkey, gtab = (M, p0 % W.WIN, b_), self.GB[(M, b_)]
                if self.GB[(M, b_)] is not None and self._gb_needed(gkey):   # bsfp4: skipped once the bucket's traces exist and none reads it (BTG / FPA)
                    _h = getattr(self, "_gbnext", {}).pop((M, p0, n), None)   # prefetched during the previous chunk's replays
                    ttnn.copy_host_to_device_tensor(_h if _h is not None else self._idx(False, host=True), self.GB[(M, b_)])
        self._data_fresh()
        self._taps = []
        emb = torch.zeros(1, 1, M, W.H)
        emb[0, 0, :n] = torch.stack([m.emb_sl[int(t)] for t in toks]).float()
        x = d.up(emb, BF16)
        if self.ROWS:
            x = self._part(x)
        if firstc:
            st["idx"] = self.TF[(M, p0)][0]
        elif capture:   # the local band table depends only on (M, p0 % WIN, n = M): constant per class. The tables of
            # every class of this M are made before the first capture of this M: a class created later would put its
            # table into the scratch of the earlier classes' traces (overwritten by their replays)
            if M not in self.TI:
                tabs = {}
                for k in range(W.WIN // math.gcd(M, W.WIN)):
                    r = (p0 + k * M) % W.WIN
                    self.p0 = W.WIN + r
                    tabs[r] = self._idx(True)
                self.p0 = p0
                self.TI[M] = tabs
            st["idx"] = self.TI[M][p0 % W.WIN]
        self.idx = _TrackIdx(self, {True: st["idx"]})   # the global table is uploaded right before each global visit:
        # an eager tensor made now would sit in some trace's scratch and be overwritten by the next replay
        if self.ROWS:
            self.M = self.Rr          # row-local ops: R rows per card (PrefillRows._full switches back for attention / MoE)
        if _tm is not None:
            _tm.append(time.perf_counter())
        h = self._pin(st, "h0", self.wnorm(x, m.embed_norm), capture)
        blocks = []
        pre_h = pre_blocks = prev_blocks = prev_h = None
        for v, (l, p) in enumerate(m.vis):
            if l == W.LOOP0:
                if p == 0:
                    pre_h, pre_blocks = h, list(blocks)
                else:
                    prev_blocks = blocks[len(pre_blocks) + 1:]
                    prev_h = h
                    h, blocks = pre_h, list(pre_blocks)
            if m.L[l]["local"]:
                if capture and v in self.split_v:   # timing probe: one trace per _tick section (no replays later)
                    tids, cur = [], [ttnn.begin_trace_capture(dev, cq_id=0)]

                    def tk(name, tids=tids, cur=cur):
                        ttnn.end_trace_capture(dev, cur[0], cq_id=0)
                        tids.append((name or "pre", cur[0]))
                        cur[0] = ttnn.begin_trace_capture(dev, cq_id=0)
                    self._tick = tk
                    out = self._visit(v, l, p, h, blocks, prev_blocks, prev_h)
                    del self._tick
                    ttnn.end_trace_capture(dev, cur[0], cq_id=0)
                    tids.append(("tail", cur[0]))
                    for _, t_ in tids:
                        ttnn.execute_trace(dev, t_, cq_id=0, blocking=False)
                    st.setdefault("split", {})[v] = tids
                    st["trace"][v], st["out"][v], st["blk"][v] = None, out, self._block_in
                elif capture:
                    tid = ttnn.begin_trace_capture(dev, cq_id=0)
                    out = self._visit(v, l, p, h, blocks, prev_blocks, prev_h)
                    ttnn.end_trace_capture(dev, tid, cq_id=0)
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                    st["trace"][v], st["out"][v], st["blk"][v] = tid, out, self._block_in
                else:
                    ttnn.execute_trace(dev, st["trace"][v], cq_id=0, blocking=False)
                h = st["out"][v]
                self._block_in = st["blk"][v]
            elif gkey is not None:   # traced global visit of this bucket (inputs written above), output copied to a pin
                self._data_fresh()
                self.idx[False] = gtab
                gt = self.TG.get(gkey + (v,))
                if gt is None and v in self.split_v:   # timing probe: one trace per _tick section (no replays later)
                    tids, cur = [], [ttnn.begin_trace_capture(dev, cq_id=0)]

                    def tk(name, tids=tids, cur=cur):
                        ttnn.end_trace_capture(dev, cur[0], cq_id=0)
                        tids.append((name or "pre", cur[0]))
                        cur[0] = ttnn.begin_trace_capture(dev, cq_id=0)
                    self._tick = tk
                    out = self._visit(v, l, p, h, blocks, prev_blocks, prev_h)
                    del self._tick
                    ttnn.end_trace_capture(dev, cur[0], cq_id=0)
                    tids.append(("tail", cur[0]))
                    for _, t_ in tids:
                        ttnn.execute_trace(dev, t_, cq_id=0, blocking=False)
                    st.setdefault("split", {})[v] = tids
                    gt = (None, out, self._block_in)
                    self.TG[gkey + (v,)] = gt
                elif gt is None:
                    self.idx.rf = False
                    tid = ttnn.begin_trace_capture(dev, cq_id=0)
                    out = self._visit(v, l, p, h, blocks, prev_blocks, prev_h)
                    ttnn.end_trace_capture(dev, tid, cq_id=0)
                    self._gb_needed(gkey)
                    if getattr(self.idx, "rf", True):
                        self._gb_need.add(gkey)
                    gt = (tid, out, self._block_in)
                    self.TG[gkey + (v,)] = gt
                    self.tstats["gcapture"] = self.tstats.get("gcapture", 0) + 1
                if gt[0] is not None:
                    ttnn.execute_trace(dev, gt[0], cq_id=0, blocking=False)
                self._block_in = gt[2]
                self._data_fresh()
                pn = f"g{v}"
                if pn not in st["pin"]:
                    st["pin"][pn] = ttnn.clone(gt[1])
                else:
                    ttnn.copy(gt[1], st["pin"][pn])
                h = st["pin"][pn]
            else:
                self._data_fresh()
                self.idx.pop(False, None)   # ink2 S140: rebuilt lazily when read
                self._kb_fresh = {}   # KVPF global buffers fresh per eager global visit (ink_kvpf.kb): made after captures
                hn = self._visit(v, l, p, h, blocks, prev_blocks, prev_h)
                self._data_fresh()
                h = self._pin(st, f"g{v}", hn, capture)
                for t_ in [t for ts_ in (self._kb_fresh or {}).values() for t in ts_]:
                    ttnn.deallocate(t_)
                self._kb_fresh = None
            if l % W.NBLK == 0:
                blocks.append(self._block_in)
        self._data_fresh()
        if gkey is not None:
            self._gb_needed(gkey)   # (initialises the sets)
            self._gb_cap.add(gkey)
        if _tm is not None:
            _tm.append(time.perf_counter())
        if not capture and os.environ.get("INK_PFT_PREFETCH", "1") == "1":
            # bsfp4: the next traced chunk's host global table [M, A + 32 + M] (int64 ops, 220-380 ms at 8k, growing with
            # p0) is built now, while the device runs this chunk's replays, instead of in the next chunk's prep (device idle)
            nxt = [(q0, qn) for q0, qn in self._plan if q0 == p0 + n]
            if nxt and nxt[0][1] == M and self._gtr_on() and M in self._taup:
                q0 = nxt[0][0]
                _bq = (q0 - W.WIN) // int(os.environ.get("INK_PF_GBUCKET", "1024"))
                if self.GB.get((M, _bq)) is not None and self._gb_needed((M, q0 % W.WIN, _bq)):
                    sv = (self.p0, self.n)
                    self.p0, self.n = q0, M
                    try:
                        self._gbnext = {(M, q0, M): self._idx(False, host=True)}
                    finally:
                        self.p0, self.n = sv
        fin = self.attn_res(m.out_q, blocks + [h])[0]
        fin = self.wnorm(fin, m.final_norm)
        if self.ROWS:
            fin = self._gat(fin)
            self.M = M
        last = ttnn.to_layout(ttnn.slice(ttnn.to_layout(fin, RM), (0, 0, n - 1, 0), (1, 1, n, W.H)), TILE)
        lg = self.m.host(self.mmw(last, m.head, F32)).float().reshape(-1)[:W.VOCAB]
        if capture:   # every tensor the traces read stays alive (the base __call__ clears its caches after each call)
            _tensors([vars(self)[k] for k in vars(self) if k.startswith("_") and k != "_const"] + [self._const],
                     st["keep"], set())
            nconst = sum(len(v) for v in self._const.values() if isinstance(v, dict))
            ncur = sum(len(getattr(self, k)) for k in self._CONST if isinstance(getattr(self, k, None), dict))
            if ncur != nconst:
                print(f"PrefillT: {ncur - nconst} constants made after the pre-run (unsafe after a capture)", flush=True)
        self._cp_frozen = False
        m.pos += n
        if _tm is not None:
            _tm.append(time.perf_counter())
            print(f"PFT_TIME p0={p0} prep {(_tm[1] - _tm[0]) * 1e3:.1f} ms, enqueue {(_tm[2] - _tm[1]) * 1e3:.1f} ms, head+wait {(_tm[3] - _tm[2]) * 1e3:.1f} ms", flush=True)
        return torch.tanh(lg / W.SOFTCAP) * W.SOFTCAP


class _TrackIdx(__import__("ink_prefill").LazyIdx):
    """LazyIdx that records whether the global table (key False) was read (bsfp4: BiasT / FPA never read it)."""
    rf = False

    def __getitem__(self, k):
        if k is False:
            self.rf = True
        return super().__getitem__(k)


def rows_class():
    """PrefillRowsT: PrefillTs traced chunks over ink2's row split (ink_pfrows.PrefillRows: row-local ops on M / N
    rows per card, attention by heads and the EP MoE on the gathered rows). MRO: PrefillT.chunk (traced) -> its eager
    fall-back super().chunk() = PrefillRows.chunk; layer() = PrefillRows.layer."""
    from ink_pfrows import PrefillRows

    class PrefillRowsT(PrefillT, PrefillRows):
        ROWS = True
    return PrefillRowsT
