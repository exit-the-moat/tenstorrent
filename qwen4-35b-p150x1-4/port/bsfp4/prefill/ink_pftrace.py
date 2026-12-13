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
import os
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
    def __init__(self, m):
        super().__init__(m)
        self.TI = {}           # M -> {p0 % WIN: local band table} (made before the first capture of M)
        self.T = {}            # class -> {"trace": {v: id}, "out": {v: h}, "blk": {v: block_in}, "pin": {name: t}, "keep": [...]}
        self.tstats = {"eager": 0, "capture": 0, "replay": 0}
        self.split_v = set(int(x) for x in os.environ.get("PFT_SPLIT", "").split(",") if x)   # timing probe only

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

    def _state(self, v):
        m = self.m
        ts = [m.K[v], m.V[v]]
        for c in m.conv[v].values():
            ts += list(getattr(c, "hist", []) or [])
            if getattr(c, "h3", None) is not None:
                ts.append(c.h3)
        return ts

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
        M = max(32, -(-n // 32) * 32)
        p0 = m.pos
        if (os.environ.get("INK_PFT", "1") != "1" or record is not None or all_logits or n != M or p0 < W.WIN
                or self._nmesh() > 1):
            self.tstats["eager"] += 1
            return super().chunk(toks, record, all_logits)
        key = (M, p0 % W.WIN)
        st = self.T.get(key)
        capture = st is None
        if capture:
            st = {"trace": {}, "out": {}, "blk": {}, "pin": {}, "keep": []}
            self.T[key] = st
        self.tstats["capture" if capture else "replay"] += 1
        dev = d.dev
        if capture and not self.T_const_ok():   # eager pre-run of the whole chunk: every constant exists before the first capture
            snap = [ttnn.clone(t) for t in self._all_state()]
            super().chunk(toks)
            m.pos = p0
            for s_, t_ in zip(snap, self._all_state()):
                ttnn.copy(s_, t_)
            ttnn.synchronize_device(dev)
            del snap
            self._const_save()
        self._const_load()
        self.n, self.M, self.p0 = n, M, p0
        self._cp_frozen = False
        self.chunk_params()          # the chunk's position words, written before any replay of this chunk
        self._cp_frozen = True
        self._data_fresh()
        self._taps = []
        emb = torch.zeros(1, 1, M, W.H)
        emb[0, 0, :n] = torch.stack([m.emb_sl[int(t)] for t in toks]).float()
        x = d.up(emb, BF16)
        if capture:   # the local band table depends only on (M, p0 % WIN, n = M): constant per class. The tables of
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
        self.idx = {True: st["idx"], False: None}   # the global table is uploaded right before each global visit:
        # an eager tensor made now would sit in some trace's scratch and be overwritten by the next replay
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
            else:
                self._data_fresh()
                self.idx[False] = self._idx(False)
                hn = self._visit(v, l, p, h, blocks, prev_blocks, prev_h)
                self._data_fresh()
                h = self._pin(st, f"g{v}", hn, capture)
            if l % W.NBLK == 0:
                blocks.append(self._block_in)
        self._data_fresh()
        fin = self.attn_res(m.out_q, blocks + [h])[0]
        fin = self.wnorm(fin, m.final_norm)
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
        return torch.tanh(lg / W.SOFTCAP) * W.SOFTCAP
