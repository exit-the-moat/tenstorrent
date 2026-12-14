# flash1: MTP speculative decode, one session. A verify step runs two consecutive rows of the same session (positions
# p and p+1: the last emitted token and the MTP draft) through the main model in one pass (TPDecoder2 structure: the
# Gated Residual, shared expert, router, injections and all-reduces see both rows at once). Sequential parts:
#   GDN   - row 0 then row 1 in recurrent mode; the state after row 0 is copied into a preallocated snapshot, restored
#           on rejection;
#   QSA   - part 1 (KV row, key ring, compressed-key window) for row 0 then row 1, attention per row with its own index;
#           a rejected row p+1 is positional and gets overwritten by the next step;
#   PLE   - host n-gram history / conv buffer: snapshot after row 0, restored on rejection.
# Every device buffer (snapshots, row inputs, routing tensors, step buffers) is allocated in __init__, before any trace.
import os, time
import numpy as np
import torch
import ttnn
from flash_cfg import NL, PLE_LAYERS
import mmcfg

import bfp
from flash_card import E, H, HC, I, K, ckc
from flash_long import gr_rows, inject_rows
from flash_tp import ND

DRAFTS = int(os.environ.get("SPEC_DRAFTS", "2"))   # MTP draft tokens per verify pass
R = DRAFTS + 1
PLE_BATCH = os.environ.get("FLASH_PLE_BATCH", "1") == "1"   # decode PLE rows via parallel preads
AD_MODE = {"1": "window", "0": ""}.get(os.environ.get("SPEC_ADAPTIVE", "1"), os.environ.get("SPEC_ADAPTIVE", "1"))
assert AD_MODE in ("", "window", "think", "think_window"), AD_MODE
ADAPTIVE = AD_MODE != ""
OVL_STAT = os.environ.get("SPEC_OVL", "0") == "1"
CPU_ROWS = os.environ.get("FLASH_CPU_ROWS", "1") == "1"
RY_RM = os.environ.get("FLASH_RY_RM", "1") == "1"
DEVROUTE_V = os.environ.get("FLASH_DEVROUTE_V", "0") == "1"   # main-layer routing on the card
ROUTE_CARD = os.environ.get("FLASH_ROUTE_CARD", "0") == "1"   # verify: routing of all R rows on the card (route_dev_rows), no host read / rt rows
VEC_ROUTE = os.environ.get("FLASH_VEC_ROUTE", "1") == "1"
MOE_BATCH = os.environ.get("FLASH_MOE_BATCH", "0") == "1"   # verify: one resident-expert call for the R rows
SETR_C = os.environ.get("FLASH_SETR_C", "1") == "1"   # routing step after the softmax in C (libsetr.so, flash2)
_SETR = None


def _setr_lib():
    global _SETR
    if _SETR is None:
        import ctypes, subprocess
        d_here = os.path.dirname(os.path.abspath(__file__))
        so_p = os.path.join(d_here, "libsetr.so")
        if not os.path.exists(so_p):
            c_p = os.path.join(d_here, "setr.c")
            if not os.access(d_here, os.W_OK):
                so_p = "/tmp/libsetr.so"
            if not os.path.exists(so_p) and os.path.exists(c_p):
                subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", c_p, "-o", so_p])
        _SETR = ctypes.CDLL(so_p)
        P_ = ctypes.c_void_p
        _SETR.setr_route.argtypes = [P_, ctypes.c_int, ctypes.c_int, ctypes.c_int, P_, ctypes.c_int, P_, P_, ctypes.c_int,
                                     ctypes.c_int, P_, P_, P_, P_]
    return _SETR


GDN_CHAIN = os.environ.get("FLASH_GDN_CHAIN", "1") == "1"   # verify GDN rows as one chained program (fl_gdnqc, flash2)
DF2_EXPB = int(os.environ.get("DF2_EXPB", "0"))          # D3c: packed routing + raw expert calls (1) / batched sum (2)
DF2_PROF = os.environ.get("DF2_PROF", "0") == "1"        # D3c: per-section timers, one device sync per section
DF2_SYNC = os.environ.get("DF2_SYNC", "1") == "1"
DF2_TOPK16 = os.environ.get("DF2_TOPK16", "0") == "1"    # D3c: top-16 ids on card, no full logits readback
DF2_DBG = os.environ.get("DF2_DBG", "0") == "1"          # D3c: capture per-layer stages into self._dbg
DF2_GDN_MOD = os.environ.get("DF2_GDN_MOD", "0") == "1"  # D3c: verify GDN via the module per-row path (fl_gdn2)
DF2_SEGPROF = os.environ.get("DF2_SEGPROF", "0") == "1"  # D3c: sync + time each segment under trace replay
DF2_GDNBP = os.environ.get("DF2_GDNBP", "1") == "1"    # df2: prep-only batched GDN module path (gdn_rows_bp)
DF2_EMROW = int(os.environ.get("DF2_EMROW", "0"))     # D3c: one multi-row ExpertMM4 call per layer (A [1,1,R,H])


def _think_ids():
    """<think> / </think> ids from the tokenizer's added tokens (env SPEC_THINK_IDS="open,close" overrides)."""
    if os.environ.get("SPEC_THINK_IDS"):
        a, b = os.environ["SPEC_THINK_IDS"].split(",")
        return int(a), int(b)
    import json as _j
    tj = os.path.join(os.environ.get("FLASH_MODEL", "/models/qwen38-flash-next"), "tokenizer.json")
    at = {t["content"]: t["id"] for t in _j.load(open(tj)).get("added_tokens", [])}
    return at.get("<think>", -1), at.get("</think>", -1)
AD_WINDOW = int(os.environ.get("SPEC_AD_WINDOW", "16"))
AD_THETA = float(os.environ.get("SPEC_AD_THETA", "0.85"))
AD_THETA3 = float(os.environ.get("SPEC_AD_THETA3", "0.85"))   # k=3 if draft-2 acceptance (given draft 1) >= this
KRULE = os.environ.get("SPEC_KRULE", "")          # "rate": expected tokens per pass time (flash2), needs SPEC_DRAFTS=3
KR_MARGIN = float(os.environ.get("SPEC_KR_MARGIN", "0.04"))
KR_HOLD = int(os.environ.get("SPEC_KR_HOLD", "8"))
KR_A3 = float(os.environ.get("SPEC_KR_A3", "0.8"))  # prior for draft 3 | 1,2 until seen
KR_T = [float(x) for x in os.environ.get("SPEC_KR_TRATIO", "0.88,1.0,1.11").split(",")]   # T1:T2:T3 priors
KR_EXPLORE = int(os.environ.get("SPEC_KR_EXPLORE", "48"))   # every this many passes, probe the other of k = 2 / 3 ...
KR_PROBE = int(os.environ.get("SPEC_KR_PROBE", "6"))
KR_CTX = int(os.environ.get("SPEC_KR_CTX", "4096"))          # k = 3 only above this context length (0 = everywhere)        # ... for this many passes (T_k and its acceptances measured)
SFX_MODE = os.environ.get("SPEC_SUFFIX", "auto")             # "0" off | "first" | "agree" | "auto" (default; suffix drafter, flash2)
SFX_MODE = {"1": "first"}.get(SFX_MODE, SFX_MODE)
assert SFX_MODE in ("0", "first", "agree", "auto"), SFX_MODE
SFX_NUSE = int(os.environ.get("SPEC_SFX_NUSE", "3"))       # auto: minimum match length of a usable proposal
SFX_W = int(os.environ.get("SPEC_SFX_W", "8"))             # auto: shadow-score window
SFX_MARGIN = float(os.environ.get("SPEC_SFX_MARGIN", "0.25"))
SFX_CHAIN = os.environ.get("SPEC_SFX_CHAIN", "0") == "1"
SFX_NMIN = int(os.environ.get("SPEC_SFX_NMIN", "3"))
SFX_NMAX = int(os.environ.get("SPEC_SFX_NMAX", "8"))


class SuffixIndex:
    """n-gram index of a token history: for each n in [NMIN, NMAX], n-gram -> index of the token that followed its most
    recent occurrence. An n-gram is entered only once its next token exists, so the current suffix finds earlier
    occurrences only."""

    def __init__(self, toks, nmin=SFX_NMIN, nmax=SFX_NMAX):
        self.nmin, self.nmax = nmin, nmax
        self.t = []
        self.maps = {n: {} for n in range(nmin, nmax + 1)}
        self.extend(toks)

    def extend(self, toks):
        t, maps = self.t, self.maps
        for x in toks:
            i = len(t)                                   # x lands at index i: n-grams ending at i-1 get continuation i
            for n in range(self.nmin, min(self.nmax, i) + 1):
                maps[n][tuple(t[i - n:i])] = i
            t.append(int(x))

    def propose(self, k):
        """Longest match first: (continuation tokens (1..k), match length) or ([], 0)."""
        t = self.t
        for n in range(min(self.nmax, len(t)), self.nmin - 1, -1):
            q = self.maps[n].get(tuple(t[-n:]))
            if q is not None:
                return t[q:q + k], n
        return [], 0
SPEC_GDN2 = os.environ.get("SPEC_GDN2", "1") == "1"
OVERLAP = os.environ.get("FLASH_OVERLAP", "0") == "1"   # option B in the verify (see flash_tp_dec)   # both rows of a GDN layer in one call (fl_gdn2)


class TPVerify:
    def __init__(self, model, rows=None):
        self.R = rows or R
        from flash_qsa import QSAStep
        self.m = mdl = model
        self._Lidx = {id(l): i for i, l in enumerate(mdl.layers)}
        self._dbg = {}
        assert mdl.sessions == 1
        mc = self.mc = mdl.mc
        rep = lambda t, dt, lay: ttnn.from_torch(t, dtype=dt, layout=lay, device=mc.mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mc.mesh))
        self.hrep = lambda t, dt, lay: ttnn.from_torch(t, dtype=dt, layout=lay, mesh_mapper=ttnn.ReplicateTensorToMesh(mc.mesh))
        self.st = [QSAStep(mc.mesh, 1, (mdl.cos_all, mdl.sin_all), rep=rep) for _ in range(self.R)]
        z = torch.zeros(1, HC, self.R, H, dtype=torch.bfloat16)
        self.h_in, self.ple_buf = rep(z, ttnn.bfloat16, ttnn.TILE_LAYOUT), rep(z, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.ple_emb = rep(torch.zeros(1, 1, self.R, H, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.zrows = [torch.zeros(1, 1, self.R, H, dtype=torch.bfloat16)] * ND
        self.ry = [mc.dev_parts(self.zrows, ttnn.bfloat16, ttnn.TILE_LAYOUT) for _ in range(NL)]
        self.ry_zero = [True] * NL
        if RY_RM:
            self.ry_rm = [mc.dev_parts(self.zrows, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT) for _ in range(NL)]
            self._ryb = [torch.zeros(ND, 1, self.R, H, dtype=torch.bfloat16) for _ in range(NL)]
            self._ryh = [ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=0))
                         for b in self._ryb]
            self._ryb[0][ND - 1, 0, 0, 0] = 7.0
            self._ry_borrowed = float(ttnn.to_torch(ttnn.get_device_tensors(self._ryh[0])[ND - 1]).reshape(-1)[0]) == 7.0
            self._ryb[0].zero_()
        # routing per pool: rows 2r / 2r+1 = slots / weights of row r; one persistent row-major host buffer per pool that
        # from_torch borrows (as TPPool with FLASH_SETR_RM), filled in place, tilized on the card in the trace
        self._rw = 32 * -(-max(32, self.R * K) // 32)   # row 0 holds the R*K packed ids: 64 wide for R=4 (flash2)
        self.rt = [mc.dev_parts([torch.zeros(1, 1, 32, self._rw, dtype=torch.bfloat16)] * ND, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
                   if mdl.pools[L] is not None else None for L in range(NL)]
        self._rb = [torch.zeros(ND, 1, 32, self._rw, dtype=torch.bfloat16) if mdl.pools[L] is not None else None for L in range(NL)]
        self._rh = [ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=0))
                    if b is not None else None for b in self._rb]
        b0 = next((i for i, b in enumerate(self._rb) if b is not None), None)   # None: dense model, no routing writes
        self._borrowed = False
        if b0 is not None:
            self._rb[b0][ND - 1, 0, 0, 0] = 7.0
            self._borrowed = float(ttnn.to_torch(ttnn.get_device_tensors(self._rh[b0])[ND - 1]).reshape(-1)[0]) == 7.0
            self._rb[b0].zero_()
        self._cards = np.arange(ND).reshape(ND, 1)
        # D3c expert batching: all R rows' ids / weights in one tensor each, prepared at the routing step (ND=1)
        self._ib = [torch.zeros(1, 1, 1, self.R * K, dtype=torch.bfloat16) if mdl.pools[L] is not None else None for L in range(NL)]
        self._wb = [torch.zeros(1, self.R * K, 1, 1, dtype=torch.bfloat16) if mdl.pools[L] is not None else None for L in range(NL)]
        self.ib = [rep(b, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT) if b is not None else None for b in self._ib]
        self.w16 = [rep(b, ttnn.bfloat16, ttnn.TILE_LAYOUT) if b is not None else None for b in self._wb]
        self.hbuf = rep(torch.zeros(1, HC, self.R, H, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)   # streams for the MTP
        self.snap = {}
        for L, lay in enumerate(mdl.layers):
            if lay["type"] == "linear_attention":
                rec, conv = lay["states"][0]
                self.snap[L] = [(ttnn.zeros(list(rec.shape), dtype=rec.dtype, layout=ttnn.TILE_LAYOUT, device=mc.mesh),
                                 ttnn.zeros(list(conv.shape), dtype=conv.dtype, layout=ttnn.TILE_LAYOUT, device=mc.mesh))
                                for _ in range(self.R - 1)]                 # state after row r (r < self.R - 1)
        self.xwin = {}                                   # GDN_CHAIN: conv window [conv state; qkv rows] per layer
        if GDN_CHAIN:
            from fl_gdnqc import GDNChain
            for L, lay in enumerate(mdl.layers):
                if lay["type"] == "linear_attention" and "gq" in lay:
                    if "gch" not in lay:
                        lay["gch"] = GDNChain(lay["gq"])
                    conv = lay["states"][0][1]
                    self.xwin[L] = ttnn.zeros([1, 3 + self.R, conv.shape[-1]], dtype=conv.dtype, layout=ttnn.TILE_LAYOUT, device=mc.mesh)
        # self.R >= 3: the QSA decode windows (32-row KV window, raw-key ring, compressed-key window) after each row. A rejected
        # row that crossed into the next 32-row window leaves that window in the buffer, and the next write of the old
        # window would copy it over old positions (k = 2 chat divergence after a full reject, 15 Nov)
        self.qsnap = {}
        if self.R >= 3:
            for L, lay in enumerate(mdl.layers):
                if lay["type"] != "linear_attention":
                    mx = lay["mix"]
                    z = lambda t: ttnn.zeros(list(t.shape), dtype=t.dtype, layout=ttnn.TILE_LAYOUT, device=mc.mesh)
                    self.qsnap[L] = [(z(mx.win[0]), z(mx.ring[0]), z(mx.kcw[0])) for _ in range(self.R - 1)]
        self.traces = {}
        self.tm = {}
        self.ovl = [0, 0]                       # resident selections, distinct resident slots (SPEC_OVL)

    def _plan(self, longs):
        segs, cur = [], []

        def end(tag):
            nonlocal cur
            segs.append(dict(ops=cur, end=tag)); cur = []

        from flash_qsa import QSA_BATCH

        def A(L):
            if self.m.layers[L]["type"] != "linear_attention" and QSA_BATCH:
                cur.append(("AQ", L))                       # all R rows in one pass, index on the card: no host step
            elif self.m.layers[L]["type"] != "linear_attention" and any(longs):
                cur.append(("A1", L)); end(("blocks", L)); cur.append(("A2", L))
            else:
                cur.append(("A", L))
            if self.m.pools[L] is not None:               # routing host step only for expert layers
                end(("xm", L))
        A(0)
        for L in range(NL):
            if OVERLAP and self.m.pools[L] is not None:
                cur.append(("B1", L)); end(("b1", L)); cur.append(("B2", L))
            else:
                cur.append(("B", L))
            if L == PLE_LAYERS[0] - 1:
                cur.append(("PLE", None)); end("h_ple")
            if L + 1 < NL:
                A(L + 1)
        cur.append(("OUT", None)); end("out")
        return segs

    def _ryt(self, L):
        """The CPU-lane rows of layer L as a TILE tensor (tilized on the card from the row-major buffer with RY_RM)."""
        return ttnn.to_layout(self.ry_rm[L], ttnn.TILE_LAYOUT) if RY_RM else self.ry[L]

    def _ids_v(self, L):
        """Dedup routing table of layer L -> (slot ids uint16 [1,1,1,R*K] row-major, weights [1,1,R,K] TILE)."""
        rtt = ttnn.to_layout(self.rt[L], ttnn.TILE_LAYOUT)
        ids = ttnn.to_layout(ttnn.typecast(ttnn.slice(rtt, [0, 0, 0, 0], [1, 1, 1, self.R * K]), ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT)
        return ids, ttnn.slice(rtt, [0, 0, 1, 0], [1, 1, 1 + self.R, K])

    def _ids_w(self, L):
        """Packed routing table of layer L -> (slot ids uint16 [1,1,1,R*K] row-major, weights [1,R*K,1,1])."""
        n = self.R * K
        rtt = ttnn.to_layout(self.rt[L], ttnn.TILE_LAYOUT)
        sl = ttnn.to_layout(ttnn.typecast(ttnn.slice(rtt, [0, 0, 0, 0], [1, 1, 1, n]), ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT)
        w = ttnn.reshape(ttnn.slice(rtt, [0, 0, 1, 0], [1, 1, 2, n]), (1, n, 1, 1))
        return sl, w

    @staticmethod
    def _row(t, r):
        return ttnn.slice(t, [0, 0, r, 0], [1, 1, r + 1, t.shape[-1]])

    def _post(self, lay, o):
        mc, c = self.mc, ckc()
        h = inject_rows(o["h"], o["injb"], mc.allreduce(ttnn.to_memory_config(o["mo"], ttnn.DRAM_MEMORY_CONFIG)))
        if DF2_DBG:
            self._dbg_cap(self._Lidx[id(lay)], x=o["x"], o=o["mo"], h1=h)
        xm, injm = gr_rows(lay["grm"], h)
        if "router" not in lay:                           # dense model: no routing, no host step
            o.update(h=h, xm=xm, injm=injm, sh=lay["shared"](xm))
            return
        lg = mmcfg.mm(xm, lay["router"], compute_kernel_config=c, dtype=ttnn.float32)
        pool = self.m.pools[lay["L"]] if "L" in lay else None
        if ROUTE_CARD and self.R > 1 and pool is not None:      # R=1 keeps the host route (RT8 bf16 top-k is not exact)
            assert ND == 1 and DF2_EXPB, "FLASH_ROUTE_CARD needs ND=1, DF2_EXPB=1"
            ids, v, _ = pool.route_dev_rows(lg)           # [1,1,1,R*K] uint16 RM, [1,1,R,K] bf16 (same chain as plain decode)
            o.update(h=h, xm=xm, injm=injm, sh=lay["shared"](xm), rids=ids,
                     rw=ttnn.to_layout(v, ttnn.ROW_MAJOR_LAYOUT))
            return
        if DEVROUTE_V and pool is not None and pool.dedup is not None:
            ids, v, info = pool.route_dev_rows(lg)
            o.update(h=h, xm=xm, injm=injm, sh=lay["shared"](xm), dids=ttnn.to_memory_config(ids, ttnn.DRAM_MEMORY_CONFIG),
                     dv=ttnn.to_memory_config(v, ttnn.DRAM_MEMORY_CONFIG),
                     xr=ttnn.to_layout(ttnn.concat([ttnn.typecast(xm, ttnn.float32), info], dim=-1), ttnn.ROW_MAJOR_LAYOUT))
            return
        o.update(h=h, xm=xm, injm=injm, sh=lay["shared"](xm),
                 xr=ttnn.to_layout(ttnn.concat([ttnn.typecast(xm, ttnn.float32), lg], dim=-1), ttnn.ROW_MAJOR_LAYOUT))

    def _run(self, ops, longs, o):
        mdl, mc, c = self.m, self.mc, ckc()
        for kind, L in ops:
            lay = mdl.layers[L] if L is not None else None
            if kind in ("A", "A1"):
                h = self.h_in if L == 0 else (self.ple_buf if L == PLE_LAYERS[0] else o["h"])
                tb0 = time.time() if DF2_PROF else 0.0
                x, injb = gr_rows(lay["gra"], h)
                if DF2_PROF:
                    if DF2_SYNC: ttnn.synchronize_device(self.mc.mesh)
                    self._add("hc", tb0)
                o.update(h=h, injb=injb, x=x)
                if lay["type"] == "linear_attention" and SPEC_GDN2:
                    tb0 = time.time() if DF2_PROF else 0.0
                    from fl_gdn2 import gdn_rows
                    from fl_gdnq import gdn_rows_q
                    if L in self.xwin:
                        from fl_gdnqc import gdn_rows_chain
                        y = gdn_rows_chain(lay["mix"], lay["gq"], lay["gch"], ttnn.reshape(x, (1, self.R, H)), self.snap[L], self.xwin[L])
                    elif DF2_GDN_MOD:
                        if DF2_GDNBP:
                            from fl_gdn2 import gdn_rows_bp
                            y = gdn_rows_bp(lay["mix"], ttnn.reshape(x, (1, self.R, H)), self.snap[L])
                        else:
                            y = gdn_rows(lay["mix"], ttnn.reshape(x, (1, self.R, H)), self.snap[L])
                    else:
                        y = (gdn_rows_q(lay["mix"], lay["gq"], ttnn.reshape(x, (1, self.R, H)), self.snap[L]) if "gq" in lay else
                             gdn_rows(lay["mix"], ttnn.reshape(x, (1, self.R, H)), self.snap[L]))
                    o["mo"] = ttnn.reshape(y, (1, 1, self.R, H))
                    if DF2_PROF:
                        if DF2_SYNC: ttnn.synchronize_device(self.mc.mesh)
                        self._add("gdn", tb0)
                elif lay["type"] == "linear_attention":
                    g = lay["mix"]
                    rec, conv = lay["states"][0]
                    ys_ = []
                    for r in range(self.R):
                        ys_.append(g.forward(ttnn.reshape(self._row(x, r), (1, 1, H)), mode="recurrent"))
                        if r < self.R - 1:                                                           # state after row r
                            ttnn.copy(rec, self.snap[L][r][0]); ttnn.copy(conv, self.snap[L][r][1])
                    y0, y1 = ys_[0], ys_[1]
                    o["mo"] = ttnn.concat([ttnn.reshape(y0, (1, 1, 1, H)), ttnn.reshape(y1, (1, 1, 1, H))], dim=2)
                else:
                    tb0 = time.time() if DF2_PROF else 0.0
                    qs, gs, tbs = [], [], []
                    for r in range(self.R):
                        q, gate, tb = lay["mix"].decode_part1(self._row(x, r), 0, self.st[r], kind == "A1" and longs[r])
                        qs.append(q); gs.append(gate); tbs.append(tb)
                        if L in self.qsnap and r < self.R - 1:                # QSA windows after row r
                            mx, sn = lay["mix"], self.qsnap[L][r]
                            ttnn.copy(mx.win[0], sn[0]); ttnn.copy(mx.ring[0], sn[1]); ttnn.copy(mx.kcw[0], sn[2])
                    o.update(q=qs, gate=gs, tb=tbs)
                    if kind == "A":
                        o["mo"] = ttnn.concat([lay["mix"].decode_part2(qs[r], gs[r], 0, self.st[r].idx) for r in range(self.R)], dim=2)
                    if DF2_PROF:
                        if DF2_SYNC: ttnn.synchronize_device(self.mc.mesh)
                        self._add("attn", tb0)
                if kind == "A":
                    tb0 = time.time() if DF2_PROF else 0.0
                    self._post(lay, o)
                    if DF2_PROF:
                        if DF2_SYNC: ttnn.synchronize_device(self.mc.mesh)
                        self._add("post", tb0)
            elif kind == "AQ":
                h = self.h_in if L == 0 else (self.ple_buf if L == PLE_LAYERS[0] else o["h"])
                x, injb = gr_rows(lay["gra"], h)
                o.update(h=h, injb=injb, x=x)

                def snap(r, L=L, lay=lay):
                    if L in self.qsnap:
                        mx, sn = lay["mix"], self.qsnap[L][r]
                        ttnn.copy(mx.win[0], sn[0]); ttnn.copy(mx.ring[0], sn[1]); ttnn.copy(mx.kcw[0], sn[2])
                tb0 = time.time() if DF2_PROF else 0.0
                o["mo"] = lay["mix"].decode_rows(x, 0, self.st, longs, snap)
                if DF2_PROF:
                    if DF2_SYNC: ttnn.synchronize_device(self.mc.mesh)
                    self._add("attn", tb0)
                tb0 = time.time() if DF2_PROF else 0.0
                self._post(lay, o)
                if DF2_PROF:
                    if DF2_SYNC: ttnn.synchronize_device(self.mc.mesh)
                    self._add("post", tb0)
            elif kind == "A2":
                tb0 = time.time() if DF2_PROF else 0.0
                o["mo"] = ttnn.concat([lay["mix"].decode_part2(o["q"][r], o["gate"][r], 0, self.st[r].idx) for r in range(self.R)], dim=2)
                self._post(lay, o)
                if DF2_PROF:
                    if DF2_SYNC: ttnn.synchronize_device(self.mc.mesh)
                    self._add("post", tb0)
            elif kind == "B1" and DF2_EXPB:
                tb0 = time.time() if DF2_PROF else 0.0
                pool = mdl.pools[L]
                if ROUTE_CARD and self.R > 1:                  # routing already on the card (_post): ids / weights of all rows
                    ib16 = o["rids"]
                    wv = ttnn.reshape(o["rw"], (1, self.R * K, 1, 1))
                else:
                    rtt = ttnn.to_layout(self.rt[L], ttnn.TILE_LAYOUT)
                    ib16 = ttnn.to_layout(ttnn.typecast(ttnn.slice(rtt, [0, 0, 16, 0], [1, 1, 17, self.R * K]), ttnn.uint16),
                                          ttnn.ROW_MAJOR_LAYOUT)
                    wv = ttnn.reshape(ttnn.slice(rtt, [0, 0, 17, 0], [1, 1, 18, self.R * K]), (1, self.R * K, 1, 1))
                xmL = ttnn.to_memory_config(o["xm"], ttnn.L1_MEMORY_CONFIG)
                outs = []
                if DF2_EXPB == 1 and DF2_EMROW and ND == 1:   # multi-row kernel: one gu + one dn call per layer
                    d = pool.raw_multi(xmL, ib16, self.R)      # [1, R*K, 1, H]: row r's slots at r*K..r*K+K-1
                    for r in range(self.R):
                        wv_ = ttnn.slice(wv, [0, r * K, 0, 0], [1, (r + 1) * K, 1, 1])
                        dr = ttnn.slice(d, [0, r * K, 0, 0], [1, (r + 1) * K, 1, H])
                        outs.append(ttnn.sum(ttnn.multiply(dr, wv_), dim=1, keepdim=True))
                else:
                    for r in range(self.R):
                        sl = ttnn.slice(ib16, [0, 0, 0, r * K], [1, 1, 1, (r + 1) * K])
                        d = pool.raw(self._row(xmL, r), sl)
                        if DF2_EXPB == 1:
                            wv_ = ttnn.slice(wv, [0, r * K, 0, 0], [1, (r + 1) * K, 1, 1])
                            outs.append(ttnn.sum(ttnn.multiply(d, wv_), dim=1, keepdim=True))
                        else:
                            outs.append(d)
                if DF2_EXPB == 1:
                    o["part"] = ttnn.add(o["sh"], ttnn.concat(outs, dim=2))
                else:
                    dd = ttnn.concat(outs, dim=1)                                  # [1, R*K, 1, H]
                    dm = ttnn.reshape(dd, (1, self.R, K, H))
                    ww = ttnn.reshape(wv, (1, self.R, K, 1))
                    sm = ttnn.sum(ttnn.multiply(dm, ww), dim=2, keepdim=True)      # [1, R, 1, H]
                    o["part"] = ttnn.add(o["sh"], ttnn.permute(sm, (0, 2, 1, 3)))
                if DF2_PROF:
                    if DF2_SYNC: ttnn.synchronize_device(self.mc.mesh)
                    self._add("exp", tb0)
                if DF2_DBG:
                    self._dbg_cap(self._Lidx[id(lay)], xm=o["xm"], sh=o["sh"], moe=o["part"])
            elif kind == "B1" and mdl.pools[L].dedup is not None:
                tb0 = time.time() if DF2_PROF else 0.0
                pool = mdl.pools[L]
                o["part"] = ttnn.add(o["sh"], pool.dedup(pool, o["xm"], *((o["dids"], o["dv"]) if "dids" in o else self._ids_v(L)), self.R))
                if DF2_PROF:
                    if DF2_SYNC: ttnn.synchronize_device(self.mc.mesh)
                    self._add("exp", tb0)
            elif kind == "B1" and MOE_BATCH:
                tb0 = time.time() if DF2_PROF else 0.0
                pool = mdl.pools[L]
                o["part"] = ttnn.add(o["sh"], pool.rows(o["xm"], *self._ids_w(L), self.R))
                if DF2_PROF:
                    if DF2_SYNC: ttnn.synchronize_device(self.mc.mesh)
                    self._add("exp", tb0)
            elif kind == "B1":
                tb0 = time.time() if DF2_PROF else 0.0
                pool = mdl.pools[L]
                rtt = ttnn.to_layout(self.rt[L], ttnn.TILE_LAYOUT)
                outs = []
                for r in range(self.R):
                    sl = ttnn.to_layout(ttnn.typecast(ttnn.slice(rtt, [0, 0, 2 * r, 0], [1, 1, 2 * r + 1, K]), ttnn.uint16),
                                        ttnn.ROW_MAJOR_LAYOUT)
                    w = ttnn.reshape(ttnn.slice(rtt, [0, 0, 2 * r + 1, 0], [1, 1, 2 * r + 2, K]), (1, K, 1, 1))
                    outs.append(pool(self._row(o["xm"], r), sl, w))
                o["part"] = ttnn.add(o["sh"], ttnn.concat(outs, dim=2))
                if DF2_PROF:
                    if DF2_SYNC: ttnn.synchronize_device(self.mc.mesh)
                    self._add("exp", tb0)
            elif kind == "B2":
                o["h"] = inject_rows(o["h"], o["injm"], mc.allreduce(ttnn.add(o["part"], self._ryt(L))))
            elif kind == "B":
                tb0 = time.time() if DF2_PROF else 0.0
                part = o["sh"]                       # same addition order as the 1-row decode: shared + pool, then CPU lane
                pool = mdl.pools[L]
                if pool is not None and pool.dedup is not None:
                    part = ttnn.add(part, pool.dedup(pool, o["xm"], *((o["dids"], o["dv"]) if "dids" in o else self._ids_v(L)), self.R))
                elif pool is not None and MOE_BATCH:
                    part = ttnn.add(part, pool.rows(o["xm"], *self._ids_w(L), self.R))
                elif pool is not None:
                    outs = []
                    rtt = ttnn.to_layout(self.rt[L], ttnn.TILE_LAYOUT)
                    for r in range(self.R):
                        sl = ttnn.to_layout(ttnn.typecast(ttnn.slice(rtt, [0, 0, 2 * r, 0], [1, 1, 2 * r + 1, K]), ttnn.uint16),
                                            ttnn.ROW_MAJOR_LAYOUT)
                        w = ttnn.reshape(ttnn.slice(rtt, [0, 0, 2 * r + 1, 0], [1, 1, 2 * r + 2, K]), (1, K, 1, 1))
                        outs.append(pool(self._row(o["xm"], r), sl, w))
                    part = ttnn.add(part, ttnn.concat(outs, dim=2))
                if DF2_PROF:
                    if DF2_SYNC: ttnn.synchronize_device(self.mc.mesh)
                    self._add("exp", tb0)
                    tb0 = time.time()
                part = ttnn.add(part, self._ryt(L))
                _dbg_part = part
                o["h"] = inject_rows(o["h"], o["injm"], mc.allreduce(part))
                if DF2_DBG:
                    self._dbg_cap(self._Lidx[id(lay)], xm=o["xm"], sh=o["sh"], moe=_dbg_part, h2=o["h"])
                if DF2_PROF:
                    if DF2_SYNC: ttnn.synchronize_device(self.mc.mesh)
                    self._add("inject", tb0)
            elif kind == "PLE":
                o["pk"] = ttnn.to_layout(ttnn.matmul(self.ple_emb, mdl.ple_kp, compute_kernel_config=c), ttnn.ROW_MAJOR_LAYOUT)
                o["pv"] = ttnn.to_layout(ttnn.matmul(self.ple_emb, mdl.ple_vp, compute_kernel_config=c), ttnn.ROW_MAJOR_LAYOUT)
                o["hrm"] = ttnn.to_layout(ttnn.permute(o["h"], (0, 2, 1, 3)), ttnn.ROW_MAJOR_LAYOUT)
            else:
                tb0 = time.time() if DF2_PROF else 0.0
                ttnn.copy(o["h"], self.hbuf)                                             # pre-final streams (MTP input)
                fx, _ = gr_rows(mdl.final, o["h"])
                lgo = ttnn.matmul(fx, mdl.head, compute_kernel_config=c, dtype=ttnn.float32)
                if DF2_TOPK16:
                    lb = ttnn.to_layout(ttnn.typecast(lgo, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
                    o["out"] = ttnn.experimental.topk_large_indices(lb, k=32)   # D3c: exact ties on host
                    o["outv"] = ttnn.gather(lb, dim=3, index=o["out"])          # bf16 values at those ids
                else:
                    o["out"] = ttnn.to_layout(lgo, ttnn.ROW_MAJOR_LAYOUT)
                o["hfin_rm"] = ttnn.to_layout(ttnn.permute(o["h"], (0, 2, 1, 3)), ttnn.ROW_MAJOR_LAYOUT)
                if DF2_PROF:
                    if DF2_SYNC: ttnn.synchronize_device(self.mc.mesh)
                    self._add("head", tb0)

    def _dbg_cap(self, L, **kw):
        e = self._dbg.setdefault(L, {})
        for k, t in kw.items():
            r = ttnn.slice(t, [0, 0, 0, 0], [1, t.shape[1], 1, t.shape[-1]])
            e[k] = [x.float().clone() for x in self.mc.hosts(ttnn.to_layout(r, ttnn.ROW_MAJOR_LAYOUT))]

    def _add(self, k, t0):
        self.tm[k] = self.tm.get(k, 0.0) + time.time() - t0

    def step(self, tokens, trace=True):
        """tokens = [x_p, draft] at positions p, p+1 (p = model pos). Returns (logits [2, vocab], pre-final streams
        [2, 4*H] host fp32). Leaves pos at p+2; call reject() to fall back to p+1."""
        mdl, mc, hrep = self.m, self.mc, self.hrep
        p = mdl.pos[0]
        mdl.use_session(0)
        mdl.tok_sel = {}
        t0 = time.time()
        longs = tuple(self.st[r].prepare(p + r) for r in range(self.R))
        self._longs = longs
        e = torch.stack([mdl.embed[t] for t in tokens]).view(1, 1, self.R, H).expand(1, HC, self.R, H).contiguous().to(torch.bfloat16)
        ttnn.copy_host_to_device_tensor(hrep(e, ttnn.bfloat16, ttnn.TILE_LAYOUT), self.h_in)
        ple = mdl.ples[0]
        emb = (ple.embed_rows_batch(tokens) if PLE_BATCH else torch.stack([ple.embed_rows(t) for t in tokens])).view(
            1, 1, self.R, H).to(torch.bfloat16)
        ttnn.copy_host_to_device_tensor(hrep(emb, ttnn.bfloat16, ttnn.TILE_LAYOUT), self.ple_emb)
        self._add("prep", t0)
        key = longs
        traced = key in self.traces
        plan = self.traces[key][2] if traced else self._plan(longs)
        o, result, hfin = {}, None, None
        for j, seg in enumerate(plan):
            t0 = time.time()
            if traced:
                ttnn.execute_trace(mc.mesh, self.traces[key][0][j], cq_id=0, blocking=False)
                so = self.traces[key][1][j]
                if DF2_SEGPROF:
                    ttnn.synchronize_device(mc.mesh)
                    self._add("seg_" + repr(seg["end"]), t0)
            else:
                self._run(seg["ops"], longs, o)
                so = dict(o)
            self._add("exec", t0)
            end = seg["end"]
            t0 = time.time()
            if end == "h_ple":
                hy = mc.host0(so["hrm"]).float().reshape(self.R, HC * H)
                pk = mc.host0(so["pk"]).float().reshape(self.R, -1); pv = mc.host0(so["pv"]).float().reshape(self.R, -1)
                ds_, self._ple_snaps = [], []
                for r in range(self.R):
                    ds_.append(ple.finish(pk[r], pv[r], hy[r]))
                    if r < self.R - 1:                                          # history / conv after row r
                        self._ple_snaps.append((len(ple.hist) - (self.R - 1 - r), ple.cbuf.clone()))
                self._ple_snap = self._ple_snaps[0] if self._ple_snaps else None
                rows = [(hy[r].to(torch.bfloat16).float() + d).to(torch.bfloat16) for r, d in enumerate(ds_)]
                hn = torch.stack(rows).view(1, self.R, HC, H).permute(0, 2, 1, 3).contiguous()
                ttnn.copy_host_to_device_tensor(hrep(hn, ttnn.bfloat16, ttnn.TILE_LAYOUT), self.ple_buf)
                self._add("ple", t0)
            elif end == "out":
                if DF2_TOPK16:
                    result = self._topk_exact(so["out"], so["outv"])
                else:
                    result = torch.cat([x.float().reshape(self.R, -1) for x in mc.hosts(so["out"])], dim=1)
                hfin = mc.host0(so["hfin_rm"]).float().reshape(self.R, HC * H)
                self._add("out", t0)
            elif end[0] == "b1":
                self._cpu_lane(*self._pend)            # the card runs the resident experts meanwhile
            elif end[0] == "blocks":
                if os.environ.get("SPEC_PROF_READ", "0") == "1":      # split the blocks step: card wait vs host work
                    ttnn.synchronize_device(mc.mesh); self._add("blocks_wait", t0); t0 = time.time()
                for r in range(self.R):
                    if longs[r]:
                        self.st[r].write_indices(p + r, mc.host0(so["tb"][r]).to(torch.int64).numpy().reshape(-1)[:512])
                self._add("blocks", t0)
            elif ROUTE_CARD and self.R > 1 and end[0] == "xm":            # card routing: no D2H read, no host top-k, no rt writes
                L = end[1]
                self._add("read", t0)
                t0 = time.time()
                if mdl.pools[L] is not None:             # no misses (all 256 experts resident): keeps the CPU-lane state
                    if OVERLAP:
                        self._pend = (L, [], None)        # run at the b1 boundary, as the host path does
                    else:
                        self._cpu_lane(L, [], None)
                self._add("setr", t0)
            else:
                L = end[1]
                xr = mc.host0(so["xr"]).float().reshape(self.R, -1).numpy()
                self._add("read", t0)
                t0 = time.time()
                pool = mdl.pools[L]
                rows = np.zeros((ND, 2 * self.R, K), np.float32)
                misses = []
                if DEVROUTE_V and pool is not None and pool.dedup is not None:
                    W = np.ascontiguousarray(xr[:, H:H + K], np.float32)
                    IDX = (2 * np.rint(xr[:, H + K:H + 2 * K]) + np.rint(xr[:, H + 2 * K:H + 3 * K])).astype(np.int64)
                    np.add.at(mdl.experts.stats[L], IDX.reshape(-1), 1)
                    own = IDX % ND
                    MISS = ~(pool.slot_of[own, IDX] >= 0)
                    for r in range(self.R):
                        mdl.tok_sel.setdefault(L, []).append(IDX[r])
                        mdl.hits[L] += (int((~MISS[r]).sum()), int(MISS[r].sum()))
                        misses.append((IDX[r], W[r], MISS[r]))
                elif SETR_C and VEC_ROUTE and pool is not None and pool.dedup is not None and not OVL_STAT and not MOE_BATCH:
                    X = xr[:, H:H + E]
                    Pp = np.exp(X - X.max(1, keepdims=True)); Pp /= Pp.sum(1, keepdims=True)
                    Pp = np.ascontiguousarray(Pp, np.float32)
                    IDX = np.empty((self.R, K), np.int64); W = np.empty((self.R, K), np.float32)
                    MS = np.empty((self.R, K), np.uint8)
                    rc_ = _setr_lib().setr_route(Pp.ctypes.data, self.R, E, K, pool.slot_of.ctypes.data, ND,
                                                 mdl.experts.stats[L].ctypes.data, self._rb[L].data_ptr(), self._rb[L].shape[2],
                                                 self._rb[L].shape[3], IDX.ctypes.data, W.ctypes.data, MS.ctypes.data,
                                                 mdl.hits[L].ctypes.data)
                    assert rc_ == 0
                    MISS = MS.astype(bool)
                    for r in range(self.R):
                        mdl.tok_sel.setdefault(L, []).append(IDX[r])
                        misses.append((IDX[r], W[r], MISS[r]))
                    rows = None                                    # buffer already filled (ids / weights rows of _rb)
                elif VEC_ROUTE and pool is not None:
                    X = xr[:, H:H + E]
                    Pp = np.exp(X - X.max(1, keepdims=True)); Pp /= Pp.sum(1, keepdims=True)
                    IDX = np.argpartition(-Pp, K, axis=1)[:, :K]
                    IDX = np.take_along_axis(IDX, np.argsort(-np.take_along_axis(Pp, IDX, 1), axis=1), 1)
                    PW = np.take_along_axis(Pp, IDX, 1)
                    W = (PW / PW.sum(1, keepdims=True)).astype(np.float32)
                    np.add.at(mdl.experts.stats[L], IDX.reshape(-1), 1)
                    SL = pool.slot_of[:, IDX]                                       # [ND, R, K]
                    ON = (IDX[None] % ND == self._cards[:, :, None]) & (SL >= 0)
                    rows[:, 0::2] = np.where(ON, SL, 0); rows[:, 1::2] = np.where(ON, W[None], 0.0)
                    MISS = ~ON.any(0)                                                # [R, K]
                    for r in range(self.R):
                        mdl.tok_sel.setdefault(L, []).append(IDX[r])
                        mdl.hits[L] += (int((~MISS[r]).sum()), int(MISS[r].sum()))
                        misses.append((IDX[r], W[r], MISS[r]))
                for r in (range(self.R) if not ((VEC_ROUTE or DEVROUTE_V) and pool is not None) else ()):
                    idx, w = mdl.experts.route_logits(xr[r, H:H + E])
                    mdl.experts.stats[L, idx] += 1
                    mdl.tok_sel.setdefault(L, []).append(idx)
                    if pool is not None:
                        sl = pool.slot_of[:, idx]
                        on = (idx % ND == self._cards) & (sl >= 0)
                        rows[:, 2 * r] = np.where(on, sl, 0); rows[:, 2 * r + 1] = np.where(on, w[None, :], 0.0)
                        miss = ~on.any(0)
                    else:
                        miss = np.ones(K, bool)
                    mdl.hits[L] += (int((~miss).sum()), int(miss.sum()))
                    misses.append((idx, w, miss))
                if pool is not None and not (DEVROUTE_V and pool.dedup is not None):
                    if OVL_STAT:                                 # expert overlap of the R rows (resident, per card)
                        wm = rows[:, 1::2, :] > 0; sl_ = rows[:, 0::2, :]
                        for c_ in range(ND):
                            self.ovl[0] += int(wm[c_].sum()); self.ovl[1] += len(np.unique(sl_[c_][wm[c_]]))
                    if rows is None:
                        pass
                    elif pool.dedup is not None:
                        import fl_moe
                        ids_, v_ = fl_moe.pack(rows[:, 0::2, :], rows[:, 1::2, :], rows[:, 1::2, :] > 0)
                        bt = self._rb[L][:, 0]
                        bt[:, 0, :self.R * K] = torch.from_numpy(ids_).to(torch.bfloat16)
                        bt[:, 1:1 + self.R, :K] = torch.from_numpy(v_).to(torch.bfloat16)
                    elif MOE_BATCH:
                        pk = np.stack([rows[:, 0::2, :].reshape(ND, self.R * K), rows[:, 1::2, :].reshape(ND, self.R * K)], 1)
                        self._rb[L][:, 0, :2, :self.R * K] = torch.from_numpy(pk).to(torch.bfloat16)
                    else:
                        self._rb[L][:, 0, :2 * self.R, :K] = torch.from_numpy(rows).to(torch.bfloat16)
                    if DF2_EXPB and ND == 1:                    # packed ids / weights ride in the same rt copy (rows 16/17):
                        rr_ = self._rb[L][0, 0, :2 * self.R, :K]   # PACK BEFORE THE COPY - after it the card sees the
                        self._rb[L][0, 0, 16, :self.R * K] = rr_[0::2].reshape(-1)   # previous step's routing (landmine,
                        self._rb[L][0, 0, 17, :self.R * K] = rr_[1::2].reshape(-1)   # notes 6 Dec "pack before the copy")
                    h_ = self._rh[L] if self._borrowed else ttnn.from_torch(self._rb[L], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                                           mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=0))
                    ttnn.copy_host_to_device_tensor(h_, self.rt[L])
                self._add("setr", t0)
                if OVERLAP and pool is not None:
                    self._pend = (L, misses, xr)           # computed at the b1 boundary, overlapped with the card
                else:
                    self._cpu_lane(L, misses, xr)
        self._set_pos(p + self.R)
        self._sel = mdl.tok_sel                    # per layer: [row-0 experts, row-1 experts]; adapt() after the decision
        if trace and not traced and os.environ.get("FLASH_TRACE", "1") == "1":
            self._capture(longs, plan)
        return result, hfin

    def _cpu_lane(self, L, misses, xr):
        """Misses of layer L (both rows) on the CPU lane, result rows into ry[L]."""
        mdl, mc = self.m, self.mc
        t0 = time.time()
        ys, anymiss = np.zeros((self.R, H), np.float32), False
        if CPU_ROWS:
            gu, dn = mdl.experts.maps[L]
            rr = [r for r, (idx, w, miss) in enumerate(misses) if miss.any()]
            if rr:
                yr = bfp.experts_rows([([gu[e] for e in misses[r][0][misses[r][2]]], [dn[e] for e in misses[r][0][misses[r][2]]],
                                        misses[r][1][misses[r][2]], xr[r, :H]) for r in rr], 4, 4, H, I)
                ys[rr] = yr
                anymiss = True
        else:
          for r, (idx, w, miss) in enumerate(misses):
            if miss.any():
                gu, dn = mdl.experts.maps[L]
                ys[r] = bfp.experts([gu[e] for e in idx[miss]], 4, [dn[e] for e in idx[miss]], 4, w[miss], H, I,
                                    np.ascontiguousarray(xr[r, :H]))
                anymiss = True
        self._add("cpu_lane", t0)
        t0 = time.time()
        if RY_RM:
            if anymiss or not self.ry_zero[L]:
                b = self._ryb[L]
                if anymiss:
                    b[0, 0].copy_(torch.from_numpy(ys).to(torch.bfloat16))
                else:
                    b.zero_()
                h_ = self._ryh[L] if self._ry_borrowed else ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                                           mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=0))
                ttnn.copy_host_to_device_tensor(h_, self.ry_rm[L])
                self.ry_zero[L] = not anymiss
        elif anymiss:
            ttnn.copy_host_to_device_tensor(mc.host_parts([torch.from_numpy(ys).view(1, 1, self.R, H).to(torch.bfloat16), self.zrows[1]],
                                                          ttnn.bfloat16, ttnn.TILE_LAYOUT), self.ry[L])
            self.ry_zero[L] = False
        elif not self.ry_zero[L]:
            ttnn.copy_host_to_device_tensor(mc.host_parts(self.zrows, ttnn.bfloat16, ttnn.TILE_LAYOUT), self.ry[L])
            self.ry_zero[L] = True
        self._add("cpu", t0)

    def _set_pos(self, q):
        self.m.pos[0] = q
        for lay in self.m.layers:
            if lay["type"] != "linear_attention":
                lay["mix"].pos[0] = q

    def adapt(self, rows):
        """Expert-cache adaptation from the accepted rows only (a rejected row must not move expert placement)."""
        mdl = self.m
        if mdl.swaps_per_token > 0:
            t0 = time.time()
            mdl.tok_sel = {L: np.concatenate(v[:rows]) for L, v in self._sel.items()}
            mdl._adapt(); self._add("swap", t0)

    def reject(self):
        """The (first) draft was wrong: back to the state after row 0."""
        self.restore(1)

    def restore(self, keep):
        """Keep the first `keep` rows (1 .. self.R-1) of the last verify pass: GDN / conv and PLE snapshots after row keep-1,
        positions p + keep."""
        mdl = self.m
        fused = os.environ.get("DF2_GDNFUSE", "0") == "1"
        for L, snaps in self.snap.items():
            sr, sc = snaps[keep - 1]
            rec, conv = mdl.layers[L]["states"][0]
            if fused:
                fst = getattr(mdl.layers[L]["mix"], "_fused_states", None)
                if fst is not None:                      # rec state after row keep-1 = fused per-token row keep-1
                    shp = list(fst.shape)                # [1, R, nv, dk, dv]
                    sr = ttnn.reshape(ttnn.slice(fst, [0, keep - 1, 0, 0, 0], [1, keep] + shp[2:]),
                                      list(rec.shape))
                    if sr.dtype != rec.dtype:
                        sr = ttnn.typecast(sr, rec.dtype)
            if L in self.xwin:                           # conv state after row keep-1 = window rows keep .. keep+2
                xw = self.xwin[L]
                sc = ttnn.slice(xw, [0, keep, 0], [1, keep + 3, xw.shape[-1]])
            ttnn.copy(sr, rec); ttnn.copy(sc, conv)
        for L, snaps in self.qsnap.items():
            mx, sn = mdl.layers[L]["mix"], snaps[keep - 1]
            ttnn.copy(sn[0], mx.win[0]); ttnn.copy(sn[1], mx.ring[0]); ttnn.copy(sn[2], mx.kcw[0])
        ple = mdl.ples[0]
        n, cb = self._ple_snaps[keep - 1]
        del ple.hist[n:]
        ple.cbuf = cb
        self._set_pos(mdl.pos[0] - (self.R - keep))

    def _topk_exact(self, ids_t, vals_t):
        """D3c: on-card top-32 + gathered bf16 values -> host reorder by (-value, id), first 16.
        Reproduces torch.sort(descending, stable)[:, :16] on the bf16 logits (probe: 0/128 id diffs on random
        and tie-heavy rows; plain on-card top-16 differed 31/128 and 69/128). Rank order: top-1 first, so
        argmax = result[:, 0]. ND=1 only. Stashes self.last_ids16 / self.last_vals16."""
        ids = torch.cat([x.to(torch.int64).reshape(self.R, -1) for x in self.mc.hosts(ids_t)], dim=1)
        vals = torch.cat([x.float().reshape(self.R, -1) for x in self.mc.hosts(vals_t)], dim=1)
        k = 16
        oi = torch.empty((self.R, k), dtype=torch.int64)
        ov = torch.empty((self.R, k), dtype=torch.float32)
        for r in range(self.R):
            pairs = sorted(zip(vals[r].tolist(), ids[r].tolist()), key=lambda t: (-t[0], int(t[1])))[:k]
            ov[r] = torch.tensor([p[0] for p in pairs])
            oi[r] = torch.tensor([int(p[1]) for p in pairs])
        self.last_ids16, self.last_vals16 = oi, ov
        return oi

    def _capture(self, longs, segs):
        from flash_qsa import bump_views
        bump_views(self.st)
        mc = self.mc
        tids, outs, o = [], [], {}
        for seg in segs:
            tid = ttnn.begin_trace_capture(mc.mesh, cq_id=0)
            __import__("flash_qsa").QSAAttention.trace_epoch = getattr(__import__("flash_qsa").QSAAttention, "trace_epoch", 0) + 1
            self._run(seg["ops"], longs, o)
            ttnn.end_trace_capture(mc.mesh, tid, cq_id=0)
            tids.append(tid); outs.append(dict(o))

        def l1(t):
            if isinstance(t, (list, tuple)):
                return any(l1(x) for x in t)
            try:
                return t.memory_config().buffer_type == ttnn.BufferType.L1
            except Exception:
                return False
        outs = [{k: v for k, v in d.items() if not l1(v)} for d in outs]
        o.clear()
        self.traces[longs] = (tids, outs, segs)


class TPSpec:
    """Greedy speculative decode with one MTP draft per step. generate() returns the emitted tokens."""

    def __init__(self, model, mtp, dec1):
        self.m, self.mtp, self.dec1 = model, mtp, dec1
        if os.environ.get("FLASH_HOSTSET", "0") == "1":                 # dense files (incl. the MTP's) out of the page cache
            import fl_hostset
            fl_hostset.after_build(model)
        if os.environ.get("FLASH_INPROJ_DS", "1") == "1":               # DRAM-sharded GDN in-proj, before any capture
            import fl_inproj
            fl_inproj.build_all(model)
        if os.environ.get("FLASH_HC_FUSED", "1") == "1":                # build every fused HC before any capture
            import fl_hc
            grs = [lay[k] for lay in model.layers for k in ("gra", "grm") if k in lay] + [model.final]
            grs += [mtp.lay[k] for k in ("gra", "grm") if k in mtp.lay] + [mtp.mixer]
            for gr in grs:
                fl_hc.get(gr, model.mc.mesh)
        self.adaptive = ADAPTIVE and DRAFTS > 1
        self.vers = {R: TPVerify(model, R)}
        if self.adaptive:
            for k_ in range(DRAFTS - 1, 0, -1):            # DRAFTS=2: {3, 2} as before; DRAFTS=3: {4, 3, 2}
                if k_ == 1 or DRAFTS >= 3:
                    self.vers[k_ + 1] = TPVerify(model, k_ + 1)
            self.kset = sorted(r_ - 1 for r_ in self.vers)
            print(f"[spec] adaptive drafts: k in {tuple(self.kset)}, window {AD_WINDOW}, theta {AD_THETA}"
                  + (f", theta3 {AD_THETA3}" if DRAFTS >= 3 else ""), flush=True)
        self.ver = self.vers[R]
        self.k_now = DRAFTS
        self.acc_hist = []
        self.acc2_hist = []   # draft 2 accepted, given draft 1 accepted (passes with k >= 2)
        self.acc3_hist = []   # draft 3 accepted, given drafts 1, 2 accepted (passes with k >= 3)
        self.kt = {}          # KRULE: EMA of the pass wall time per k
        self.k_hold = 0
        self.think_open, self.think_close = _think_ids()
        self.in_think = False
        if self.adaptive:
            print(f"[spec] adaptive mode {AD_MODE}, think ids {self.think_open}/{self.think_close}", flush=True)
        self.stats = dict(steps=0, accepted=0, emitted=0)
        self.k_pass, self.src, self.sfx = None, "m", None
        self.sfx_pend, self.sfx_hist, self.macc_hist = [], [], []
        if SFX_MODE != "0":
            assert self.adaptive, "the suffix drafter runs in the adaptive step (SPEC_ADAPTIVE=1, SPEC_DRAFTS >= 2)"
            print(f"[spec] suffix drafter {SFX_MODE}, n {SFX_NMIN}..{SFX_NMAX}, use >= {SFX_NUSE}, window {SFX_W}, "
                  f"margin {SFX_MARGIN}, chain kept {SFX_CHAIN}", flush=True)

    def _track_think(self, toks):
        for t in toks:
            if t == self.think_open:
                self.in_think = True
            elif t == self.think_close:
                self.in_think = False

    def _vtag(self, v):
        return f"v{v.R}" if self.adaptive else ""

    def _next_k(self):
        """Draft count for the next pass from the draft-1 acceptance of the last AD_WINDOW passes (fixed rule)."""
        if not self.adaptive:
            return DRAFTS
        if AD_MODE in ("think", "think_window"):
            if self.in_think:
                return 1
            if AD_MODE == "think":
                return DRAFTS
        h = self.acc_hist[-AD_WINDOW:]
        if len(h) < AD_WINDOW // 2:
            return self.k_now
        if KRULE == "rate" and DRAFTS >= 3:
            if self.m.pos[0] < KR_CTX:                           # short context: the old (1, 2) window rule
                return 2 if sum(h) / len(h) >= AD_THETA else 1
            if not getattr(self, "kr_long", False):              # first pass past the threshold: start at k = 3
                self.kr_long, self.k_hold = True, 0
                return 3
            return self._next_k_rate(h)
        if sum(h) / len(h) < AD_THETA:
            return 1
        if DRAFTS < 3:
            return DRAFTS
        h2 = self.acc2_hist[-AD_WINDOW:]
        if len(h2) < AD_WINDOW // 2:
            return max(2, self.k_now)
        return 3 if sum(h2) / len(h2) >= AD_THETA3 else 2

    def _shadow(self, sp):
        """auto: score pending suffix proposals against the tokens now known; register sp (made at len(t))."""
        t = self.sfx.t
        keep_ = []
        for L, q in self.sfx_pend:
            n = min(len(q), len(t) - L)
            m = 0
            while m < n and t[L + m] == q[m]:
                m += 1
            if m < n or n == len(q):                       # mismatch known, or fully checked
                self.sfx_hist.append(m)
                sh = self.stats.setdefault("sfx_shadow", [0, 0])
                sh[0] += 1; sh[1] += m
            else:
                keep_.append((L, q))
        self.sfx_pend = keep_
        if sp:
            self.sfx_pend.append((len(t), list(sp)))

    def _sfx_good(self):
        h = self.sfx_hist[-SFX_W:]
        if len(h) < max(1, SFX_W // 2):
            return False
        hm = self.macc_hist[-AD_WINDOW:]
        mm = sum(hm) / len(hm) if hm else 0.0
        return sum(h) / len(h) >= mm + SFX_MARGIN

    def _next_k_rate(self, h):
        mean = lambda x, d: sum(x) / len(x) if len(x) >= max(1, AD_WINDOW // 4) else d
        a1 = sum(h) / len(h)
        a2 = mean(self.acc2_hist[-AD_WINDOW:], 0.8)
        a3 = mean(self.acc3_hist[-AD_WINDOW:], KR_A3)
        E = {1: 1 + a1, 2: 1 + a1 + a1 * a2, 3: 1 + a1 + a1 * a2 + a1 * a2 * a3}
        if not self.kt:
            return self.k_now
        kref = 2 if 2 in self.kt else next(iter(self.kt))       # priors relative to a measured k (not T3 taken as T2)
        T = {k: self.kt.get(k, self.kt[kref] * KR_T[k - 1] / KR_T[kref - 1]) for k in (1, 2, 3)}
        sc = {k: E[k] / T[k] for k in (1, 2, 3)}
        self.k_hold += 1
        self.k_pass_n = getattr(self, "k_pass_n", 0) + 1
        if getattr(self, "k_probe_left", 0) > 0:                 # in a probe of the other k
            self.k_probe_left -= 1
            if self.k_probe_left > 0:
                return self.k_now
            self.k_hold = KR_HOLD                                # probe over: decide now on measured values
        best = max(sc, key=sc.get)
        if best != self.k_now and self.k_hold >= KR_HOLD and sc[best] > sc[self.k_now] * (1 + KR_MARGIN):
            self.k_hold = 0
            return best
        if self.k_now in (2, 3) and self.k_pass_n % KR_EXPLORE == 0 and a1 >= AD_THETA:
            self.k_probe_left = KR_PROBE                         # periodic probe of the other of 2 / 3
            return 5 - self.k_now
        return self.k_now

    def _step_ad(self, trace):
        """Adaptive: the pass uses k_now drafts with the (k_now+1)-row verify; the next k from the window."""
        k = self.k_now if self.k_pass is None else self.k_pass
        src = self.src
        t_pass = time.time()
        v, p = self.vers[k + 1], self.m.pos[0]
        self.drafts_in = list(self.drafts[:k])
        lg, _ = v.step([self.x] + self.drafts[:k], trace=trace)
        ids_ = [int(t) for t in (lg if lg.dim() == 1 else lg.argmax(-1))]
        a = 0
        while a < k and self.drafts[a] == ids_[a]:
            a += 1
        keep = a + 1
        if keep < v.R:
            v.restore(keep)
        v.adapt(keep)
        emitted = ids_[:keep]
        if src == "m":
            self.acc_hist.append(int(self.drafts[0] == ids_[0]))
            self.macc_hist.append(a)
            mx = self.stats.setdefault("mtp", [0, 0, 0])      # MTP passes: [passes, drafts offered, accepted]
            mx[0] += 1; mx[1] += k; mx[2] += a
        else:
            sx = self.stats.setdefault("sfx", [0, 0, 0])     # suffix passes: [passes, drafts offered, accepted]
            sx[0] += 1; sx[1] += k; sx[2] += a
        if k >= 2 and a >= 1 and src == "m":
            self.acc2_hist.append(int(a >= 2))
        if k >= 3 and a >= 2 and src == "m":
            self.acc3_hist.append(int(a >= 3))
        ap = self.stats.setdefault("apos", {})            # per draft position: [offered, accepted] (conditional)
        for j in range(min(k, a + 1)):
            ap.setdefault(j + 1, [0, 0])[0] += 1
            ap[j + 1][1] += int(j < a)
        self._track_think(emitted)
        self.k_now = self._next_k()
        self.mtp.after_launch = self.m.swap_issue
        d = [int(self.mtp.fast(keep, emitted, v.hbuf, v.st, v._longs, p, trace=trace, tag=self._vtag(v)).argmax())]
        sp = []
        if self.sfx is not None:
            self.sfx.extend(emitted)
            sp, n_ = self.sfx.propose(DRAFTS)
            if SFX_MODE == "auto":
                self._shadow(sp if n_ >= SFX_NUSE else [])
                if sp and not (n_ >= SFX_NUSE and self._sfx_good()):
                    sp = []
            elif sp and SFX_MODE == "agree" and sp[0] != d[0]:
                sp = []
        if sp:
            if SFX_CHAIN:
                dm = d[-1]
                for jj in range(1, self.k_now):
                    dm = int(self.mtp.chain(dm, p + keep - 1 + jj, trace=trace).argmax())
            d, self.k_pass, self.src = list(sp), len(sp), "s"
        else:
            self.k_pass, self.src = None, "m"
            for jj in range(1, self.k_now):
                d.append(int(self.mtp.chain(d[-1], p + keep - 1 + jj, trace=trace).argmax()))
        self.x, self.drafts, self.draft = emitted[-1], d, d[0]
        self.stats["steps"] += 1; self.stats["accepted"] += a; self.stats["emitted"] += keep
        self.stats.setdefault("k_used", {}).setdefault(k, 0)
        if KRULE == "rate":                               # pass wall time EMA per k (outliers > 2x clipped)
            dt = time.time() - t_pass
            old = self.kt.get(k)
            self.kt[k] = dt if old is None else 0.9 * old + 0.1 * min(dt, 2 * old)
        if os.environ.get("SPEC_LOG"):
            self.m.dbg_log.append(("pass", k, list(self.drafts_in), list(emitted), list(d)))
        self.stats["k_used"][k] += 1
        return emitted

    def _step_k(self, trace):
        """k drafts: verify [x, d1 .. dk], keep the rows up to the first wrong draft (+ the bonus token), roll back the
        rest, MTP over the kept rows (first new draft), then k-1 chained MTP rows."""
        v, p, k = self.ver, self.m.pos[0], DRAFTS
        din_ = list(self.drafts)
        lg, _ = v.step([self.x] + self.drafts, trace=trace)
        ids_ = [int(t) for t in (lg if lg.dim() == 1 else lg.argmax(-1))]
        a = 0
        while a < k and self.drafts[a] == ids_[a]:
            a += 1
        keep = a + 1
        if keep < R:
            v.restore(keep)
        v.adapt(keep)
        emitted = ids_[:keep]
        d = [int(self.mtp.fast(keep, emitted, v.hbuf, v.st, v._longs, p, trace=trace).argmax())]
        for j in range(1, k):
            d.append(int(self.mtp.chain(d[-1], p + keep - 1 + j, trace=trace).argmax()))
        self.x, self.drafts, self.draft = emitted[-1], d, d[0]
        if os.environ.get("SPEC_LOG"):
            self.m.dbg_log.append(("pass", len(din_), din_, list(emitted), list(d)))
        self.stats["steps"] += 1; self.stats["accepted"] += a; self.stats["emitted"] += keep
        self.stats.setdefault("hist", [0] * (k + 1))[a] += 1
        return emitted

    def warmup(self, pf, ids, C, long_ids=None):
        """Short-context round with ids, then (long_ids: > 2048 tokens) the same round at long context, where the
        verify and the MTP switch to their long plans (host block step per QSA layer). All before any capture."""
        self._warm_round(pf, ids, C)
        if long_ids is not None:
            assert len(long_ids) > 2048 + 64, "the long round needs a context with more than 512 index blocks"
            self._warm_round(pf, long_ids, C)

    def capture_all(self):
        """After warmup(): capture every decode trace variant now, in a fixed order (plain 1-row short/long, verify
        short / long / mixed, MTP R=2/R=1 short / long / mixed), so the first long request does not pay the capture
        and no capture happens between other replays later. Returns the seconds it took."""
        t0 = time.time()
        v, F, T = self.ver, False, True
        for lg in (F, T):
            if (0, lg) not in self.dec1.traces:
                self.dec1._capture(0, lg)
        for v in self.vers.values():
            Rv = v.R
            pats = [(F,) * Rv, (T,) * Rv] + [(F,) * i + (T,) * (Rv - i) for i in range(1, Rv)]   # short, long, boundary
            for longs in pats:
                if longs not in v.traces:
                    v._capture(longs, v._plan(longs))
            for longs in pats:
                for r in range(Rv, 0, -1):
                    self.mtp.capture(r, longs, v.st, v.hbuf, tag=self._vtag(v))
        if DRAFTS > 1:
            for lg_ in (F, T):
                self.mtp.capture(1, (lg_,), self.mtp.cst, self.mtp.hbuf_out, tag="chain")
        ttnn.synchronize_device(self.m.mc.mesh)
        return time.time() - t0

    def _warm_round(self, pf, ids, C):
        """Run every decode path once eagerly BEFORE the first trace capture (plain 1-row step, 2-row verify + reject,
        MTP fast R=2 / R=1, MTP prefill rows). Ops such as all_gather_async keep program-cache-owned device buffers;
        created after another trace exists, they sit in memory that trace's replays overwrite (the prompt-2 hang of
        15 Nov: the 2-row verify all-gathers were set up after the 1-row decode capture). Leaves the session reset."""
        m, v = self.m, self.ver
        assert not self.dec1.traces and not any(x.traces for x in self.vers.values()) and not self.mtp.traces, \
            "warm-up must run before any capture"
        P = len(ids)
        m.reset(0); self.mtp.reset(0)
        pf.mtp, self.mtp.next_ids = self.mtp, ids
        lg = pf.prefill(0, 0, ids + [0] * (C - P), P)
        pf.mtp = None
        t = int(lg.argmax())
        self.dec1.step(0, t, trace=False)
        for v in self.vers.values():
            v.step([t] * v.R, trace=False)
            p = m.pos[0] - v.R
            for r in range(v.R, 0, -1):
                self.mtp.fast(r, [t] * r, v.hbuf, v.st, v._longs, p, trace=False, tag=self._vtag(v))
            v.restore(1)
            m.pos[0] = p + 1
        if DRAFTS > 1:
            self.mtp.chain(t, p + 1, trace=False)
        ttnn.synchronize_device(m.mc.mesh)
        m.reset(0); self.mtp.reset(0)

    def start(self, prompt_ids, h_prompt, first_token):
        """After the main prefill of the prompt: MTP pass over the prompt rows, draft for the token after first_token."""
        P = len(prompt_ids)
        self.mtp.reset(0)
        for t in range(P - 1):
            self.mtp.step(0, t, h_prompt[:, t, :].reshape(-1), prompt_ids[t + 1])
        self.x = first_token                                             # emitted, not yet consumed by the main model
        self.draft = int(self.mtp.step(0, P - 1, h_prompt[:, P - 1, :].reshape(-1), first_token).argmax())

    def start_fast(self, P, first_token):
        """After a main prefill with the MTP prefill hook (prompt rows 0..P-2 cached): MTP row P-1 with the first token,
        then DRAFTS - 1 chained MTP rows for the further drafts."""
        v = self.ver
        longs = (v.st[0].prepare(P - 1),) + (False,) * (R - 1)
        self.x = first_token
        self.draft = int(self.mtp.fast(1, [first_token], self.mtp.hlast, v.st, longs, P - 1, trace=False).argmax())
        self.drafts = [self.draft]
        self.acc_hist = []
        self.acc2_hist = []
        self.acc3_hist = []
        self.k_hold = 0
        self.in_think = False
        self._track_think(list(self.m.ples[0].hist) + [first_token])
        if os.environ.get("SPEC_LOG"):
            self.m.dbg_log = getattr(self.m, "dbg_log", []); self.m.dbg_log.append(("start", int(first_token), bool(self.in_think)))
        self.k_now = self._next_k() if AD_MODE in ("think", "think_window") else DRAFTS
        if KRULE == "rate" and DRAFTS >= 3:
            self.kr_long = P >= KR_CTX
            self.k_now = 3 if self.kr_long else 2                # long context starts at k = 3 (probes k = 2)
        self.k_pass, self.src = None, "m"
        self.sfx_pend, self.sfx_hist, self.macc_hist = [], [], []
        if SFX_MODE != "0":
            hist = getattr(self.mtp, "next_ids", None)
            hist = list(hist)[:P] if hist is not None and len(hist) >= P else list(self.m.ples[0].hist)
            self.sfx = SuffixIndex(hist + [first_token])
        for j in range(1, DRAFTS):
            self.drafts.append(int(self.mtp.chain(self.drafts[-1], P - 1 + j, trace=False).argmax()))

    def step(self, trace=True):
        """One verify pass. Returns the list of newly emitted tokens (1 .. DRAFTS + 1)."""
        if self.adaptive:
            return self._step_ad(trace)
        if DRAFTS > 1:
            return self._step_k(trace)
        p = self.m.pos[0]
        lg, hfin = self.ver.step([self.x, self.draft], trace=trace)
        y0 = int(lg[0].argmax())
        self.stats["steps"] += 1
        if os.environ.get("SPEC_DBG_H", "0") == "1":
            # debug: the streams the MTP will read (verify's hbuf) vs the host read of the same verify output
            v = self.ver
            hb = self.m.mc.host0(ttnn.to_layout(ttnn.permute(v.hbuf, (0, 2, 1, 3)), ttnn.ROW_MAJOR_LAYOUT)).float().reshape(2, -1)
            d_pre = float((hb - hfin).abs().max())
            self._dbg = getattr(self, "_dbg", [])
            self._dbg.append(dict(step=self.stats["steps"], pos=p, hbuf_vs_hfin_before_adapt=d_pre))
        if os.environ.get("SPEC_FAST_MTP", "1") == "1":
            v = self.ver
            if y0 == self.draft:
                y1 = int(lg[1].argmax())
                v.adapt(2)
                if os.environ.get("SPEC_DBG_H", "0") == "1":
                    hb = self.m.mc.host0(ttnn.to_layout(ttnn.permute(v.hbuf, (0, 2, 1, 3)), ttnn.ROW_MAJOR_LAYOUT)).float().reshape(2, -1)
                    self._dbg[-1]["hbuf_vs_hfin_after_adapt"] = float((hb - hfin).abs().max())
                self.draft = int(self.mtp.fast(2, [y0, y1], v.hbuf, v.st, v._longs, p, trace=trace).argmax())
                self.x = y1
                self.stats["accepted"] += 1; self.stats["emitted"] += 2
                return [y0, y1]
            v.reject(); v.adapt(1)
            if os.environ.get("SPEC_DBG_H", "0") == "1":
                hb = self.m.mc.host0(ttnn.to_layout(ttnn.permute(v.hbuf, (0, 2, 1, 3)), ttnn.ROW_MAJOR_LAYOUT)).float().reshape(2, -1)
                self._dbg[-1]["hbuf_vs_hfin_after_adapt"] = float((hb - hfin).abs().max())
            self.draft = int(self.mtp.fast(1, [y0], v.hbuf, v.st, v._longs, p, trace=trace).argmax())
            self.x = y0
            self.stats["emitted"] += 1
            return [y0]
        if y0 == self.draft:
            y1 = int(lg[1].argmax())
            self.mtp.step(0, p, hfin[0], y0)                              # MTP row p (KV only)
            self.draft = int(self.mtp.step(0, p + 1, hfin[1], y1).argmax())
            self.x = y1
            self.ver.adapt(2)
            self.stats["accepted"] += 1; self.stats["emitted"] += 2
            return [y0, y1]
        self.ver.reject()
        self.ver.adapt(1)
        self.draft = int(self.mtp.step(0, p, hfin[0], y0).argmax())
        self.x = y0
        self.stats["emitted"] += 1
        return [y0]
