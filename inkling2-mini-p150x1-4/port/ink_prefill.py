"""ink2 M3: batched prefill for InklingTT (1 card). A chunk of M tokens (M = multiple of 32) runs through all 48 visits as
[1,1,M,*] tensors with plain ttnn ops; the cross-token state (K/V caches, conv histories, pos) is written into the SAME
buffers the decode trace uses, so decoding continues right after. Mirrors InklingTT._forward / layer / _attn_qm
(the validated decode path) row by row:
- attention residual reads: per source the bf16 rms row, scores = rms @ (q / sqrt(H)) per query row, softmax over the
  sources (fp32), weighted sum of the rms rows;
- attention: explicit scores over [cache slots before the chunk | the chunk's own keys], bias = the per-token bf16
  table gathered by a host-built index (ttnn.embedding over [M * TBL] rows), sink as a zero-value slot;
- convs: x shifted by row-major slices of [h3, h2, h1, x], histories updated from the last valid rows;
- MoE: dense over all 128 experts (batched matmul), non-selected experts weighted 0 (selection = top-8 of
  sigmoid + bias, renormalised x RSCALE x 4 x 25 like route8 + the folded caps).
"""
import math
import os
import time
import torch
import ttnn
import ink_w as W
from ink_tt import BF16, F32, TILE, DRAM, TBL, LL, L, ALG

RM = ttnn.ROW_MAJOR_LAYOUT
BSDEC = os.environ.get("INK_PF_BSDEC", "1") == "1"   # bsfp4: bsfp4 expert layers decoded per chunk into a BF8 scratch (BsDec)
QHOST = os.environ.get("INK_PF_QHOST", "1") == "1"   # ink2 S25: static query / P matrices: host copies kept across prompts
TBL1 = os.environ.get("INK_PF_TBL1", "1") == "1"     # ink2 S25: bias table = [r | sink | 1] @ [P; sinkrow; maskrow], one bf16 matmul
COMB2 = os.environ.get("INK_PF_COMB2", "1") == "1"
PFCSW = os.environ.get("INK_PF_CSW", "1") == "1"   # ink2 S27: capped SwiGLU as one program (CSwiGLU full tiles)
TBL_L1 = os.environ.get("INK_PF_TBL_L1", "1") == "1"   # ink2 S26: band-gather table in L1   # ink2 S25: MoE combine = blockI @ (gather_kmajor * w), no padded batched matmul
PF_ONCE = os.environ.get("INK_PF_BSDEC_ONCE", "1") == "1"   # bsfp4 S27: one BsDec per visit (all used experts)
SDPA_PF = os.environ.get("INK_PF_SDPA", "1") == "1"
PF_EMM_NC = int(os.environ.get("INK_PF_EMM_CORES", "64"))   # bsfp4 S39: prefill ExpertMM core count (decode default 64)
PFX = os.environ.get("INK_PF_PFX", "1") == "1"   # bsfp4 S50: default on (v3, 1 card): expert parts per chunk 435 -> 293 ms, sky gate equal, GSM8K-10 10/10
PFX2 = os.environ.get("INK_PF_PFX2", "0") == "1"   # bsfp4 S41: PFX with expert-major groups   # bsfp4 S40: expert matmuls straight from the bsfp4 codes (ink_pfx), no BsDec stack
CROUTE = os.environ.get("INK_PF_CROUTE", "1") == "1"   # bsfp4 S35: on-card routing (ink_croute): only cnt is read back
PFG = os.environ.get("INK_PF_PFG", "0") == "1"   # bsfp4 PF3: grouped expert kernel (ink_pfg) for the bsfp4 layers, 1 card
CTLT = os.environ.get("INK_PF_CTLT", "1") == "1"   # bsfp4: controller gates as one matmul + one tail program
ARES = os.environ.get("INK_PF_ARES", "1") == "1"   # bsfp4: attention-residual read as two programs (ink_arespf)
KVW = os.environ.get("INK_PF_KVW", "1") == "1"   # bsfp4 TR3: K/V cache write kernel, position from the chunk-params tensor
KVPFG = os.environ.get("INK_PF_KVPFG", "1") == "1"   # ink2 S133: global visits: KVPF norm + global-layout buffers (needs CPFG)
OGATE = os.environ.get("INK_PF_OGATE", "0") == "1"   # ink2 S146: attention-output gate in one program (opt-in; bitwise vs the chain on 1 card / EP=2 / EP=4, port plan 17.0q)
FPA = os.environ.get("INK_PF_FPA", "1") == "1"   # ink2 S137: flash prefill attention for local visits (opt-in)
FPA_CSRC = os.environ.get("INK_PF_FPA_CSRC", "0") == "1"   # ink2 S141: FPA reads ring / band / far keys from the caches (KVPF skips the copy)
FPA_MIN = int(os.environ.get("INK_PF_FPA_MIN", "1024"))   # FPA only for chunks of >= FPA_MIN rows (512: BiasT + SDPA is faster)
FPAG = os.environ.get("INK_PF_FPAG", "1") == "1"   # ink2 S137d: FPA for the global visits (opt-in)   # ink2 S133: global visits: KVPF norm + global-layout buffers (needs CPFG)
CPFG = os.environ.get("INK_PF_CPFG", "1") == "1"   # ink2 S132: the global visits dynamic k / v conv by ConvPF (DYN); default on together with KVPFG (gates pass: S133)
BTG = os.environ.get("INK_PF_BTG", "1") == "1"   # ink2 S130: global-visit band bias by BiasT (global mode)
KVPF8 = os.environ.get("INK_PF_KVPF8", "1") == "1"   # ink2 S127: KVPF with BF8 caches (BF8 kb, row merges)
KVW8 = os.environ.get("INK_PF_KVW8", "1") == "1"   # ink2 S126: BF8 caches written by kvw8_dm (else the bf16 round trip)
CPF = os.environ.get("INK_PF_CPF", "1") == "1"   # ink2 S124: the static 4-tap convs by ConvPF (ink_convpf); default on (Sebastian's margin rule: sky 16/16, raw 15/16)
KWIN = os.environ.get("INK_PF_KWIN", "1") == "1"   # ink2 S122: per row block only its key window (SDPA + BiasT)
BT = os.environ.get("INK_PF_BT", "1") == "1"   # ink2 S120: BiasPF's bias by BiasT (ink_biast, matmuls) instead of the RISC shift
BPF = os.environ.get("INK_PF_BPF", "1") == "1"   # ink2 S114: local-visit bias tiles by BiasPF (ink_biaspf)
KVPF = os.environ.get("INK_PF_KVPF", "1") == "1"   # ink2 S113: fused local k / v side (ink_kvpf)
BGK = os.environ.get("INK_PF_BGK", "1") == "1"   # bsfp4 S34: band gather of the bias by one program (ink_bgk), needs INK_PF_TBL_L1   # fused prefill SDPA with the per-head bias as attn_mask (band-only gather)


class LazyIdx(dict):
    """ink2 S140: the band index tables (M x (A + 32 + M) int64 on the host, then uploaded) are built only when read:
    the BiasT / FPA paths never read them, and the global one grew with p0 (~560 MB per build at 32k, every chunk)."""
    def __init__(self, pf, vals=None):
        super().__init__(vals or {})
        self.pf = pf
        if os.environ.get("INK_PF_LAZYIDX", "1") == "0":   # the old behaviour (both tables every chunk), for A/B
            for loc in (True, False):
                if loc not in self:
                    self[loc] = pf._idx(loc)

    def __missing__(self, loc):
        t = self.pf._idx(loc)
        self[loc] = t
        return t


class Prefill:
    def __init__(self, m):
        self.m, self.d = m, m.d
        from ink_tt import BSFP4
        assert not BSFP4 or BSDEC, "batched prefill uses the BF8 expert stacks: run with INK_BSFP4=0 or INK_PF_BSDEC=1"
        d = self.d
        self.NH, self.NKV = m.nh, m.nkv
        self.NG = self.NH // self.NKV
        self.hifi, self.hifi2 = d.hifi, d.hifi2
        self._qcols = {}
        self._zblk = None
        self._qhost = {}   # S25: id(q) -> (host matrix, k, q) (q kept alive: ids stay unique)
        self._phost = {}   # S25: layer -> host P_aug
        self._pdev = {}    # S25: per prompt device P_aug
        self._ks = {}      # S25: per prompt block-identity for the combine
        self.routelog = None                                   # list of (layer, ids [n, 8]) when set (EP study)
        g = m.d.dev.compute_with_storage_grid_size()
        self.grid = (g.x, g.y)
        self.sdpa_cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("INK_PF_SDPA_FID", "HiFi4")), fp32_dest_acc_en=True,
            packer_l1_acc=False)
        self.scale = W.RSCALE * (W.GCAP * W.UCAP if ALG else 1.0)

    # ---------------------------------------------------------------- helpers
    def mm(self, a, b, dtype=BF16, cfg=None, transpose_b=False):
        return ttnn.matmul(a, b, compute_kernel_config=cfg or self.hifi, dtype=dtype, transpose_b=transpose_b)

    def mmw(self, a, b, dtype=BF16):
        return self.mm(a, b, dtype, self.hifi2)

    def rms(self, x, w=None):
        return self.d.rms(x, w)

    def _rms_bf(self, x, w=None):
        """bf16(rms(x) [* w]): one RMSK program (bsfp4, INK_PF_RMSK=1) or the Dev.rms op chain."""
        if os.environ.get("INK_PF_RMSK", "1") == "1" and self._mb1():
            if getattr(self, "_rmsk", None) is None:
                from ink_rmsk import RmsK
                self._rmsk = RmsK(self.d.dev, W.EPS)
            return self._rmsk(x, w, self.m.host)
        return self.d.bf(self.d.rms(x, w))

    def unorm(self, x):
        """bf16 rms row of a state (cached per tensor within a chunk)."""
        r = self._rc.get(id(x))
        if r is None:
            r = self._rms_bf(x)
            self._rc[id(x)] = r
            self._keep.append(x)
        return r

    def f32r(self, r):
        f = self._rf.get(id(r))
        if f is None:
            f = self.d.f32(r)
            self._rf[id(r)] = f
        return f

    def wnorm(self, x, w):
        return self._rms_bf(x, w)

    def qmat(self, q):
        """[1,1,H,k] bf16 of q^T / sqrt(H) (host-built once per query tensor)."""
        c = self._qcols.get(id(q))
        if c is None:
            hq = self._qhost.get(id(q)) if QHOST else None
            if hq is None:
                qt = self.m.host(q).float().reshape(-1, W.H)
                hq = ((qt * W.H ** -0.5).t().reshape(1, 1, W.H, -1).contiguous(), qt.shape[0], q)
                if QHOST:
                    self._qhost[id(q)] = hq
            c = (self.d.up(hq[0], BF16), hq[1], q)
            self._qcols[id(q)] = c
        return c[0], c[1]

    def attn_res(self, q, srcs):
        """-> list (one per query row) of [1,1,M,H] fp32: softmax over the sources of rms(src) . q / sqrt(H)."""
        M = self.M
        lean = os.environ.get("INK_PF_LEAN", "1") == "1"   # ink2 S112: the last source (the current state) is used once: no cache
        R = [self.unorm(s) for s in srcs[:-1]] + ([self._rms_bf(srcs[-1])] if lean and id(srcs[-1]) not in self._rc
                                                  else [self.unorm(srcs[-1])])
        tmp_last = lean and id(srcs[-1]) not in self._rc
        qm, nk = self.qmat(q)
        if ARES and self._mb1() and nk <= 4:   # bsfp4: scores + softmax + weighted sum in two programs
            if getattr(self, "_ares", None) is None:
                from ink_arespf import AResPF
                self._ares = AResPF(self.d.dev)
            outs = self._ares(R, qm, nk)
            if tmp_last:
                ttnn.deallocate(R[-1])
            return outs
        key = tuple(id(s) for s in srcs)
        Sb = self._stk.get(key)
        cache_stk = os.environ.get("INK_PF_STKCACHE", "0") == "1"   # ink2 S112: off: a new stack per visit (nsrc x M x H) piled up to ~4 GB at chunk 2048
        if Sb is None:
            Sb = ttnn.concat(R, dim=-2) if len(R) > 1 else R[0]                       # [1,1,nsrc*M,H]
            if cache_stk:
                self._stk[key] = Sb
        scall = self.mm(Sb, qm, F32)                                                    # [1,1,nsrc*M,k]
        if not cache_stk and len(R) > 1 and key not in self._stk:
            ttnn.deallocate(Sb)
        sc = [ttnn.slice(scall, (0, 0, i * M, 0), (1, 1, (i + 1) * M, nk)) for i in range(len(R))]
        mx = sc[0]
        for t in sc[1:]:
            mx = ttnn.maximum(mx, t)
        e = [ttnn.exp(ttnn.subtract(t, mx)) for t in sc]
        z = e[0]
        for t in e[1:]:
            z = ttnn.add(z, t)
        rz = ttnn.reciprocal(z)
        wts = [ttnn.multiply(t, rz) for t in e]                                         # [1,1,M,k] each
        outs = []
        for k in range(nk):
            acc = None
            for j_, (wi, r) in enumerate(zip(wts, R)):
                wk = wi if nk == 1 else ttnn.slice(wi, (0, 0, 0, k), (1, 1, M, k + 1))
                rf = self.d.f32(r) if (tmp_last and j_ == len(R) - 1) else self.f32r(r)
                t = ttnn.multiply(rf, wk)
                acc = t if acc is None else ttnn.add(acc, t)
            outs.append(acc)
        if tmp_last:
            ttnn.deallocate(R[-1])
        return outs

    def controller(self, ctl, x, mm_):
        down, Fw, Gw = ctl[:3]
        x, mm_ = self.d.f32(x), self.d.f32(mm_)
        self._tick("c_f32")
        ux, um = self.unorm(x), self._rms_bf(mm_)   # bsfp4: mm_ (a message row) is read once: no cache entry (each one kept an fp32 [M, H] alive for the chunk: +14 MiB/bank per loop visit at M=2048)
        self._tick("c_unorm")
        hcat = ttnn.concat([ux, um], dim=-1)
        self._tick("c_cat")
        h = self.d.f32(self.mm(hcat, down, BF16))
        self._tick("c_down")
        if CTLT and self._mb1():   # bsfp4: one gate matmul + one tail program
            if not hasattr(self, "_fgw"):
                self._fgw = {}
            fgw = self._fgw.get(id(Fw))
            if fgw is None:   # [Fw | Gw]: constant per layer, made in the eager pre-run (before any capture)
                fgw = (ttnn.concat([Fw, Gw], dim=-1), Fw)
                self._fgw[id(Fw)] = fgw
            FG = self.mm(h, fgw[0], F32)
            self._tick("c_fg")
            if getattr(self, "_ctlt", None) is None:
                from ink_ctltail import CtlTail
                self._ctlt = CtlTail(self.d.dev)
            o = self._ctlt(FG, x, mm_)
            self._tick("c_out")
            return o
        fg = ttnn.tanh(self.mm(h, Fw, F32))
        self._tick("c_fg")
        mg = ttnn.tanh(self.mm(h, Gw, F32))
        self._tick("c_mg")
        o = ttnn.addcmul(ttnn.addcmul(x, fg, x, value=-1.0), mg, mm_)
        self._tick("c_out")
        return o

    def _shifts(self):
        """one-hot matrices for this chunk (M, n): W [1,1,3M,M+32] picks x_{m-lag} (lag 1..3) from X = [x ; h1 h2 h3 pad],
        H_j [1,1,1,M+32] picks the new history x_{n-j}. Exact: one bf16-valued term per output (HiFi4)."""
        if self._shm is None:
            M, n = self.M, self.n
            W_ = torch.zeros(3 * M, M + 32)
            for lag in (1, 2, 3):
                for m in range(M):
                    j = m - lag
                    W_[(lag - 1) * M + m, j if j >= 0 else M + (lag - m) - 1] = 1.0
            hs = []
            for j in (1, 2, 3):
                h = torch.zeros(1, 1, 1, M + 32)
                r = n - j
                h[0, 0, 0, r if r >= 0 else M + (j - n) - 1] = 1.0
                hs.append(self.d.up(h, BF16))
            self._shm = (self.d.up(W_.reshape(1, 1, 3 * M, M + 32), BF16), hs)
        return self._shm

    def conv(self, st, x, taps=None, dyn=None):
        """causal 4-tap conv over the M rows of x with history st.hist; updates the history from the last valid rows."""
        if (CPF and dyn is None and isinstance(taps, list) and len(taps) == 4 and x.dtype == BF16 and self.n >= 3
                and len(getattr(st, "hist", [])) == 3 and (self._nmesh() == 1 or os.environ.get("INK_PF_CPF_MESH", "1") == "1")):   # ink2 S124: ConvPF, one program
            if getattr(self, "_cpf", None) is None:
                from ink_convpf import ConvPF
                self._cpf = ConvPF(self.d.dev)
            # S134: per-card taps (on the mesh a conv's taps can be sharded per card; m.host reads card 0 only)
            dg = self._cpf.diag(id(taps), lambda: [torch.cat([p_[i].float().reshape(1, -1) for p_ in [self.m.host_parts(t) for t in taps]], 0)
                                                   for i in range(len(self.m.host_parts(taps[0])))])
            return self._cpf(x, st.hist, dg, self._cpt())
        if os.environ.get("INK_PF_CONVMM", "1") == "1":
            return self.conv_mm(st, x, taps, dyn)
        return self.conv_rm(st, x, taps, dyn)

    def conv_mm(self, st, x, taps=None, dyn=None):
        C, M = st.C, self.M
        Wsh, Hsel = self._shifts()
        xf = self.d.f32(x)
        h1, h2, h3 = st.hist
        hs = ttnn.pad(ttnn.concat([h1, h2, h3], dim=2), padding=((0, 0), (0, 0), (0, 29), (0, 0)), value=0.0)  # [1,1,32,C]
        X = ttnn.concat([xf, hs], dim=2)                                                # [1,1,M+32,C] fp32 (bf16 values)
        XL = self.mm(Wsh, X, F32)                                                       # [1,1,3M,C]
        lag = lambda k: ttnn.slice(XL, (0, 0, (k - 1) * M, 0), (1, 1, k * M, C))  # noqa: E731
        if dyn is None:
            acc = ttnn.multiply(xf, taps[3])
            for k in (1, 2, 3):
                acc = ttnn.addcmul(acc, lag(k), taps[3 - k])
        else:
            sw, dk = dyn
            acc = None
            for k in range(4):
                wl = ttnn.add(sw[k], ttnn.slice(dk, (0, 0, 0, k * C), (1, 1, M, (k + 1) * C)))
                t = ttnn.multiply(xf if k == 0 else lag(k), wl)
                acc = t if acc is None else ttnn.add(acc, t)
            acc = ttnn.multiply(ttnn.add(acc, xf), 1 / 3.0)
        new = [self.mm(hsel, X, F32) for hsel in Hsel]                                  # x_{n-1}, x_{n-2}, x_{n-3}
        for hh, nv in zip((h1, h2, h3), new):
            ttnn.copy(nv, hh)
        return acc

    def conv_rm(self, st, x, taps=None, dyn=None):
        C, M, n = st.C, self.M, self.n
        xf = self.d.f32(x)
        h1, h2, h3 = st.hist
        ext = ttnn.concat([ttnn.to_layout(t, RM) for t in (h3, h2, h1, xf)], dim=2)      # [1,1,M+3,C] fp32
        lag = lambda k: ttnn.to_layout(ttnn.slice(ext, (0, 0, 3 - k, 0), (1, 1, 3 - k + M, C)), TILE)  # noqa: E731
        if dyn is None:
            acc = ttnn.multiply(xf, taps[3])
            for k in (1, 2, 3):
                acc = ttnn.addcmul(acc, lag(k), taps[3 - k])
        else:
            sw, dk = dyn
            acc = None
            for k in range(4):
                wl = ttnn.add(sw[k], ttnn.slice(dk, (0, 0, 0, k * C), (1, 1, M, (k + 1) * C)))
                t = ttnn.multiply(xf if k == 0 else lag(k), wl)
                acc = t if acc is None else ttnn.add(acc, t)
            acc = ttnn.multiply(ttnn.add(acc, xf), 1 / 3.0)
        for hh, r in ((h1, n + 2), (h2, n + 1), (h3, n)):
            ttnn.copy(ttnn.to_layout(ttnn.slice(ext, (0, 0, r, 0), (1, 1, r + 1, C)), TILE), hh)
        return acc

    def heads(self, x, nh, hd):
        """[1,1,M,nh*hd] -> [1,M,nh,hd]"""
        return ttnn.reshape(x, (1, self.M, nh, hd))

    def kv_write(self, cache, new, loc):
        """write the n valid rows of new [1,NKV,M,128] into the cache at positions p0.. (ring slots for local visits)."""
        if KVW and self.p0 % 32 == 0 and self._mb1() and cache.dtype != ttnn.bfloat8_b:   # (ink2: BF8 K/V cache: KVW steps aside) TR3: same values, no p0 / n in the program (trace-safe)
            self.chunk_params()
            return self._kvw.write(cache, new, loc)
        S, n, p0 = cache.shape[2], self.n, self.p0
        b8 = cache.dtype == ttnn.bfloat8_b   # ink2 S125: BF8 caches round-trip through bf16 (row-major needs it)
        if b8 and KVW8 and p0 % 32 == 0 and self._nmesh() == 1:   # ink2 S126: KVW8, whole BF8 tiles + row merges
            return self._kvw8(cache, new, loc)
        c = ttnn.to_layout(ttnn.typecast(cache, BF16) if b8 else cache, RM)
        nw = ttnn.to_layout(new, RM)
        sl = lambda t, a, b: ttnn.slice(t, (0, 0, a, 0), (1, self.NKV, b, W.HD))  # noqa: E731
        if loc:   # ink2 S112: a chunk longer than the window writes only its last WIN rows (the ring holds WIN slots)
            a0 = max(0, n - W.WIN)
            ln = n - a0
            s0 = (p0 + a0) % W.WIN
            first = min(ln, W.WIN - s0)
            if first == ln:
                parts = [(c, 0, s0), (nw, a0, n), (c, s0 + ln, S)]
            else:
                rest = ln - first
                parts = [(nw, a0 + first, n), (c, rest, s0), (nw, a0, a0 + first), (c, W.WIN, S)]
        else:
            parts = [(c, 0, p0), (nw, 0, n), (c, p0 + n, S)]
        out = ttnn.concat([sl(t, a, b) for t, a, b in parts if b > a], dim=2)
        out = ttnn.to_layout(out, TILE)
        ttnn.copy(ttnn.typecast(out, ttnn.bfloat8_b) if b8 else out, cache)

    def _kvw8(self, cache, new, loc):
        """ink2 S126: the chunk's rows into a BF8 cache (kernels/kvw8_dm.cpp): typecast once, whole tiles to their slots."""
        from ink_crs import rect_crs
        new8 = ttnn.typecast(new, ttnn.bfloat8_b)
        NKV, MT = int(new.padded_shape[1]), int(new.padded_shape[2]) // 32
        LT = int(cache.padded_shape[2]) // 32
        g = self.d.dev.compute_with_storage_grid_size()
        pool = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        jobs = [(h << 8) | t for t in range(MT) for h in range(NKV)]
        per = -(-len(jobs) // len(pool))
        assert per <= 16
        nc = -(-len(jobs) // per)
        cores = pool[:nc]
        cp = self._cpt()
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            mine = jobs[i * per:(i + 1) * per]
            rt[c.x][c.y] = [new8.buffer_address(), cache.buffer_address(), cp.buffer_address(), len(mine)] + mine + [0] * (16 - len(mine))
        acc = [a for t in (new8, cache, cp) for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        crs = rect_crs(cores)
        kd = ttnn.KernelDescriptor(kernel_source=os.path.join(os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")), "kvw8_dm.cpp"),
                                   source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                   compile_time_args=[MT, LT, W.WIN // 32, 1 if loc else 0] + acc, runtime_args=rt,
                                   config=ttnn.ReaderConfigDescriptor())
        cb = lambda i, size: ttnn.CBDescriptor(total_size=size, core_ranges=crs, format_descriptors=[  # noqa: E731
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=size)])
        ttnn.generic_op([new8, cache, cp], ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=[cb(0, 2 * 1088), cb(1, 64)]))
        ttnn.deallocate(new8)

    # ---------------------------------------------------------------- index tables
    def _span(self, loc):
        """cache slots that can hold a key before this chunk: local = min(p0, 1024) ring slots, global = slots < p0;
        rounded up to 32 (the extra slots are masked)."""
        A = min(self.p0, W.WIN) if loc else self.p0
        q = int(os.environ.get("INK_PF_SPAN_Q", "128"))                                 # shape buckets (fewer compiles)
        A = min(-(-A // q) * q, W.WIN) if loc else -(-A // q) * q
        gb = self._gbucket()
        if not loc and gb is not None:   # bsfp4 TR3: one global geometry per bucket (the span of the bucket's last chunk;
            # the slots past p0 are masked by the index table), so a bucket's chunks share their shapes (one capture)
            A = max(A, min(-(-gb[1] // q) * q, (L - 32) // q * q))
        assert loc or A <= L - 32, f"global cache too small: pos {self.p0 + self.M} > {L - 32} (set INK_L)"
        return A

    def _geom(self, loc):
        """(A, St, Bs): cache span, padded key length, band start. Keys before Bs are >= REXT tokens back for every
        query of the chunk; in a global visit their bias is exactly 0 (table row 1024), so only [Bs, St) is gathered."""
        A = self._span(loc)
        kp = int(os.environ.get("INK_PF_KPAD", "128")) if SDPA_PF else 32
        St = -(-(A + 32 + self.M) // kp) * kp
        gb = None if loc else self._gbucket()
        p0b = self.p0 if gb is None else gb[0]   # TR3: the band start of the bucket's first chunk (an earlier start only
        # gathers more far keys, whose bias row is exactly 0)
        Bs = 0 if (loc or not SDPA_PF) else max(0, (p0b - W.REXT + 1) // 32 * 32)
        return A, St, min(Bs, A)

    def _gbucket(self):
        """TR3 (INK_PF_GBUCKET = G tokens, 0 = off): for p0 >= WIN the global geometry of bucket b = (p0 - WIN) // G:
        (first p0, last p0) of the bucket, else None."""
        G = int(os.environ.get("INK_PF_GBUCKET", "1024"))
        if G <= 0 or self.p0 < W.WIN:
            return None
        b = (self.p0 - W.WIN) // G
        # bsfp4: the last chunk start inside the bucket on this chunk's grid (p0 + j M < WIN + (b + 1) G). The old
        # WIN + (b + 1) G - M assumed chunks aligned to the bucket start; with G > M at chunk 2048 (chunks at 2048 k,
        # buckets at 1024 + 4096 b) a bucket's later chunk got a larger span / other shapes. Same values for G <= M and for
        # chunk 512 with G 1024 (the counted paths).
        end = W.WIN + (b + 1) * G
        return W.WIN + b * G, self.p0 + (end - 1 - self.p0) // self.M * self.M

    def _tau32(self, M):
        """K1a's tau rows [1, 1, M, 32] fp32 (tau of row m in every column); PrefillT gives a pinned copy."""
        pos = torch.arange(self.p0, self.p0 + M).float()
        tau = 1.0 + W.LS_ALPHA * torch.log(torch.clamp((pos + 1) / W.LS_FLOOR, min=1.0))
        return self.d.up(tau.reshape(1, 1, M, 1).repeat(1, 1, 1, 32), F32)

    def _tau(self, M):
        """the log-scaling rows of the chunk [1, M, 1, 1] fp32 (exactly 1 below LS_FLOOR); PrefillT gives a pinned copy."""
        pos = torch.arange(self.p0, self.p0 + M).float()
        tau = 1.0 + W.LS_ALPHA * torch.log(torch.clamp((pos + 1) / W.LS_FLOOR, min=1.0))
        return self.d.up(tau.reshape(1, M, 1, 1), F32)

    def _idx(self, loc, host=False):
        M, n, p0 = self.M, self.n, self.p0
        A, St, Bs = self._geom(loc)
        mq = torch.arange(M).reshape(M, 1)
        pq = p0 + mq                                                                    # query positions
        idx = torch.full((M, A + 32 + M), 1025, dtype=torch.int64)
        if A:
            r = torch.arange(A).reshape(1, -1)
            if loc:
                kp = p0 - 1 - ((p0 - 1 - r) % W.WIN)                                    # position held by ring slot r
                dist = pq - kp
                v = torch.where((kp >= 0) & (dist < W.WIN), dist, torch.full_like(dist, 1025))
            else:
                dist = pq - r
                v = torch.where(dist < W.REXT, dist, torch.full_like(dist, 1024))
                v = torch.where(r < p0, v, torch.full_like(v, 1025))
            idx[:, :A] = v
        idx[:, A] = 1026                                                                # sink (zero key, zero value)
        i = torch.arange(M).reshape(1, -1)
        dist = mq - i
        v = dist if loc else torch.where(dist < W.REXT, dist, torch.full_like(dist, 1024))
        ok = (dist >= 0) & (i < n)
        if loc:   # ink2 S112: chunks longer than the window: in-chunk keys WIN or more back are outside the local window
            ok = ok & (dist < W.WIN)
        idx[:, A + 32:] = torch.where(ok, v, torch.full_like(v, 1025))
        if St > A + 32 + M:                                                             # padding keys (zero, masked)
            idx = torch.cat([idx, torch.full((M, St - A - 32 - M), 1025, dtype=torch.int64)], 1)
        idx = idx[:, Bs:]                                                               # band only
        idx = idx + mq * TBL                                                            # row m reads its own table
        if host:   # bsfp4: the host values (PrefillT writes them into a captured table)
            return ttnn.from_torch(idx.to(torch.int32), dtype=ttnn.uint32, layout=RM)
        return ttnn.from_torch(idx.to(torch.int32), dtype=ttnn.uint32, layout=RM, device=self.d.dev)

    # ---------------------------------------------------------------- attention
    def _paug(self, Ld):
        """S25: [1,1,32,TBL] bf16 = rows P (16), sink one-hot (1026), mask (-1e30 at 1025 and 1027..), zeros."""
        l = id(Ld)
        t = self._pdev.get(l)
        if t is None:
            h = self._phost.get(l)
            if h is None:
                h = torch.zeros(32, TBL)
                h[:W.DREL] = self.m.host(Ld["P"]).float().reshape(-1, TBL)[:W.DREL]
                h[W.DREL, 1026] = 1.0
                h[W.DREL + 1, 1025] = -1.0e30
                h[W.DREL + 1, 1027:] = -1.0e30
                h = h.reshape(1, 1, 32, TBL)
                self._phost[l] = h
            t = self.d.up(h, BF16)
            self._pdev[l] = t
        return t

    def _raug(self, r, sink, M, NH):
        """S25: [1,M,NH,32] bf16 = [r (16) | sink | 1 | 0...]."""
        if getattr(self, "_e16", None) is None:
            e = torch.zeros(1, 1, 1, 32); e[..., W.DREL] = 1.0
            o = torch.zeros(1, 1, 1, 32); o[..., W.DREL + 1] = 1.0
            self._e16, self._e17 = self.d.up(e, BF16), self.d.up(o, BF16)
        rp = ttnn.pad(r, padding=((0, 0), (0, 0), (0, 0), (0, 32 - W.DREL)), value=0.0)
        sk = ttnn.reshape(sink, (1, M, NH, 1))
        return ttnn.add(ttnn.add(rp, ttnn.multiply(sk, self._e16)), self._e17)

    def _ksum(self, M, K):
        """S25: [1,1,M,K*M] bf16 block identity [I I ... I] (sums the K weighted rows of each token)."""
        t = self._ks.get((M, K))
        if t is None:
            t = self.d.up(torch.eye(M).repeat(1, K).reshape(1, 1, M, K * M), BF16)
            self._ks[(M, K)] = t
        return t

    def attention(self, v, Ld, xq, xk, xv, cv):
        d, M = self.d, self.M
        NH, NKV, NG, HD, DR = self.NH, self.NKV, self.NG, W.HD, W.DREL
        loc = Ld["local"]
        self._tick(None)
        y = self.mmw(xq, Ld["wqm"])                                                     # [1,1,M,6560] q | r | gate | sink
        k1 = (loc or os.environ.get("INK_PF_K1G", "1") == "1") and os.environ.get("INK_PF_K1", "1") == "1" and self._mb1()   # bsfp4 K1a: q straight into the SDPA layout
        taug = (not loc) and (self.p0 + M >= W.LS_FLOOR or self._gbucket() is not None)   # global visits with tau rows
        q = None if k1 else ttnn.slice(y, (0, 0, 0, 0), (1, 1, M, NH * HD))
        bpf_ = (BPF and loc and SDPA_PF and self.p0 % 32 == 0 and (self._nmesh() == 1 or os.environ.get("INK_PF_MESHK", "1") == "1"))
        k1r = bpf_ and os.environ.get("INK_PF_K1R", "1") == "1" and self._mb1()   # bsfp4 K1r: BiasT rows straight from y
        k1rg = (not loc and BPF and BT and BTG and SDPA_PF and self.p0 % 32 == 0 and os.environ.get("INK_PF_K1RG", "0") == "1"
                and (self._nmesh() == 1 or os.environ.get("INK_PF_MESHK", "1") == "1") and self._mb1())   # ink2 S147: K1R + tau. ink2 25 Nov: NOT gated (a numerics change; EP=4 sky 15/16 fails the margin rule, port plan 17.0q): keep off
        k1r = k1r or k1rg
        r = None if k1r else ttnn.slice(y, (0, 0, 0, NH * HD), (1, 1, M, NH * HD + NH * DR))
        g0 = NH * HD + NH * DR
        if OGATE and y.dtype == BF16 and g0 % 32 == 0:   # ink2 S146: OGate reads the gate columns of y in place (no slice)
            g = ("og", y, g0)
        else:
            g = ttnn.slice(y, (0, 0, 0, g0), (1, 1, M, g0 + NH * HD))
        s0 = 2 * NH * HD + NH * DR
        sink = None if k1r else ttnn.slice(y, (0, 0, 0, s0), (1, 1, M, s0 + NH))
        self._tick("q_slice")
        if k1:
            if getattr(self, "_k1q", None) is None:
                from ink_k1q import K1Q
                self._k1q = K1Q(d.dev)
            self._qh = self._k1q(y, Ld["qscale"], W.QK_CLIP, NH, HD, self.m.host,
                                 self._tau32(M) if taug else None)   # [1,NH,M,HD] bf16 (global: * tau, rounded like eager)
        else:
            q = d.bf(d.l2clip(self.heads(q, NH, HD), W.QK_CLIP, Ld["qscale"]))             # [1,M,NH,HD]
        self._tick("q_l2")
        if k1r:
            if getattr(self, "_k1rk", None) is None:
                from ink_k1r import K1R
                self._k1rk = K1R(d.dev)
            raug = self._k1rk(y, Ld["rscale"], W.REL_CLIP, NH, HD, DR, self.m.host,
                              self._tau32(M) if (k1rg and taug) else None)   # [1,M,NH,32] = _raug(clipped r) (global: * tau)
        else:
            r = d.bf(d.l2clip(self.heads(r, NH, DR), W.REL_CLIP, Ld["rscale"]))            # [1,M,NH,16]
        self._tick("r_l2")
        if not loc and (self.p0 + M >= W.LS_FLOOR or self._gbucket() is not None):   # TR3: always in a bucket (tau = 1 is exact)
            tt = self._tau(M)
            if q is not None:   # K1a applied tau already
                q = d.bf(ttnn.multiply(d.f32(q), tt))
            if r is not None:   # S147: K1RG applied tau already
                r = d.bf(ttnn.multiply(d.f32(r), tt))
        self._tick('att_q')
        # per-token bias table [1, M, NH, TBL] -> rows (m, t) for the gather
        bpf = (BPF and SDPA_PF and self.p0 % 32 == 0
               and (self._nmesh() == 1 or os.environ.get("INK_PF_MESHK", "1") == "1")
               and (loc or (BT and BTG)))   # ink2 S114: BiasPF / BiasT; S130: global visits by BiasT; S131: on the mesh (MESHK)
        if bpf:
            if getattr(self, "_bpfk", None) is None:
                from ink_biaspf import BiasPF
                self._bpfk = BiasPF(d.dev, W.WIN, W.DREL)
            A_, St_, _ = self._geom(loc)
            Pf = lambda: self.m.host(Ld["P"]).float().reshape(-1, TBL)  # noqa: E731
            if BT:   # ink2 S120: BiasT (the bias as diag(r) @ Toeplitz-table matmuls)
                if getattr(self, "_btk", None) is None:
                    from ink_biast import BiasT
                    self._btk = BiasT(d.dev, W.WIN, W.DREL)
                if FPA or FPAG:   # ink2 S142: FPA (ones / E) and its tables made with BiasT's, in the first (eager) chunk,
                    if getattr(self, "_fpa", None) is None:   # never lazily after a trace capture (trace scratch)
                        from ink_fpa import FPA as _FPA
                        self._fpa = _FPA(d.dev, W.WIN, W.DREL)
                    if loc and FPA:
                        self._fpa.table(id(Ld), Pf)
                    elif not loc and FPAG:
                        self._fpa.table(id(Ld), Pf, glob=True)
                if loc and FPA and M >= FPA_MIN:   # ink2 S137: flash prefill attention, the bias inside the kernel (local visits)
                    if getattr(self, "_fpa", None) is None:
                        from ink_fpa import FPA as _FPA
                        self._fpa = _FPA(d.dev, W.WIN, W.DREL)
                    bpfa = (raug if k1r else self._raug(r, sink, M, NH), None, A_, St_ // 32, "fpa", 0, self._fpa.table(id(Ld), Pf))
                elif loc:
                    bpfa = (raug if k1r else self._raug(r, sink, M, NH), self._btk.table(id(Ld), Pf), A_, St_ // 32, "bt")
                else:   # S130: the global band [Bs, St) (the far keys [0, Bs) stay the zero pad)
                    _, _, Bs_ = self._geom(loc)
                    if FPAG and M >= FPA_MIN and ("FPA_EXA" in os.environ.get("INK_FPA_DEFS", "")   # S143: with the approximate exp
                                                  or (M // 32) * self.NKV >= 2 * self.grid[0] * self.grid[1]):   # FPA wins at EP=4 too   # ink2 S137d (S139: >= 2 jobs per core, else BiasT + SDPA is faster: EP=4): flash prefill attention for the global visits too (band + far keys)
                        if getattr(self, "_fpa", None) is None:
                            from ink_fpa import FPA as _FPA
                            self._fpa = _FPA(d.dev, W.WIN, W.DREL)
                        bpfa = (raug if k1rg else self._raug(r, sink, M, NH), None, A_, (St_ - Bs_) // 32, "fpa", Bs_,
                                self._fpa.table(id(Ld), Pf, glob=True))
                    else:
                        bpfa = (raug if k1rg else self._raug(r, sink, M, NH), self._btk.table(id(Ld), Pf, glob=True), A_, (St_ - Bs_) // 32,
                                "btg", Bs_)
            else:
                bpfa = (raug if k1r else self._raug(r, sink, M, NH), self._bpfk.prev(id(Ld), Pf), A_, St_ // 32, "bpf")
            tbl = tblT = None
            bgk_dram = False
        elif TBL1:
            tbl = self.mm(self._raug(r, sink, M, NH), self._paug(Ld), BF16)         # r.P + sink * e_1026 + mask row
        else:
            b = self.mm(r, Ld["P"], BF16)
            sinkc = ttnn.reshape(d.f32(sink), (1, M, NH, 1))
            tbl = d.bf(ttnn.add(ttnn.add(d.f32(b), ttnn.multiply(sinkc, self.m.SINKROW)), self.m.TBLC))
        if not bpf:
            bgk_dram = (BGK and TBL_L1 and os.environ.get("INK_PF_BGK_L1", "0") != "1"
                        and (self._nmesh() == 1 or os.environ.get("INK_PF_BGK_MESH", "1") == "1"))   # S41: tblT in DRAM, only tblP in L1
            tbig = M * TBL * NH * 2 > float(os.environ.get("INK_PF_BGK_L1MB", "48")) * 1e6   # ink2 S116: chunk 2048 (104 MB) clashes with the SDPA CBs (EP=2)
            if TBL_L1 and not bgk_dram and not tbig:   # S26: the gather table straight into L1 (the band gather reads 48-byte rows: L1 latency, not DRAM)
                tblT = ttnn.to_layout(ttnn.permute(tbl, (0, 1, 3, 2)), RM, memory_config=ttnn.L1_MEMORY_CONFIG)
            else:
                tblT = ttnn.to_layout(ttnn.permute(tbl, (0, 1, 3, 2)), RM)                  # [1, M, TBL, NH]
            tblT = ttnn.reshape(tblT, (M * TBL, NH))
            bpfa = None
        self._tick('att_tbl_l' if loc else 'att_tbl_g')
        # k, v
        kvpf = (KVPF and loc and self.p0 % 32 == 0 and self.n >= 3 and (self._nmesh() == 1 or os.environ.get("INK_PF_MESHK", "1") == "1")
                and (self.m.K[v].dtype != ttnn.bfloat8_b or KVPF8))   # ink2 S113; S127: BF8 caches with BF8 kb
        if loc and "wkv" in Ld and xk is xq and xv is xq:
            kv = self.mm(xq, Ld["wkv"])
            if kvpf:
                kx_, kp_, vx_, vp_ = kv, 0, kv, (NKV * HD) // 32
            else:
                kc = ttnn.slice(kv, (0, 0, 0, 0), (1, 1, M, NKV * HD))
                vc = ttnn.slice(kv, (0, 0, 0, NKV * HD), (1, 1, M, 2 * NKV * HD))
        else:
            kc = self.mm(xk, Ld["wk"])
            vc = self.mm(xv, Ld["wv"])
            kx_, kp_, vx_, vp_ = kc, 0, vc, 0
        if kvpf:   # ink2 S113: conv + norm straight into the SDPA key / value buffers (ring | sink | chunk | pad)
            from ink_hnorm import launch
            if getattr(self, "_kvpf", None) is None:
                from ink_kvpf import KVPF as _KVPF
                self._kvpf = _KVPF(d.dev)
            A, St, Bs = self._geom(loc)
            # ink2 S116: keyed by A too: the sink rows (A .. A+32) must be zero, and the writer never writes them. With
            # (k, NKV, St) alone two layouts of equal St (chunk 512 at p0 512 / one 1024 chunk at p0 0) shared a buffer:
            # stale ring rows in the sink block (logits PCC 0.89-0.92 when the chunk size changed in one process).
            kdt = self.m.K[v].dtype   # S127: the kb buffers in the cache's dtype
            kbK, kbV = self._kvpf.kb(("k", A), NKV, St // 32, kdt), self._kvpf.kb(("v", A), NKV, St // 32, kdt)
            kvjobs = [dict(x=kx_, xp0=kp_, hist=cv["k"].hist, taps=Ld["kconv"], mode="l2", p=W.QK_CLIP, nkv=NKV, kb=kbK,
                           cache=self.m.K[v]),
                      dict(x=vx_, xp0=vp_, hist=cv["v"].hist, taps=Ld["vconv"], mode="rms", p=W.EPS, nkv=NKV, kb=kbV,
                           cache=self.m.V[v])]
            fnc = FPA_CSRC and bpfa is not None and bpfa[4] == "fpa"   # ink2 S141: FPA reads the ring from the cache
            self._fpa_kc = (self.m.K[v], self.m.V[v]) if fnc else None
            launch(self._kvpf.build(kvjobs, M, A, St // 32, nocache=fnc))
            self._tick('att_kvconv')
            self._tick('att_kvnorm')
            Kall, Vall = kbK, kbV
        elif loc:
            k = self.conv(cv["k"], kc, Ld["kconv"])
            vv = self.conv(cv["v"], vc, Ld["vconv"])
        elif (CPFG and CPF and kc.dtype == BF16 and vc.dtype == BF16 and self.n >= 3 and isinstance(Ld.get("kstatic"), list)
              and (self._nmesh() == 1 or os.environ.get("INK_PF_MESHK", "1") == "1")):   # ink2 S132: ConvPF DYN
            if getattr(self, "_cpf", None) is None:
                from ink_convpf import ConvPF
                self._cpf = ConvPF(self.d.dev)
            outs = []
            for c_, x_, wp in (("k", kc, "kwproj"), ("v", vc, "vwproj")):
                sw = Ld[f"{c_}static"]   # lag 0..3 (lag 0 = current); ConvPF wants taps[3 - k] = lag k
                dg = self._cpf.diag(("g", id(sw)), lambda sw=sw: [torch.cat([self.m.host_parts(sw[3 - j])[i].float().reshape(1, -1)
                                                                               for j in range(4)], 0)
                                                                    for i in range(len(self.m.host_parts(sw[0])))], ident=True)
                outs.append(self._cpf(x_, cv[c_].hist, dg, self._cpt(), dyn=self.mm(xk if c_ == "k" else xv, Ld[wp])))
            k, vv = outs
            if KVPFG and self.p0 % 32 == 0:   # ink2 S133: norm + the SDPA buffers in the global layout by KVPF (identity taps)
                from ink_hnorm import launch
                if getattr(self, "_kvpf", None) is None:
                    from ink_kvpf import KVPF as _KVPF
                    self._kvpf = _KVPF(d.dev)
                A, St, Bs = self._geom(loc)
                kdt = self.m.K[v].dtype
                if getattr(self, "_idtaps", None) is None:   # conv = x: T3 (current) = 1, the others 0
                    C_ = NKV * W.HD
                    self._idtaps = [d.up(torch.zeros(1, 1, 1, C_), F32) for _ in range(3)] + [d.up(torch.ones(1, 1, 1, C_), F32)]
                _fr = getattr(self, "_kb_fresh", None)   # bsfp4: a dict while PrefillT runs global visits eagerly: buffers made
                # fresh once per scope (an eager chunk, or one eager global visit between replays), shared by its visits
                if _fr is not None:
                    _kk = (A, Bs, NKV, St, kdt)
                    if _kk not in _fr:
                        for t_ in [t for k_, ts_ in _fr.items() for t in ts_]:   # another geometry: the old pair is done with
                            ttnn.deallocate(t_)
                        _fr.clear()
                        _fr[_kk] = (self._kvpf.kb(("gk", A, Bs), NKV, St // 32, kdt, fresh=True),
                                    self._kvpf.kb(("gv", A, Bs), NKV, St // 32, kdt, fresh=True))
                    kbK, kbV = _fr[_kk]
                else:   # ink2: kmax 0 = keep all (traced global buckets pin theirs), 2 = eager (bounded); PrefillT eager chunks: 2
                    _km = 2 if (not hasattr(self, "tstats") or getattr(self, "_kb_eager", False)) else 0
                    kbK = self._kvpf.kb(("gk", A, Bs), NKV, St // 32, kdt, kmax=_km)
                    kbV = self._kvpf.kb(("gv", A, Bs), NKV, St // 32, kdt, kmax=_km)
                kvjobs = [dict(x=k, xp0=0, hist=cv["k"].hist, taps=self._idtaps, mode="l2", p=W.QK_CLIP, nkv=NKV, kb=kbK,
                               cache=self.m.K[v]),
                          dict(x=vv, xp0=0, hist=cv["v"].hist, taps=self._idtaps, mode="rms", p=W.EPS, nkv=NKV, kb=kbV,
                               cache=self.m.V[v])]
                fnc = FPA_CSRC and bpfa is not None and bpfa[4] == "fpa"   # ink2 S141: FPA reads band / far keys from the cache
                self._fpa_kc = (self.m.K[v], self.m.V[v]) if fnc else None
                launch(self._kvpf.build(kvjobs, M, A, St // 32, bs=Bs, nocache=fnc))
                kvpf = True
                Kall, Vall = kbK, kbV
                self._tick('att_kvconv')
                self._tick('att_kvnorm')
        else:
            dk = self.mm(self.mm(xk, Ld["kwproj"]), self.m.EX, F32)
            dv = self.mm(self.mm(xv, Ld["vwproj"]), self.m.EX, F32)
            k = self.conv(cv["k"], kc, None, (Ld["kstatic"], dk))
            vv = self.conv(cv["v"], vc, None, (Ld["vstatic"], dv))
        if not kvpf:
            self._tick('att_kvconv')
            k, vv, Kall, Vall, A, St, Bs = self._kv_eager(v, k, vv, loc)
        Wb = St - Bs
        self._tick('att_cat')
        return self._attn_core(v, Ld, loc, q, g, tblT, bgk_dram, Kall, Vall, A, St, Bs, Wb,
                               (kvpf, kvjobs if kvpf else None, k if not kvpf else None, vv if not kvpf else None), bpfa)

    def _kv_eager(self, v, k, vv, loc):
        d, M = self.d, self.M
        NKV, HD = self.NKV, W.HD
        k = d.bf(d.l2clip(self.heads(d.bf(k), NKV, HD), W.QK_CLIP))                    # [1,M,NKV,HD]
        vv = d.bf(d.rms(self.heads(d.bf(vv), NKV, HD)))
        k = ttnn.permute(k, (0, 2, 1, 3))                                               # [1,NKV,M,HD]
        vv = ttnn.permute(vv, (0, 2, 1, 3))
        self._tick('att_kvnorm')
        A, St, Bs = self._geom(loc)
        if self._zblk is None:
            self._zblk = d.up(torch.zeros(1, NKV, 32, HD), BF16)
        # key order: [cache Bs..A | sink block | chunk | pad] = the band (gathered bias), then [cache 0..Bs] (bias 0)
        sl = lambda t, a, b: [ttnn.slice(t, (0, 0, a, 0), (1, NKV, b, HD))] if b > a else []  # noqa: E731
        padk = St - (A + 32 + M)
        if self.m.K[v].dtype == ttnn.bfloat8_b:   # ink2 S125: BF8 caches -> BF8 K / V for the SDPA (the chunk's rows cast)
            z8 = lambda r: ttnn.typecast(d.up(torch.zeros(1, NKV, r, HD), BF16), ttnn.bfloat8_b)  # noqa: E731
            if getattr(self, "_zblk8", None) is None:
                self._zblk8 = z8(32)
            k8, v8 = ttnn.typecast(k, ttnn.bfloat8_b), ttnn.typecast(vv, ttnn.bfloat8_b)
            Kall = ttnn.concat(sl(self.m.K[v], Bs, A) + [self._zblk8, k8] + ([z8(padk)] if padk else []), dim=2)
            Vall = ttnn.concat(sl(self.m.V[v], Bs, A) + [self._zblk8, v8] + ([z8(padk)] if padk else []), dim=2)
            if Bs:
                Kall = ttnn.concat([Kall] + sl(self.m.K[v], 0, Bs), dim=2)
                Vall = ttnn.concat([Vall] + sl(self.m.V[v], 0, Bs), dim=2)
            return k, vv, Kall, Vall, A, St, Bs
        Kall = ttnn.concat(sl(self.m.K[v], Bs, A) + [self._zblk, k], dim=2)
        Vall = ttnn.concat(sl(self.m.V[v], Bs, A) + [self._zblk, vv], dim=2)
        if padk:                                                                        # zero keys, masked (device-side pad)
            Kall = ttnn.pad(Kall, padding=((0, 0), (0, 0), (0, padk), (0, 0)), value=0.0)
            Vall = ttnn.pad(Vall, padding=((0, 0), (0, 0), (0, padk), (0, 0)), value=0.0)
        if Bs:
            Kall = ttnn.concat([Kall] + sl(self.m.K[v], 0, Bs), dim=2)
            Vall = ttnn.concat([Vall] + sl(self.m.V[v], 0, Bs), dim=2)
        return k, vv, Kall, Vall, A, St, Bs

    def _attn_core(self, v, Ld, loc, q, g, tblT, bgk_dram, Kall, Vall, A, St, Bs, Wb, kvw, bpfa=None):
        d, M = self.d, self.M
        NH, NKV, NG, HD = self.NH, self.NKV, self.NG, W.HD
        budget = float(os.environ.get("INK_PF_ATT_MB", "128")) * 1e6   # S123: 64 -> 128 MB (chunk 2048: fewer, larger row blocks)
        per_row = NH * St * (2 if SDPA_PF else 4)                                       # bf16 mask / fp32 scores
        mbt = M // 32   # ink2 S117: halve in tiles (M = 1632 halved to 816 rows: no SDPA q chunk fits); the last block may be shorter
        while mbt > 1 and mbt * 32 * per_row > budget:
            mbt = -(-mbt // 2)
        mbf = mbt * 32
        qh = self._qh if q is None else ttnn.permute(q, (0, 2, 1, 3))                   # [1,NH,M,HD] (K1a: already)
        ob = []
        bgk = bpfa is None and BGK and TBL_L1 and (self._nmesh() == 1 or os.environ.get("INK_PF_BGK_MESH", "1") == "1")   # S41: wrong on the mesh (per-visit 0.57 at EP=2): off there until fixed
        if bgk:   # bsfp4 S34: the table with one page per token (the band's 32 rows = one contiguous read)
            if not hasattr(self, "_bgk"):
                from ink_bgk import BandGather
                self._bgk = BandGather(d.dev)
            tblP = ttnn.reshape(tblT, (1, 1, M, TBL * NH))
            big = M * TBL * NH * 2 > float(os.environ.get("INK_PF_BGK_L1MB", "48")) * 1e6   # ink2 S112: chunk 2048: 104 MB, more than L1
            if bgk_dram and not big:   # S41: tblT was built in DRAM; only the token-page copy goes to L1 (the kernel needs L1): one L1 copy
                tp_ = tblP
                tblP = ttnn.to_memory_config(tp_, ttnn.L1_MEMORY_CONFIG)
                del tp_   # (may be a view of tblT: no explicit deallocate)
                ttnn.deallocate(tblT)
                tblT = None
        fpa_o = None
        if bpfa is not None and bpfa[4] == "fpa":   # ink2 S137: one program for all rows (bias + flash attention)
            kc_ = getattr(self, "_fpa_kc", None) if kvw[0] else None   # S141: only when KVPF built this visit's kb (nocache)
            fpa_o = self._fpa(qh, Kall, Vall, bpfa[0], bpfa[6], self._cpt(), bpfa[2], HD ** -0.5, glob=int(not loc),
                              bs=bpfa[5], nkb=bpfa[3], kc=kc_[0] if kc_ else None, vc=kc_[1] if kc_ else None)
            self._fpa_kc = None
            self._tick("att_sdpa")
        for r0 in (range(0, M, mbf) if fpa_o is None else ()):
            mb = min(mbf, M - r0)
            idxf = lambda r0=r0, mb=mb: self.idx[loc] if mb == M else ttnn.slice(self.idx[loc], (r0, 0), (r0 + mb, Wb))  # noqa: E731
            if os.environ.get("INK_PF_LAZYIDX", "1") == "0":
                _idx_old = idxf()
            Kb, Vb = Kall, Vall
            if bpfa is not None:   # ink2 S114
                if bpfa[4] == "btg":   # S130: the global band
                    bias = self._btk(bpfa[0], bpfa[1], self._cpt(), self.p0, bpfa[2], M, bpfa[3], NH, r0 // 32, mb // 32,
                                     glob=1, bs=bpfa[5])
                elif bpfa[4] == "bt":
                    kt0, nks = 0, bpfa[3]
                    if KWIN and SDPA_PF:   # ink2 S122: only the keys this row block can see (ring only for rows < WIN)
                        kch = int(os.environ.get("INK_PF_KCH", "128")) // 32
                        kend = min(bpfa[3], -(-(A + 32 + r0 + mb) // (32 * kch)) * kch)
                        kt0 = A // 32 if r0 >= W.WIN else 0
                        nks = kend - kt0
                        if (kt0, nks) != (0, bpfa[3]):
                            Kb = ttnn.slice(Kall, (0, 0, kt0 * 32, 0), (1, NKV, kend * 32, HD))
                            Vb = ttnn.slice(Vall, (0, 0, kt0 * 32, 0), (1, NKV, kend * 32, HD))
                    bias = self._btk(bpfa[0], bpfa[1], self._cpt(), self.p0, bpfa[2], M, nks, NH, r0 // 32, mb // 32, kt0=kt0)
                else:
                    bias = self._bpfk(bpfa[0], bpfa[1], self._cpt(), bpfa[2], M, bpfa[3], NH, r0 // 32, mb // 32)
                self._tick("att_bemb_l" if loc else "att_bemb_g")
            elif bgk:
                bias = self._bgk(idxf(), tblP, NH, TBL, mb, Wb)                            # [1, NH, mb, Wb]
                self._tick("att_bemb_l" if loc else "att_bemb_g")
            else:
                bias = ttnn.embedding(idxf(), tblT, layout=TILE)                           # [mb, Wb, NH]
                self._tick("att_bemb")
                bias = ttnn.permute(ttnn.reshape(bias, (1, mb, Wb, NH)), (0, 3, 1, 2))   # [1, NH, mb, Wb]
            self._tick("att_bperm")
            qb = qh if mb == M else ttnn.slice(qh, (0, 0, r0, 0), (1, NH, r0 + mb, HD))
            if SDPA_PF:
                if Bs:
                    bias = ttnn.pad(bias, padding=((0, 0), (0, 0), (0, 0), (0, Bs)), value=0.0)   # far keys (last): bias 0
                self._tick("att_bias")
                qc = next(c for c in (128, 64, 32) if mb % c == 0)
                pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=self.grid, q_chunk_size=qc,
                                            k_chunk_size=int(os.environ.get("INK_PF_KCH", "128")), exp_approx_mode=False)
                if os.environ.get("INK_PF_SDPALOG") == "1":   # ink2 S150 probe: which visits still use ttnn SDPA
                    print(f"SDPALOG visit {v} loc {int(loc)} M {M} p0 {self.p0} r0 {r0} mb {mb} bpfa {bpfa[4] if bpfa is not None else None}", flush=True)
                ob.append(ttnn.transformer.scaled_dot_product_attention(qb, Kb, Vb, is_causal=False, attn_mask=bias,
                                                                        scale=HD ** -0.5, program_config=pc,
                                                                        compute_kernel_config=self.sdpa_cfg))
                ttnn.deallocate(bias)
                if Kb is not Kall:
                    ttnn.deallocate(Kb)
                    ttnn.deallocate(Vb)
                self._tick("att_sdpa")
                continue
            bias = ttnn.reshape(bias, (1, NKV, NG * mb, St))
            qg = ttnn.reshape(qb, (1, NKV, NG * mb, HD))
            sc = ttnn.multiply(self.mm(qg, Kall, F32, transpose_b=True), HD ** -0.5)
            sc = ttnn.add(sc, d.f32(bias))
            ttnn.deallocate(bias)
            pr = d.bf(ttnn.softmax(sc, dim=-1, numeric_stable=True, compute_kernel_config=self.hifi))
            ttnn.deallocate(sc)
            ob.append(ttnn.reshape(self.mm(pr, Vall, BF16), (1, NH, mb, HD)))
            ttnn.deallocate(pr)
        if TBL_L1:
            if tblT is not None:
                ttnn.deallocate(tblT)   # S29: free the L1 band table before the MoE (its CBs need that L1)
        o = fpa_o if fpa_o is not None else (ob[0] if len(ob) == 1 else ttnn.concat(ob, dim=2))   # [1,NH,M,HD]
        self._tick('att_core')
        og_ = isinstance(g, tuple) and g[0] == "og" and o.dtype == BF16   # ink2 S146: OGate takes o head-major (TPerm folded in)
        if og_:
            pass
        elif os.environ.get("INK_PF_K1O", "1") == "1" and self._mb1():   # bsfp4 K1b: one tile-move program (bitwise)
            if getattr(self, "_tperm", None) is None:
                from ink_tperm import TPerm
                self._tperm = TPerm(d.dev)
            o = self._tperm(o)
        else:
            o = ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), (1, 1, M, NH * HD))
        self._tick('att_oreshape')
        kvpf, kvjobs, k, vv = kvw
        if kvpf:   # ink2 S113: the ring rows + conv history after the chunk's kvpf program
            from ink_hnorm import launch
            launch(self._kvpf.build_update(kvjobs, M, A, St // 32, W.WIN, self._cpt(), bs=0 if loc else Bs, glob=not loc))
        else:
            self.kv_write(self.m.K[v], k, loc)
            self.kv_write(self.m.V[v], vv, loc)
        self._tick('att_write')
        if og_:   # ink2 S146: permute + gate slice + o * sigmoid(g) in one program (bitwise the chain)
            if getattr(self, "_ogate", None) is None:
                from ink_ogate import OGate
                self._ogate = OGate(d.dev)
            o = self._ogate(o, g[1], g[2])
        else:
            if isinstance(g, tuple):
                g = ttnn.slice(g[1], (0, 0, 0, g[2]), (1, 1, M, g[2] + NH * HD))
            o = d.bf(ttnn.multiply(d.f32(o), ttnn.sigmoid(d.f32(g))))
        self._tick('att_gate')
        r_ = d.bf(self.mmw(o, Ld.get("wo_i", Ld["wo"])))
        if self._nmesh() > 1 and self.m.nh != W.NH:   # S39: heads split over the cards: sum the wo partials
            r_ = d.bf(self._allred(r_))
        self._tick("att_wo")
        return r_

    # ---------------------------------------------------------------- MoE
    def _tick(self, name):
        """INK_PF_MOEPROF=1: synced section timer (accumulates into self.mt; name = the section that just ended)."""
        if os.environ.get("INK_PF_MOEPROF") != "1":
            return
        ttnn.synchronize_device(self.d.dev)
        t = time.perf_counter()
        if name is not None:
            self.mt = getattr(self, "mt", {})
            self.mt[name] = self.mt.get(name, 0.0) + t - self._t0
        self._t0 = t

    def moe(self, l, x):
        mode = os.environ.get("INK_PF_MOE", "emm")
        return self.moe_emm(l, x) if mode == "emm" else self.moe_sparse(l, x) if mode == "sparse" else self.moe_dense(l, x)

    def moe_emm(self, l, x):
        """host routing (as moe_sparse); slots = (expert, group of <= 32 of its tokens); the decode ExpertMM v2 kernels
        multiply all 32 rows of a slot's activation tile (non-shared mode reads full tiles), so each used expert's
        weights stream once per 32 tokens at the decode kernel's ~330 GB/s; <= 128 slots per call."""
        d, M, n = self.d, self.M, self.n
        Ld = self.m.L[l]
        self._tick(None)
        NM = self._nmesh()
        use_cr = CROUTE and NM == 1   # merge: CRoute on 1 card; the mesh path (S39) needs the host slot / rank / w
        dev_r = None
        from ink_bsfp4 import BsW as _BsW
        _g0 = self.m.EXP[l][0]
        _e8 = getattr(self.m, "_emm8n", None)
        _bf8 = (not isinstance(_g0, _BsW)) and _e8 is not None and id(_g0) in _e8.map and os.environ.get("INK_PF_PFG_BF8", "1") == "1"
        use_pfg = PFG and (use_cr or (NM > 1 and CROUTE)) and (isinstance(_g0, _BsW) or _bf8)
        if use_pfg and NM > 1:   # PF5: EP by expert owner, the card routing on every card (one program per card)
            if getattr(self, "_croute", None) is None:
                from ink_croute import CRoute
                self._croute = CRoute(d.dev, W.E, W.K, self.scale, pfg=True)
            dev_r = self._croute(self.mm(x, Ld["router"], F32), Ld["rbias"], M, n, NM=NM, mesh_cards=True)
            self._tick("router")
            return self._moe_pfg(l, x, dev_r, dev_r["SMAX"], None, M)
        if use_cr:   # bsfp4 S35: top-K + slot grouping on the card; the host reads back only cnt (S, sid, used experts)
            if getattr(self, "_croute", None) is None:
                from ink_croute import CRoute
                self._croute = CRoute(d.dev, W.E, W.K, self.scale, pfg=PFG or os.environ.get("INK_PF_PFG") == "1")
            lgr = self.mm(x, Ld["router"], F32)
            self._tick("router_mm")
            dev_r = self._croute(lgr, Ld["rbias"], M, n)
            if use_pfg and "tgu" in dev_r:   # PF4: the card built the job tables, no host readback
                self._tick("router")
                return self._moe_pfg(l, x, dev_r, dev_r["SMAX"], None, M)
            cv = ttnn.to_torch(dev_r["cnt"]).reshape(-1).to(torch.int64) & 0xFFFFFFFF
            cnt = cv[:W.E]
            ngrp = (cnt + 31) // 32
            S = int(cv[W.E])
            sid = torch.repeat_interleave(torch.arange(W.E), ngrp)
            if self.routelog is not None:
                self.routelog.append((l, (ttnn.to_torch(dev_r["ids"]).reshape(M, W.K).to(torch.int64) & 0xFFFFFFFF)[:n].clone()))
            if os.environ.get("INK_PF_CROUTE_CHECK", "0") == "1":   # gate: card ids vs the host top-K (same logits)
                lgh = ttnn.to_torch(self.mm(x, Ld["router"], F32)).float().reshape(M, -1)[:, :W.E]
                sh = torch.sigmoid(lgh)
                selh = sh + Ld["rbias"].reshape(1, -1)
                ih = torch.topk(selh, W.K, dim=-1).indices[:n]
                ic = (ttnn.to_torch(dev_r["ids"]).reshape(M, W.K).to(torch.int64) & 0xFFFFFFFF)[:n]
                diff = ~(torch.sort(ih, 1).values == torch.sort(ic, 1).values).all(1)
                gaps = []
                for m_ in torch.nonzero(diff).flatten().tolist():
                    v_ = torch.sort(selh[m_], descending=True).values
                    gaps.append(float(v_[W.K - 1] - v_[W.K]))
                print(f"CROUTE_CHECK visit layer {l}: rows with a different expert set {int(diff.sum())}/{n}"
                      + (f", 8th-9th gaps {['%.1e' % g_ for g_ in gaps[:4]]}" if gaps else ""), flush=True)
        if not use_cr:
            if os.environ.get("INK_PF_FAKEROUTE", "0") == "1":   # S38 probe (timing only, outputs wrong): no router readback
                self.mm(x, Ld["router"], F32)
                if getattr(self, "_fake_lg", None) is None or self._fake_lg.shape[0] != M:
                    g_ = torch.Generator().manual_seed(0)
                    self._fake_lg = torch.randn(M, W.E, generator=g_)
                lg = self._fake_lg
            else:
                lg = self.m.host(self.mm(x, Ld["router"], F32)).float().reshape(M, -1)[:, :W.E]
            s = torch.sigmoid(lg)
            ids = torch.topk(s + Ld["rbias"].reshape(1, -1), W.K, dim=-1).indices                  # [M, 8]
            w = torch.gather(s, 1, ids)
            w = w / (w.sum(-1, keepdim=True) + 1e-20) * self.scale
            if self.routelog is not None:
                self.routelog.append((l, ids[:n].clone()))
            ids[n:] = ids[0]
            flat = ids.reshape(-1)
            order = torch.argsort(flat, stable=True)
            cnt = torch.bincount(flat, minlength=W.E)
            start = torch.cumsum(cnt, 0) - cnt
            rank = torch.empty_like(flat)
            rank[order] = torch.arange(flat.numel()) - start[flat[order]]                          # position within its expert
            ngrp = (cnt + 31) // 32
            gstart = torch.cumsum(ngrp, 0) - ngrp
            slot = gstart[flat] + rank // 32                                                        # slot of each (token, k)
            S = int(ngrp.sum())
            sid = torch.repeat_interleave(torch.arange(W.E), ngrp)                                  # expert of each slot
            gidx = torch.zeros(S * 32, dtype=torch.int32)
            gidx[slot * 32 + rank % 32] = (torch.arange(flat.numel()) // W.K).int()
            sidx = (slot * 32 + rank % 32).reshape(1, M * W.K).int()
        self._tick("router")
        if use_pfg:   # bsfp4 PF3: one gather, the grouped kernels, the k-sum
            return self._moe_pfg(l, x, dev_r, S, sid, M)
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.uint32, layout=RM, device=d.dev)  # noqa: E731
        NM = self._nmesh()
        if NM > 1:   # S39: card c runs slot groups [c*Sp, (c+1)*Sp) (padded with dummy slots: same programs on every card)
            Sp = -(-S // NM)
            gidx_c, sid_c = [], []
            for c_ in range(NM):
                a_, b_ = min(S, c_ * Sp), min(S, (c_ + 1) * Sp)
                gc = torch.zeros(Sp * 32, dtype=torch.int32)
                gc[:(b_ - a_) * 32] = gidx[a_ * 32:b_ * 32]
                sc = torch.zeros(Sp, dtype=torch.long)
                sc[:b_ - a_] = sid[a_:b_]
                sc[b_ - a_:] = sid[0]
                gidx_c.append(gc)
                sid_c.append(sc)
        xrm = ttnn.reshape(ttnn.to_layout(x, RM), (M, W.H))
        gu, dn = self.m.EXP[l]
        from ink_bsfp4 import BsW
        bsd = BSDEC and isinstance(gu, BsW)
        from ink_tt import BSFP4
        small = BSDEC and (BSFP4 or os.environ.get("INK_PF_SMALL") == "1")   # bsfp4 tree: the decode model's L1 tensors leave less room for ExpertMM's CBs
        if small and not hasattr(self, "_pf_emm"):
            from ink_bsdec import BsDec
            from ink_moe import ExpertMM
            self._bsdec = BsDec(d.dev)
            self._pf_emm = ExpertMM(d.dev, n_cores=PF_EMM_NC, D=int(os.environ.get("INK_PF_BSDEC_D", "8")))
            self._pf_dauto = "INK_PF_BSDEC_D" not in os.environ   # bsfp4 S28: D 8 -> 4 when its CBs collide with L1 buffers
        if NM > 1 and not hasattr(self, "_pf_emm"):   # S39: the EP model's ExpertMM splits decode slots; prefill wants the plain one
            from ink_moe import ExpertMM
            self._pf_emm = ExpertMM(d.dev, D=int(os.environ.get("INK_PF_BSDEC_D", "8")))
            self._pf_dauto = "INK_PF_BSDEC_D" not in os.environ
            if bsd and not hasattr(self, "_bsdec"):
                from ink_bsdec import BsDec
                self._bsdec = BsDec(d.dev)
        emm = self._pf_run if (small or NM > 1) else self.m.emm
        SC = int(os.environ.get("INK_PF_BSDEC_NS", "128")) if (small or NM > 1) else 128
        il = self.m.il
        outs = []
        pfx = bsd and PFX and NM == 1   # bsfp4 S50: the mesh branch (S39) feeds ExpertMM with BF8 stacks
        if pfx and getattr(self, "_pfx", None) is None:
            from ink_pfx import PfxMM
            if not hasattr(self, "_bsdec"):
                from ink_bsdec import BsDec
                self._bsdec = BsDec(d.dev)
            self._pfx = PfxMM(d.dev, self._bsdec)
        once = bsd and (PF_ONCE or NM > 1) and not pfx   # S39: on a mesh the same expert set is decoded on every card
        if once:   # bsfp4 S27: decode every expert used in this visit once (one stack for all slot chunks), not per chunk
            used_all = torch.unique(sid[:S])
            pos_all = torch.zeros(W.E, dtype=torch.int32)
            pos_all[used_all] = torch.arange(len(used_all), dtype=torch.int32)
            gu_all = self._bsdec(gu, used_all.tolist(), layer=l, which="gu")
            dn_all = self._bsdec(dn, used_all.tolist(), layer=l, which="dn")
            self._tick("bsdec")
        for c0 in range(0, Sp if NM > 1 else S, SC):
            c1 = min(Sp if NM > 1 else S, c0 + SC)
            ns = c1 - c0
            guc, dnc = gu, dn
            if NM > 1:   # S39: per-card gather rows and slot ids (sharded uploads)
                xs = ttnn.reshape(ttnn.embedding(self._upsh([g_[c0 * 32:c1 * 32].reshape(1, -1) for g_ in gidx_c], ttnn.uint32),
                                                 xrm, layout=TILE), (1, ns, 32, W.H))
                spc = []
                for sc in sid_c:
                    sp_ = torch.zeros(128, dtype=torch.int32)
                    sp_[:ns] = (pos_all[sc[c0:c1]] if once else sc[c0:c1]).int()
                    spc.append(sp_.reshape(1, 1, 1, 128))
                idt = self._upsh(spc, ttnn.uint16)
                if once:
                    guc, dnc = gu_all, dn_all
                self._tick("gather")
                y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, ns, 32, 2 * il]), BF16, TILE, d.dev, DRAM)
                emm(xs, guc, idt, ns, False, out=y, nslot_ct=SC)
                self._tick("gate_up")
                a = self._csw_run(y, ns, il)
                o = ttnn.allocate_tensor_on_device(ttnn.Shape([1, ns, 32, W.H]), BF16, TILE, d.dev, DRAM)
                emm(a, dnc, idt, ns, False, out=o, nslot_ct=SC)
                outs.append(ttnn.reshape(ttnn.to_layout(o, RM), (ns * 32, W.H)))
                self._tick("down")
                continue
            gsl = ttnn.slice(dev_r["gidx"], (0, c0 * 32), (1, c1 * 32)) if use_cr else up(gidx[c0 * 32:c1 * 32].reshape(1, -1))
            xs = ttnn.reshape(ttnn.embedding(gsl, xrm, layout=TILE), (1, ns, 32, W.H))
            sp = torch.zeros(128, dtype=torch.int32)
            sp[:ns] = sid[c0:c1]
            if once:
                sp[:ns] = pos_all[sid[c0:c1]]
                guc, dnc = gu_all, dn_all
            elif bsd and not pfx:   # bsfp4: decode this call's experts into the BF8 scratch, slot ids -> stack positions
                used = torch.unique(sid[c0:c1])
                pos = torch.zeros(W.E, dtype=torch.int32)
                pos[used] = torch.arange(len(used), dtype=torch.int32)
                sp[:ns] = pos[sid[c0:c1]]
                guc = self._bsdec(gu, used.tolist(), layer=l, which="gu")
                dnc = self._bsdec(dn, used.tolist(), layer=l, which="dn")
                self._tick("bsdec")
            if pfx:   # the real expert id per slot: the fused kernel decodes each slot's columns itself
                sp[:ns] = sid[c0:c1]
            idt = ttnn.from_torch(sp.reshape(1, 1, 1, 128), dtype=ttnn.uint16, layout=RM, device=d.dev)
            self._tick("gather")
            y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, ns, 32, 2 * il]), BF16, TILE, d.dev, DRAM)
            if pfx:
                if PFX2:   # bsfp4 S41: expert-major groups (one decode per column and group)
                    self._pfx.grouped(xs, gu, sid[c0:c1].tolist(), ns, out=y, layer=l, which="gu")
                else:
                    self._pfx(xs, gu, idt, ns, out=y, nslot_ct=SC, layer=l, which="gu")
            else:
                emm(xs, guc, idt, ns, False, out=y, nslot_ct=SC)
            self._tick("gate_up")
            if PFCSW:
                if getattr(self, "_csw", None) is None:
                    from ink_cswiglu import CSwiGLU
                    self._csw = CSwiGLU(d.dev, n_cores=int(os.environ.get("INK_PF_CSW_CORES", "96")), gcap=W.GCAP,
                                        ucap=W.UCAP, full=True)
                a = self._csw(y)
            else:
                gg = d.f32(ttnn.slice(y, (0, 0, 0, 0), (1, ns, 32, il)))
                uu = d.f32(ttnn.slice(y, (0, 0, 0, il), (1, ns, 32, 2 * il)))
                a = d.bf(ttnn.multiply(ttnn.multiply(ttnn.tanh(ttnn.multiply(gg, 1 / W.GCAP)), ttnn.sigmoid(gg)),
                                       ttnn.tanh(ttnn.multiply(uu, 1 / W.UCAP))))
            self._tick("swiglu")
            o = ttnn.allocate_tensor_on_device(ttnn.Shape([1, ns, 32, W.H]), BF16, TILE, d.dev, DRAM)
            if pfx:
                if PFX2:   # bsfp4 S41: expert-major groups (one decode per column and group)
                    self._pfx.grouped(a, dn, sid[c0:c1].tolist(), ns, out=o, layer=l, which="dn")
                else:
                    self._pfx(a, dn, idt, ns, out=o, nslot_ct=SC, layer=l, which="dn")
            else:
                emm(a, dnc, idt, ns, False, out=o, nslot_ct=SC)
            outs.append(ttnn.reshape(ttnn.to_layout(o, RM), (ns * 32, W.H)))
            self._tick("down")
        orm = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=0)
        if NM > 1:   # S39: each card sums its own (token, k) pairs (others read the zero row Sp*32), then the cards add
            orm = ttnn.concat([orm, ttnn.reshape(ttnn.to_layout(d.up(torch.zeros(1, 1, 32, W.H), BF16), RM), (32, W.H))], dim=0)
            sl = slot.reshape(M, W.K).t().reshape(-1)          # k-major
            rr_ = (rank % 32).reshape(M, W.K).t().reshape(-1)
            own = sl // Sp
            skc = []
            for c_ in range(NM):
                v_ = torch.full_like(sl, Sp * 32)
                mine = own == c_
                v_[mine] = (sl[mine] - c_ * Sp) * 32 + rr_[mine]
                skc.append(v_.reshape(1, -1).int())
            ob = ttnn.reshape(ttnn.embedding(self._upsh(skc, ttnn.uint32), orm, layout=TILE), (1, 1, W.K * M, W.H))
            wc = ttnn.to_layout(ttnn.from_torch(w.t().reshape(1, 1, W.K * M, 1).float().contiguous(), dtype=F32,
                                                layout=ttnn.ROW_MAJOR_LAYOUT, device=d.dev), TILE)
            out = self.mm(self._ksum(M, W.K), ttnn.multiply(ob, wc, dtype=F32), F32)
            self._tick("comb_local")
            out = self._allred(out)
            self._tick("comb_red")
            return d.bf(ttnn.reshape(out, (1, 1, M, W.H)))
        if COMB2:   # k-major gather [K*M, H] (no padding), * w per row, then [I I .. I] @ -> [M, H] (exact sums)
            if use_cr:
                ob = ttnn.reshape(ttnn.embedding(dev_r["sk"], orm, layout=TILE), (1, 1, W.K * M, W.H))
                wc = ttnn.to_layout(ttnn.reshape(dev_r["wk"], (1, 1, W.K * M, 1)), TILE)
            else:
                sk = sidx.reshape(M, W.K).t().reshape(1, W.K * M).contiguous()
                ob = ttnn.reshape(ttnn.embedding(up(sk), orm, layout=TILE), (1, 1, W.K * M, W.H))
                wc = ttnn.to_layout(ttnn.from_torch(w.t().reshape(1, 1, W.K * M, 1).float().contiguous(), dtype=F32,
                                                    layout=ttnn.ROW_MAJOR_LAYOUT, device=d.dev), TILE)
            obw = ttnn.multiply(ob, wc, dtype=F32)
            out = self.mm(self._ksum(M, W.K), obw, F32)
        else:
            if use_cr:
                ob = ttnn.reshape(ttnn.embedding(dev_r["sidx"], orm, layout=TILE), (1, M, W.K, W.H))
                wtd = ttnn.to_layout(ttnn.reshape(dev_r["w"], (1, M, 1, W.K)), TILE)
            else:
                ob = ttnn.reshape(ttnn.embedding(up(sidx), orm, layout=TILE), (1, M, W.K, W.H))
                wt = torch.zeros(1, M, 1, W.K)
                wt[0, :, 0, :] = w
                wtd = d.up(wt, F32)
            out = self.mm(wtd, ob, F32)
        self._tick("combine")
        return d.bf(ttnn.reshape(out, (1, 1, M, W.H)))

    def _moe_pfg(self, l, x, dev_r, S, sid, M):
        d = self.d
        gu, dn = self.m.EXP[l]
        if getattr(self, "_pfg", None) is None:
            from ink_bsdec import BsDec
            from ink_pfg import PfgMM
            if not hasattr(self, "_bsdec"):
                self._bsdec = BsDec(d.dev)
            self._pfg = PfgMM(d.dev, self._bsdec, gcap=W.GCAP, ucap=W.UCAP)
        from ink_pfg import combine_k
        xrm = ttnn.reshape(ttnn.to_layout(x, RM), (M, W.H))
        gsl = ttnn.slice(dev_r["gidx"], (0, 0), (1, S * 32))
        xs = ttnn.reshape(ttnn.embedding(gsl, xrm, layout=TILE), (1, S, 32, W.H))
        self._tick("gather")
        tg, td = (dev_r.get("tgu"), dev_r.get("tdn")) if sid is None else (None, None)
        if sid is None and os.environ.get("INK_PFG_SELF", "1") == "1":   # bsfp4: the PfgMM cores build their job rows from cnt
            tg = td = dev_r["cnt"]
        sidl = sid[:S].tolist() if sid is not None else None
        from ink_bsfp4 import BsW as _BsW
        kg = kd_ = None
        if not isinstance(gu, _BsW):   # TR1: the BF8 layers' N-major stacks (ink_emm8n map)
            e8 = self.m._emm8n
            kg, kd_ = (int(gu.shape[-2]), int(gu.shape[-1])), (int(dn.shape[-2]), int(dn.shape[-1]))
            gu, dn = e8.map[id(gu)][1], e8.map[id(dn)][1]
        a = self._pfg(xs, gu, sidl, S, True, layer=l, which="gu", wt=dev_r["wrow"], table=tg, cmax=self._croute.pfg_cm[0] if tg is not None else None,
                      kn=kg)
        self._tick("gate_up")
        NM = self._nmesh()
        if NM > 1 and os.environ.get("INK_PF_OBNOFILL", "0") == "1":   # bsfp4 timing probe only (garbage output): no zero fill
            ob = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, W.K * M, W.H]), F32, TILE, d.dev, DRAM)
            self._tick("ob_fill")
        elif NM > 1:   # PF5: only own rows are written; the others must add zero
            ob = ttnn.zeros_like(ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, W.K * M, W.H]), F32, TILE, d.dev, DRAM))   # on-card fill: ttnn.zeros(device=) is built on the host (50 / 207 ms at M = 512 / 2048)
            self._tick("ob_fill")
        else:
            ob = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, W.K * M, W.H]), F32, TILE, d.dev, DRAM)
        self._pfg(a, dn, sidl, S, False, layer=l, which="dn", rowmap=dev_r["rmap"], ob=ob, table=td,
                  cmax=self._croute.pfg_cm[1] if td is not None else None, kn=kd_)
        self._tick("down")
        if os.environ.get("INK_PF_KSUM", "1") == "1" and self._mb1():   # bsfp4: the k-sum as one program (bitwise equal)
            if getattr(self, "_ksumk", None) is None:
                from ink_ksum import KSum
                self._ksumk = KSum(d.dev)
            out = self._ksumk(ob, M, W.K, W.H)
        else:
            out = combine_k(ob, M, W.K, W.H, F32)
        self._tick("combine")
        if NM > 1:
            out = self._allred(out)
            self._tick("comb_red")
        return d.bf(ttnn.reshape(out, (1, 1, M, W.H)))

    def _csw_run(self, y, ns, il):
        """capped SwiGLU of one slot chunk (S27 program, or the eltwise chain with INK_PF_CSW=0)."""
        d = self.d
        if PFCSW:
            if getattr(self, "_csw", None) is None:
                from ink_cswiglu import CSwiGLU
                self._csw = CSwiGLU(d.dev, n_cores=int(os.environ.get("INK_PF_CSW_CORES", "96")), gcap=W.GCAP,
                                    ucap=W.UCAP, full=True)
            a = self._csw(y)
        else:
            gg = d.f32(ttnn.slice(y, (0, 0, 0, 0), (1, ns, 32, il)))
            uu = d.f32(ttnn.slice(y, (0, 0, 0, il), (1, ns, 32, 2 * il)))
            a = d.bf(ttnn.multiply(ttnn.multiply(ttnn.tanh(ttnn.multiply(gg, 1 / W.GCAP)), ttnn.sigmoid(gg)),
                                   ttnn.tanh(ttnn.multiply(uu, 1 / W.UCAP))))
        self._tick("swiglu")
        return a

    def _pf_run(self, *a, **k):
        """the prefill ExpertMM; with INK_PF_BSDEC_D unset, a static-CB clash with the decode model's L1 buffers
        (the check runs before launch) rebuilds it once with D = 4 and retries (D only sets the read depth: same math)."""
        try:
            return self._pf_emm(*a, **k)
        except RuntimeError as e:
            if not (getattr(self, "_pf_dauto", False) and "clash with L1 buffers" in str(e) and self._pf_emm.D > 4):
                raise
            from ink_moe import ExpertMM
            print(f"bsfp4: prefill ExpertMM D {self._pf_emm.D} -> 4 (CBs clash with L1 buffers)", flush=True)
            self._pf_emm = ExpertMM(self.d.dev, n_cores=PF_EMM_NC, D=4)
            self._pf_dauto = False
            return self._pf_emm(*a, **k)

    def moe_sparse(self, l, x):
        """router logits -> host (top-8 of sigmoid + bias, renormalised weights, fp32 like route8); tokens gathered per
        expert into [1, 128, Cap, H] (Cap = max load rounded up to 32: nothing dropped), batched expert matmuls, results
        gathered back per (token, slot) and combined with the weights."""
        d, M, n = self.d, self.M, self.n
        self._tick(None)
        Ld = self.m.L[l]
        self._tick('router')
        lg = ttnn.to_torch(self.mm(x, Ld["router"], F32)).float().reshape(M, -1)[:, :W.E]
        s = torch.sigmoid(lg)
        ids = torch.topk(s + Ld["rbias"].reshape(1, -1), W.K, dim=-1).indices                  # [M, 8]
        w = torch.gather(s, 1, ids)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * self.scale
        ids[n:] = ids[0]                                                                        # padded rows: harmless copies
        flat = ids.reshape(-1)
        cnt = torch.bincount(flat, minlength=W.E)
        cap = max(32, -(-int(cnt.max()) // 32) * 32)
        order = torch.argsort(flat, stable=True)
        start = torch.cumsum(cnt, 0) - cnt
        slot = torch.empty_like(flat)
        slot[order] = torch.arange(flat.numel()) - start[flat[order]]
        gidx = torch.zeros(W.E * cap, dtype=torch.int32)
        gidx[flat * cap + slot] = (torch.arange(flat.numel()) // W.K).int()                   # expert slot -> token row
        sidx = (flat * cap + slot).reshape(1, M * W.K).int()                                   # (token, k) -> expert slot
        self._tick('host')
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.uint32, layout=RM, device=d.dev)  # noqa: E731
        xs = ttnn.embedding(up(gidx.reshape(1, -1)), ttnn.reshape(ttnn.to_layout(x, RM), (M, W.H)), layout=TILE)
        self._tick('gather')
        xs = ttnn.reshape(xs, (1, W.E, cap, W.H))
        gu, dn = self.m.EXP[l]
        y = self.mm(xs, gu, BF16, self.hifi2)                                                  # [1,128,cap,2I]
        self._tick('gate_up')
        il = self.m.il
        gg = d.f32(ttnn.slice(y, (0, 0, 0, 0), (1, W.E, cap, il)))
        uu = d.f32(ttnn.slice(y, (0, 0, 0, il), (1, W.E, cap, 2 * il)))
        a = ttnn.multiply(ttnn.multiply(ttnn.tanh(ttnn.multiply(gg, 1 / W.GCAP)), ttnn.sigmoid(gg)),
                          ttnn.tanh(ttnn.multiply(uu, 1 / W.UCAP)))
        self._tick('swiglu')
        o = self.mm(d.bf(a), dn, BF16, self.hifi2)                                             # [1,128,cap,H]
        ob = ttnn.embedding(up(sidx), ttnn.reshape(ttnn.to_layout(o, RM), (W.E * cap, W.H)), layout=TILE)  # [1, M*8, H]
        self._tick('down+scatter')
        ob = ttnn.reshape(ob, (1, M, W.K, W.H))
        wt = torch.zeros(1, M, 1, W.K)
        wt[0, :, 0, :] = w
        out = self.mm(d.up(wt, F32), ob, F32)                                                  # [1,M,1,H]
        self._tick('combine')
        return d.bf(ttnn.reshape(out, (1, 1, M, W.H)))

    def moe_dense(self, l, x):
        d, M = self.d, self.M
        Ld = self.m.L[l]
        s = ttnn.sigmoid(self.mm(x, Ld["router"], F32))                                # [1,1,M,128]
        _, ids = ttnn.topk(ttnn.add(s, Ld["rbias_d"]), W.K, dim=-1, largest=True, sorted=True)
        idf = ttnn.typecast(ids, F32) if ids.dtype != F32 else ids
        mask = None
        for k in range(W.K):
            e = ttnn.eq(ttnn.slice(idf, (0, 0, 0, k), (1, 1, M, k + 1)), self.m.AR)
            mask = e if mask is None else ttnn.add(mask, e)
        w = ttnn.multiply(s, mask)
        w = ttnn.multiply(w, ttnn.multiply(ttnn.reciprocal(ttnn.add(ttnn.sum(w, dim=-1, keepdim=True), 1e-20)), self.scale))
        gu, dn = self.m.EXP[l]
        xr = ttnn.repeat(x, ttnn.Shape([1, W.E, 1, 1]))                                 # [1,128,M,H]
        y = self.mm(xr, gu, BF16, self.hifi2)                                           # [1,128,M,2I]
        il = self.m.il
        gg = d.f32(ttnn.slice(y, (0, 0, 0, 0), (1, W.E, M, il)))
        uu = d.f32(ttnn.slice(y, (0, 0, 0, il), (1, W.E, M, 2 * il)))
        a = ttnn.multiply(ttnn.multiply(ttnn.tanh(ttnn.multiply(gg, 1 / W.GCAP)), ttnn.sigmoid(gg)),
                          ttnn.tanh(ttnn.multiply(uu, 1 / W.UCAP)))
        o = self.mm(d.bf(a), dn, BF16, self.hifi2)                                      # [1,128,M,H]
        o = ttnn.permute(o, (0, 2, 1, 3))                                               # [1,M,128,H]
        wm = ttnn.reshape(w, (1, M, 1, W.E))
        out = self.mm(wm, o, F32)                                                       # [1,M,1,H]
        return d.bf(ttnn.reshape(out, (1, 1, M, W.H)))

    # ---------------------------------------------------------------- layer / chunk
    def layer(self, v, l, h, blocks, mlist):
        d = self.d
        Ld = self.m.L[l]
        cv = self.m.conv[v]
        boundary = l % W.NBLK == 0
        self._block_in = h
        self._tick("l_pre")
        if Ld["local"]:
            a = h if Ld["aq"] is None else self.attn_res(Ld["aq"], blocks + [h])[0]
            self._tick("l_ares_att")
            if mlist is None:
                xq = xk = xv = self.wnorm(a, Ld["norm_in"])
            else:
                cq, ck, cv_ = (self.controller(Ld["ctl_q"], a, mlist[0]), self.controller(Ld["ctl_k"], a, mlist[1]),
                               self.controller(Ld["ctl_v"], a, mlist[2]))
                self._tick("l_ctl_att")
                xq, xk, xv = self.wnorm(cq, Ld["norm_in"]), self.wnorm(ck, Ld["norm_in"]), self.wnorm(cv_, Ld["norm_in"])
            self._tick("l_norm_att")
        else:
            if Ld["aq"] is None:
                aq = ak = av = h
            else:
                aq, ak, av = self.attn_res(Ld["aq"], blocks + [h])
            self._tick("l_ares_att")
            if mlist is not None:
                aq = self.controller(Ld["ctl_q"], aq, mlist[0])
                ak = self.controller(Ld["ctl_k"], ak, mlist[1])
                av = self.controller(Ld["ctl_v"], av, mlist[2])
                self._tick("l_ctl_att")
            xq, xk, xv = self.wnorm(aq, Ld["norm_q"]), self.wnorm(ak, Ld["norm_k"]), self.wnorm(av, Ld["norm_v"])
            self._tick("l_norm_att")
        ao = self.attention(v, Ld, xq, xk, xv, cv)
        self._tick("l_att_rest")
        ao = d.bf(self.conv(cv["attn"], ao, Ld["attnconv"]))
        self._tick("l_conv_att")
        hs = d.f32(ao)
        lblocks = blocks + [h] if boundary else blocks
        if not boundary:
            hs = ttnn.add(d.f32(h), hs)
        resid = hs
        self._tick("l_resid1")
        mi = self.attn_res(Ld["mq"], lblocks + [hs])[0]
        self._tick("l_ares_mlp")
        if mlist is not None:
            mi = self.controller(Ld["ctl_mlp"], mi, mlist[3])
            self._tick("l_ctl_mlp")
        xm = self.wnorm(mi, Ld["norm_mlp"])
        self._tick("l_norm_mlp")
        mo = self.moe(l, xm)
        self._tick("l_moe_rest")
        mo = d.bf(self.conv(cv["mlp"], mo, Ld["mlpconv"]))
        self._tick("l_conv_mlp")
        out = d.bf(ttnn.add(resid, d.f32(mo)))
        self._tick("l_resid2")
        return out

    def chunk_params(self):
        """TR3: the chunk-params device tensor (ink_kvw.ChunkParams, layout agreed with ink2) for this chunk; written
        by the host only when the values change, never inside a capture (PrefillT writes it before its replays)."""
        if getattr(self, "_cp", None) is None:
            from ink_kvw import ChunkParams, KVW as _KVW
            self._cp = ChunkParams(self.d.dev)
            self._kvw = _KVW(self.d.dev, self._cp)
        if not getattr(self, "_cp_frozen", False):
            self._cp.set(self.p0, self.n, self.M)
        return self._cp

    def chunk(self, toks, record=None, all_logits=False):
        m, d = self.m, self.d
        self.n = len(toks)
        self.M = M = max(32, -(-self.n // 32) * 32)
        self.p0 = m.pos
        self._rc, self._keep, self._stk, self._rf = {}, [], {}, {}
        self._shm = None
        self._taps = []
        emb = torch.zeros(1, 1, M, W.H)
        emb[0, 0, :self.n] = torch.stack([m.emb_sl[int(t)] for t in toks]).float()
        x = d.up(emb, BF16)
        self.idx = LazyIdx(self)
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
            mlist = self.attn_res(m.msg_q[l - W.LOOP0], prev_blocks + [prev_h]) if p > 0 else None
            h = self.layer(v, l, h, blocks, mlist)
            if l % W.NBLK == 0:
                blocks.append(self._block_in)
            if record is not None:
                record.append(self.m.host(h).float().reshape(M, W.H)[:self.n])
            if getattr(self, "tap_out", None) is not None and v in (4, 22, 40):   # ink2: the drafter taps (record 4 / 22 / 40)
                self._taps.append(self.m.host(h).float().reshape(M, W.H)[:self.n].bfloat16())
        fin = self.attn_res(m.out_q, blocks + [h])[0]
        fin = self.wnorm(fin, m.final_norm)
        if getattr(self, "tap_out", None) is not None:   # + the final normed state (record 48): [n, 4, H] per chunk
            self._taps.append(self.m.host(fin).float().reshape(M, W.H)[:self.n].bfloat16())
            self.tap_out.append(torch.stack(self._taps, 1))
            self._taps = []
        if record is not None:
            record.append(self.m.host(fin).float().reshape(M, W.H)[:self.n])
        if all_logits:
            lg = self.m.host(self.mmw(fin, m.head, F32)).float().reshape(M, -1)[:self.n, :W.VOCAB]
        else:
            last = ttnn.to_layout(ttnn.slice(ttnn.to_layout(fin, RM), (0, 0, self.n - 1, 0), (1, 1, self.n, W.H)), TILE)
            lg = self.m.host(self.mmw(last, m.head, F32)).float().reshape(-1)[:W.VOCAB]
        m.pos += self.n
        return torch.tanh(lg / W.SOFTCAP) * W.SOFTCAP

    def _mb1(self):
        """bsfp4: my replicated kernels (ARES, CTLT, KVW, KSUM) run on 1 card, and on the mesh with INK_PF_MESHB=1
        (one ProgramDescriptor runs on every card; mesh tensors share their addresses)."""
        return self._nmesh() == 1 or os.environ.get("INK_PF_MESHB", "1") == "1"

    def _nmesh(self):
        """S39: number of cards of the model's mesh (1 = single card, the original paths)."""
        return getattr(self.m, "n", 1) if os.environ.get("INK_PFL_MESH", "1") == "1" else 1

    def _cpt(self):
        """ink2 S118: the chunk-params tensor (uint32 [1,1,1,16] DRAM; words 0 p0, 1 n, 2 M, 3 p0 % WIN, 4 KVPF slot,
        5 A, 6 St, 7 Bs, 8 bucket, 9 kvpf_ok) that the KVPF update and BiasPF kernels read p0 / n from. bsfp4's ChunkParams
        (self._cp.t, written before each chunk, outside any trace) when present; otherwise a stand-in written here on the
        first use in a chunk (eager runs only: a host write inside a trace capture would not replay)."""
        if hasattr(self, "chunk_params"):   # bsfp4 ChunkParams (merged trees): written for THIS chunk; it was only written in
            return self.chunk_params().t     # kv_write, so local visits read the previous chunk p0 / n; skipped when frozen
        cp = getattr(self, "_cp", None)
        if cp is not None and getattr(cp, "t", None) is not None:
            return cp.t
        key = (self.p0, self.n, self.M)
        if getattr(self, "_cp2", None) is None:
            self._cp2 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 16]), ttnn.uint32, RM, self.d.dev, ttnn.DRAM_MEMORY_CONFIG)
            self._cp2_key = None
        if self._cp2_key != key:
            A, St, Bs = self._geom(True)
            w = [self.p0, self.n, self.M, self.p0 % W.WIN, (self.p0 // 32) % (W.WIN // 32), A, St, Bs, 0,
                 int(self.p0 % 32 == 0 and self.n >= 3)] + [0] * 6
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor(w, dtype=torch.int32).reshape(1, 1, 1, 16),
                                                            dtype=ttnn.uint32, layout=RM), self._cp2)
            self._cp2_key = key
        return self._cp2

    def _allred(self, x):
        """S39 / S40: sum of the per-card partials, independent of the decode's RED / XC fusion modes.
        INK_PFL_RED: ar32 (fp32 all-reduce), ar16 (bf16 all-reduce), ag16 (bf16 all-gather + fp32 add, default)."""
        import ink_tp as TP
        mode = os.environ.get("INK_PFL_RED", "ag16")
        if mode == "ar32":
            return ttnn.all_reduce(x if x.dtype == F32 else ttnn.typecast(x, F32), num_links=TP.LINKS, topology=TP.TOPO)
        if mode == "ar16":
            return ttnn.typecast(ttnn.all_reduce(x if x.dtype == BF16 else ttnn.typecast(x, BF16), num_links=TP.LINKS,
                                                 topology=TP.TOPO), F32)
        n = self._nmesh()
        if mode in ("rs32ag", "rs16ag") and int(x.shape[-2]) % (32 * n) == 0:   # ink2: reduce-scatter on the rows, then
            dt = F32 if mode == "rs32ag" else BF16                               # all-gather (an all-reduce by halves): N=2
            xx = x if x.dtype == dt else ttnn.typecast(x, dt)                    # M=2048 0.18 ms vs ag16 0.55 (xbench.py)
            return ttnn.typecast(ttnn.all_gather(ttnn.reduce_scatter(xx, 2, topology=TP.TOPO), 2, topology=TP.TOPO), F32) if dt != F32                 else ttnn.all_gather(ttnn.reduce_scatter(xx, 2, topology=TP.TOPO), 2, topology=TP.TOPO)
        g = ttnn.all_gather(x if x.dtype == BF16 else ttnn.typecast(x, BF16), 1, topology=TP.TOPO)   # [1, n, M, H]
        sh = list(g.shape)
        if os.environ.get("INK_PFL_SUMNP", "1") == "1":   # ink2 S144: the n slices / typecasts / adds as one program
            if getattr(self, "_sumnp", None) is None:   # (SumNP = ink2's SumN for any M; fp32 adds in part order:
                from ink_sumnp import SumNP              # bitwise the chain below)
                self._sumnp = SumNP(self.d.dev)
            return self._sumnp(g, n, sh[2], F32)
        acc = None
        for c_ in range(n):
            part = ttnn.typecast(ttnn.slice(g, (0, c_, 0, 0), (1, c_ + 1, sh[2], sh[3])), F32)
            acc = part if acc is None else ttnn.add(acc, part)
        return acc

    def _upsh(self, parts, dtype, layout=None):
        """S39: per-card torch tensors (each [1, ...]) -> one mesh tensor, card c holds parts[c]."""
        t = torch.cat([p_.contiguous() for p_ in parts], dim=0)
        return ttnn.from_torch(t, dtype=dtype, layout=layout or RM, device=self.d.dev,
                               mesh_mapper=ttnn.ShardTensorToMesh(self.d.dev, dim=0))

    def prime(self, M=None, Lmax=None):
        """S37: one SDPA per (local / global) key-length bucket of a full chunk of M rows, for every chunk start below
        Lmax (INK_L): the kernels a long prompt will need get compiled now (JIT-cached across processes)."""
        if not SDPA_PF:
            return 0
        d, NH, NKV, HD = self.d, self.NH, self.NKV, W.HD
        M = M or int(os.environ.get("INK_PF_CHUNK", "512"))
        Lmax = Lmax or L
        qq = int(os.environ.get("INK_PF_SPAN_Q", "128"))
        kp = int(os.environ.get("INK_PF_KPAD", "128"))
        budget = float(os.environ.get("INK_PF_ATT_MB", "128")) * 1e6   # S123: 64 -> 128 MB (chunk 2048: fewer, larger row blocks)
        shapes = set()
        # ink2 S150: visits FPA handles never run ttnn SDPA: no prime for them (at 128k: 65 SDPA programs, 390 ELFs unused)
        fpa_l = FPA and M >= FPA_MIN
        fpa_g = FPAG and M >= FPA_MIN and ("FPA_EXA" in os.environ.get("INK_FPA_DEFS", "")
                                           or (M // 32) * self.NKV >= 2 * self.grid[0] * self.grid[1])
        for p0 in range(0, Lmax - M - 32 + 1, M):
            for loc in (True, False):
                if (loc and fpa_l) or (not loc and fpa_g):
                    continue
                A = min(-(-min(p0, W.WIN) // qq) * qq, W.WIN) if loc else -(-p0 // qq) * qq
                if not loc and A > Lmax - 32:
                    continue
                St = -(-(A + 32 + M) // kp) * kp
                mb = M
                while mb > 32 and mb * NH * St * 2 > budget:
                    mb //= 2
                shapes.add((St, mb))
        t0 = time.time()
        kch = int(os.environ.get("INK_PF_KCH", "128"))
        for St, mb in sorted(shapes):
            qb = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NH, mb, HD]), BF16, TILE, d.dev, DRAM)
            kv = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NKV, St, HD]), BF16, TILE, d.dev, DRAM)
            bias = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NH, mb, St]), BF16, TILE, d.dev, DRAM)
            qc = next(c for c in (128, 64, 32) if mb % c == 0)
            pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=self.grid, q_chunk_size=qc, k_chunk_size=kch,
                                        exp_approx_mode=False)
            o = ttnn.transformer.scaled_dot_product_attention(qb, kv, kv, is_causal=False, attn_mask=bias, scale=HD ** -0.5,
                                                             program_config=pc, compute_kernel_config=self.sdpa_cfg)
            for t in (qb, kv, bias, o):
                ttnn.deallocate(t)
        ttnn.synchronize_device(d.dev)
        if os.environ.get("INK_PF_PRIME_LOG", "1") == "1":
            print(f"ink2 prefill prime: {len(shapes)} SDPA shapes up to {Lmax} slots in {time.time() - t0:.1f} s", flush=True)
        return len(shapes)

    def __call__(self, ids, chunk=None, record=None, all_logits=False):
        """prefill ids from m.pos on; returns the softcapped logits of the last token (all tokens with all_logits)."""
        chunk = chunk or int(os.environ.get("INK_PF_CHUNK", "512"))
        pm = os.environ.get("INK_PF_PRIME", "1")
        if pm in ("1", "full") and not getattr(self, "_primed", False):
            self._primed = True
            self.prime(chunk)
            if pm == "full" and self.m.pos == 0:   # S37 (only with nothing prefilled yet): one dummy prompt of ~INK_L tokens: every shape-dependent program of a full-length
                # prompt is created now (in-process program cache), not during the first real long prompt
                t0 = time.time()
                p0 = self.m.pos
                n_ = (L - 64) // chunk * chunk
                self.m.reset()
                self(list(range(1000, 1000 + n_)), chunk=chunk)
                self.m.reset()
                self.m.pos = p0
                print(f"ink2 prefill prime (full): {n_} dummy tokens in {time.time() - t0:.1f} s", flush=True)
        # no device tensors survive between calls: anything allocated after the decode trace was captured can sit in
        # memory the trace writes its intermediates into on every replay (cached query matrices got overwritten)
        self._qcols, self._zblk = {}, None
        self._pdev, self._ks, self._e16 = {}, {}, None
        outs = []
        self._t0 = time.time()
        for s in range(0, len(ids), chunk):
            rec = [] if record is not None else None
            lg = self.chunk(ids[s:s + chunk], rec, all_logits)
            if os.environ.get("INK_PF_PROGRESS") == "1" and (s // chunk) % 8 == 7:
                print(f"  prefill: {s + chunk}/{len(ids)} tokens, {time.time() - self._t0:.1f}s", flush=True)
            outs.append(lg)
            if record is not None:
                record.append(rec)
        self._qcols, self._zblk, self.idx, self._shm = {}, None, None, None
        self._pdev, self._ks, self._e16 = {}, {}, None
        self._rc, self._keep, self._stk, self._rf = {}, [], {}, {}
        m = self.m
        from ink_tt import TAUDEV
        if m.trace is not None and m.pos + 1 > W.LS_FLOOR and not TAUDEV:
            print(f"  prefill: pos {m.pos} is past the traced decode range (log scaling from {W.LS_FLOOR}): no re-capture, "
                  f"the decode trace is not usable for this prompt", flush=True)
        elif m.trace is not None and os.environ.get("INK_PF_RECAP", "1") == "1"                 and self.d.dev.num_program_cache_entries() != getattr(m, "_cap_entries", None):
            t = time.time()
            m.recapture()                                   # new programs (cached buffers) since the capture: see recapture()
            self.recaptures = getattr(self, "recaptures", 0) + 1
            if os.environ.get("INK_PF_VERBOSE") == "1":
                print(f"  prefill: decode trace re-captured ({time.time()-t:.1f}s)", flush=True)
        if all_logits:
            return torch.cat(outs, 0)
        return outs[-1]
