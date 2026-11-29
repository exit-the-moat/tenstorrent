"""ink2: DraftMS = the DSpark drafter for S slots in ONE pass (Phase C tick, 16.9b / 16.9c), from dst_batch.py:
- per slot (its own context caches, packed inputs, f_rnn): the packed-input views (_unpack) and f_rnn (_frnn);
- the 3 dense layers' projections / MLP and the LM head over all S x 8 rows; attention per slot on its caches;
- the Markov chain of all slots as rows of one chain (MkHeadR, kernels/mkhr_dm.cpp): one amax page per step, words
  2 s / 2 s + 1 = key / token of slot s.
Every slot's drafts equal the single-slot drafter (dst_batch gate 16/16)."""
import os
import torch
import ttnn
from ink_dspark_tt import _ft, BF16, F32, TILE, RM


class MkHeadR:
    """the fused Markov head for S slot rows (kernels/mkhr_dm.cpp + lmh_compute.cpp)."""

    def __init__(self, mk, S):
        self.mk, self.S, self.KT = mk, S, 9 + S

    def __call__(self, x, base, amax, page=0):
        mk, S, KT = self.mk, self.S, self.KT
        nc = len(mk.cores)
        per, ex = divmod(mk.NT, nc)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        n0 = 0
        cn = mk.dev.worker_core_from_logical_core(mk.cores[0])
        for i, c in enumerate(mk.cores):
            nn = per + (1 if i < ex else 0)
            args = [x.buffer_address(), mk.w.buffer_address(), 0, n0, nn, amax.buffer_address(), i, cn.x, cn.y,
                    base.buffer_address(), page]
            rr[c.x][c.y] = args
            rw[c.x][c.y] = args
            rc[c.x][c.y] = [nn]
            n0 += nn
        ct = [KT, KT, mk.tb] + acc(x, mk.w, amax, base)
        dfs = [("LMH_NC", str(nc)), ("LMH_VALID", str(mk.valid)), ("LMH_OWN", "1"), ("MKR_S", str(S)), ("MKR_NT", str(mk.NT))]
        kdir = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{kdir}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=mk.crs,
            compile_time_args=cta, runtime_args=rt, config=cfg, defines=dfs)
        fid = getattr(ttnn.MathFidelity, os.environ.get("DST_MKH_FID", "HiFi4"))
        kernels = [kd("mkhr_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
                   kd("mkhr_dm.cpp", [1] + ct, rw, ttnn.WriterConfigDescriptor()),
                   kd("lmh_compute.cpp", [KT, KT], rc,
                      ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False))]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=mk.crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [cb(0, KT, ttnn.bfloat16, 2048), cb(1, 4 * KT, mk.wdt, mk.tb), cb(2, 4 * KT, mk.wdt, mk.tb),
               cb(16, per + 1, ttnn.float32, 4096), cb(3, 4, ttnn.uint32, 16 * nc)]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=mk.crs, initial_value=0)]
        ttnn.generic_op([x, mk.w, amax, base], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return amax


# bsfp4 S102b: tuned 1D multicast configs for the dense matmuls at S x 8 rows (dmm_bench2, 64 rows: wq 58 -> 24,
# wk / wv 41 -> 17, wo 67 -> 26, wd 193 -> 67 us; wg / wu stay default): (grid x, grid y, in0_block_w) per (K, N)
MMPC_TAB = {(2304, 3072): (8, 8, 8), (2304, 1024): (8, 8, 12), (3072, 2304): (11, 8, 12), (9216, 2304): (11, 10, 12)}


class DraftMS:
    def __init__(self, dr, slots, d):
        """dr: the DSparkTT (weights shared); slots: objects with .dck / .dcv / .dinp (bound by bind / unbind); d steps."""
        self.dr, self.slots, self.S, self.d = dr, slots, len(slots), d
        self.N, self.H = dr.N, dr.H
        dev = dr.dev
        S = self.S
        self.mkr = MkHeadR(dr.mkh, S)
        # bsfp4 S102: MS_DCOMPACT=1: the 7 S draft rows packed for the LM head (one exact one-hot matmul from hid) instead
        # of one 32-row tile per stream; the Markov head reads base k tiles of the packed rows (KT = 9 + ceil(7 S / 32)).
        # Drafts identical (dst gate), 1-card 8x4 drafter 11.18 -> 8.69 ms.
        self.CMP = os.environ.get("MS_DCOMPACT", "1") == "1"   # ink2: on (no hang with MS_DPAGE=1 on ep5/ink2 d50ad94, 3 runs)
        self.MMPC = os.environ.get("MS_DMMPC", "1") == "1"
        self._pcs = {}
        NB = self.N + 1
        KB = -(-self.N * S // 32)
        if self.CMP:
            self.mkr.KT = 9 + KB
            ps = torch.zeros(1, 1, 32 * KB, S * NB)
            for s in range(S):
                for i in range(self.N):
                    ps[0, 0, self.N * s + i, s * NB + 1 + i] = 1.0
            self.PSEL = _ft(ps.bfloat16(), dtype=BF16, layout=TILE, device=dev)
        self.OH = []
        for i in range(self.N):
            t = torch.zeros(1, 1, S, 32 * (KB if self.CMP else S))
            for s in range(S):
                t[0, 0, s, (self.N * s if self.CMP else 32 * s) + i] = 1.0
            self.OH.append(_ft(t.bfloat16(), dtype=BF16, layout=TILE, device=dev))
        o = torch.zeros(1, 1, S, 32)
        o[..., 0] = 1.0
        self.ONE = _ft(o.bfloat16(), dtype=BF16, layout=TILE, device=dev)
        self.amax = _ft(torch.zeros(1, 1, 8, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=RM, device=dev)

    def _mm(self, x, w, dtype=BF16):
        k, n = int(w.shape[-2]), int(w.shape[-1])
        if not self.MMPC or (k, n) not in MMPC_TAB:
            return self.dr._mm(x, w, dtype)
        mt = -(-int(x.shape[-2]) // 32)
        if (k, n, mt) not in self._pcs:
            gx, gy, bw = MMPC_TAB[(k, n)]
            pcn = -(-(n // 32) // (gx * gy))
            sw = max(v for v in (8, 4, 2, 1) if pcn % v == 0)
            self._pcs[(k, n, mt)] = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=(gx, gy), in0_block_w=bw, out_subblock_h=1, out_subblock_w=sw, out_block_h=mt,
                out_block_w=pcn, per_core_M=mt, per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=True)
        return ttnn.matmul(x, w, dtype=dtype, compute_kernel_config=self.dr.hifi, program_config=self._pcs[(k, n, mt)])

    # ---- the vocab-bound hooks (DraftMSEP splits them over the cards)
    def _base(self, h):
        return self.dr._mm(h, self.dr.head)

    def _mstep(self, x, base, i):
        return self.mkr(x, base, self.amax, page=i)

    def _bind(self, sl):
        dr = self.dr
        dr.ck, dr.cv, dr.inp = sl.dck, sl.dcv, sl.dinp

    def body(self):
        dr, S, N, H, R = self.dr, self.S, self.N, self.H, self.dr.R
        NB = N + 1
        x0s, coss, sins, mixs, toks = [], [], [], [], []
        for sl in self.slots:
            self._bind(sl)
            dr._unpack()
            dr._frnn()
            x0s.append(dr.inp["x0"]); coss.append(dr.inp["cos"]); sins.append(dr.inp["sin"])
            mixs.append(dr.mixf_dev); toks.append(dr.inp["tok"])
        cat = lambda ts, dim=2: ts[0] if len(ts) == 1 else ttnn.concat(ts, dim=dim)  # noqa: E731
        x, cos, sin = cat(x0s), cat(coss), cat(sins)
        res = None
        for i, Ld in enumerate(dr.L):
            res = ttnn.typecast(x, F32) if res is None else ttnn.add(res, ttnn.typecast(x, F32))
            h = ttnn.typecast(dr._rms(res, Ld["in_norm"]), BF16)
            q = dr._rope(dr._rms(dr._heads(self._mm(h, Ld["wq"]), dr.NH), Ld["qn"]), cos, sin)
            k = dr._rope(dr._rms(dr._heads(self._mm(h, Ld["wk"]), dr.NKV), Ld["kn"]), cos, sin)
            v = dr._heads(self._mm(h, Ld["wv"]), dr.NKV)
            os_ = []
            for s, sl in enumerate(self.slots):
                self._bind(sl)
                sl_ = lambda t: ttnn.slice(t, (0, 0, s * NB, 0), (1, t.shape[1], (s + 1) * NB, dr.HD))  # noqa: E731
                os_.append(dr._attn(i, sl_(q), sl_(k), sl_(v)))
            o = cat(os_)
            res = ttnn.add(res, ttnn.typecast(self._mm(o, Ld["wo"]), F32))
            h2 = ttnn.typecast(dr._rms(res, Ld["post_norm"]), BF16)
            gu = ttnn.typecast(ttnn.multiply(ttnn.silu(self._mm(h2, Ld["wg"], F32)), self._mm(h2, Ld["wu"], F32)), BF16)
            x = self._mm(gu, Ld["wd"])
        hid = ttnn.typecast(dr._rms(ttnn.add(res, ttnn.typecast(x, F32)), dr.norm), BF16)
        if self.CMP:
            hc = ttnn.matmul(self.PSEL, hid, dtype=BF16, compute_kernel_config=dr.hifi)   # [32 KB, H], rows 7 s + i
            base = self._base(hc)
        else:
            hs = [ttnn.pad(ttnn.slice(hid, (0, 0, s * NB + 1, 0), (1, 1, (s + 1) * NB, H)), [(0, 0), (0, 0), (0, 32 - N), (0, 0)], 0.0)
                  for s in range(S)]
            base = self._base(cat(hs))
        if dr.mkh.wdt != BF16:
            base = ttnn.typecast(base, dr.mkh.wdt)
        f = ttnn.typecast(dr._rms(cat(mixs), dr.mk_norm), BF16)                          # [1,1,S,H]
        hid7 = ttnn.slice(hc, (0, 0, 0, 0), (1, 1, N * S, H)) if self.CMP else cat([ttnn.slice(t, (0, 0, 0, 0), (1, 1, N, H)) for t in hs])
        fr = cat([ttnn.repeat(ttnn.slice(f, (0, 0, s, 0), (1, 1, s + 1, H)), ttnn.Shape([1, 1, N, 1])) for s in range(S)])
        c = ttnn.add(dr._mm(ttnn.concat([hid7, fr], dim=-1), dr.rnn_ctx_w, F32), dr.rnn_b)
        c = ttnn.permute(ttnn.reshape(c, (1, S, N, 3 * R)), (0, 2, 1, 3))
        state = ttnn.typecast(ttnn.multiply(ttnn.slice(c, (0, 0, 0, 0), (1, 1, S, R)), 0.0), BF16)
        tok = ttnn.reshape(cat([ttnn.reshape(t, (1, 1)) for t in toks], dim=1), (1, S))
        rb = lambda t: ttnn.typecast(ttnn.typecast(t, BF16), F32)  # noqa: E731
        for i in range(self.d):
            w1r = ttnn.reshape(ttnn.to_layout(ttnn.embedding(tok, dr.w1), TILE), (1, 1, S, R))
            raw = ttnn.add(dr._mm(ttnn.concat([state, w1r], dim=-1), dr.rnn_in_w, F32), ttnn.slice(c, (0, i, 0, 0), (1, i + 1, S, 3 * R)))
            gate = rb(ttnn.sigmoid(rb(ttnn.slice(raw, (0, 0, 0, 0), (1, 1, S, R)))))
            cand = rb(ttnn.tanh(rb(ttnn.slice(raw, (0, 0, 0, R), (1, 1, S, 2 * R)))))
            oo = rb(ttnn.slice(raw, (0, 0, 0, 2 * R), (1, 1, S, 3 * R)))
            t1 = rb(ttnn.multiply(gate, ttnn.typecast(state, F32)))
            t2 = rb(ttnn.multiply(rb(ttnn.rsub(gate, 1.0)), cand))
            state = ttnn.typecast(ttnn.add(t1, t2), BF16)
            lat = ttnn.typecast(ttnn.tanh(oo), BF16)
            am = self._mstep(ttnn.concat([lat, self.ONE, self.OH[i]], dim=-1), base, i)
            tok = ttnn.reshape(ttnn.slice(am, (0, 0, i, 1), (1, 1, i + 1, 2 * S), (1, 1, 1, 2)), (1, S))

    def read(self):
        """-> S lists of d drafted tokens."""
        a = ttnn.to_torch(self.amax).reshape(8, 16)
        return [[int(a[i, 2 * s + 1]) for i in range(self.d)] for s in range(self.S)]
