"""ink2 S137: FPA, flash prefill attention with the BiasT bias in the kernel (kernels/fpa_*.cpp).

Replaces BiasT (the [1, NH, M, keys] bias tensor in DRAM) + ttnn SDPA for a prefill chunk: per job (query tile, kv
group) one core runs the listed key tiles (masked tiles skipped) in blocks of KB with AttD's flash block; the bias of a
COMPUTED tile is sum_c diag(r_c) @ T[dv][c] + I @ T[dv][16] in the score accumulation, from the per-layer table resident
in L1 (stored transposed: one transpose init for q K^T and the bias). The raug rows are divided by the scale on the
device first (s = (q K^T + bias / scale) * scale).
Inputs: qh [1, NH, M, HD] bf16, K / V [1, NKV, St, HD] (bf16 or bf8), raug [1, M, 32, 32] bf16, cp (chunk params).
Output: [1, NH, M, HD] bf16 (the SDPA output layout)."""
import os
import struct
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
JMAX = 8


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _bf16_bits(x):
    b = _bits(x)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF


class FPA:
    def __init__(self, mesh, win, drel, kb=None):
        self.mesh, self.win, self.drel = mesh, win, drel
        self.NDV = win // 32 + 1
        self.MV = _bf16_bits(-1.0e30)
        self.KB = kb or int(os.environ.get("INK_FPA_KB", "4"))
        self.TDT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}[os.environ.get("INK_FPA_TDT", "bf8")]
        self.TPG = 2048 if self.TDT == ttnn.bfloat16 else 1088
        g = mesh.compute_with_storage_grid_size()
        self.pool = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)  # noqa: E731
        self.ones = up(torch.ones(32, 32))
        e = torch.zeros(32, 32)
        e[0] = 1.0
        self.e = up(e)
        self._tab = {}

    def table(self, key, Pf, glob=False):
        """the BiasT table (ink_biast.BiasT.table) with every tile transposed."""
        t = self._tab.get((key, glob))
        if t is None:
            P = Pf()[:self.drel, :self.win].float()
            i = torch.arange(32).reshape(32, 1)
            j = torch.arange(32).reshape(1, 32)
            T = torch.zeros(self.NDV, 17, 32, 32)
            for dv in range(self.NDV):
                d = dv * 32 + i - j
                ok = (d >= 0) & (d < self.win)
                dc = d.clamp(0, self.win - 1)
                T[dv, :16] = torch.where(ok, P[:, dc], torch.zeros(()))
                T[dv, 16] = torch.where(ok | ((d >= self.win) if glob else torch.zeros_like(ok)), torch.zeros(()),
                                        torch.full((), -1.0e30))
            T = T.transpose(-1, -2).contiguous()
            t = ttnn.from_torch(T.reshape(1, 1, -1, 32), dtype=self.TDT, layout=ttnn.TILE_LAYOUT, device=self.mesh)
            self._tab[(key, glob)] = t
        return t

    def __call__(self, qh, K, V, raug, tab, cp, A, scale, glob=0, bs=0, out=None, pool=None, nkb=None, kc=None, vc=None, split=1):
        """kc / vc (S141): the caches [1, NKV, slots, HD]; ring / band / far tiles are read from them (KVPF built only the
        sink / chunk part of K / V: nocache)."""
        """A: the ring / band length in tokens (BiasT's A); bs: the band's first slot (global); nkb: global, the band's
        key tiles (K / V = [band | far keys [0, bs)]; the far keys have bias 0)."""
        pool = pool or self.pool
        NH, M, HD = qh.shape[1], qh.shape[2], qh.shape[3]
        NKV, St = K.shape[1], K.shape[2]
        NG, DT, QT, NK = NH // NKV, HD // 32, M // 32, St // 32
        AT, MT = (A - bs) // 32, M // 32
        nkb = NK if nkb is None else nkb   # S148: needed by the runtime args below
        rs = ttnn.multiply(raug, 1.0 / scale)
        if out is None and split == 1:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NH, M, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                                 ttnn.DRAM_MEMORY_CONFIG)
        S = split   # S143: a job = (query tile, kv group, part s of S of the key list); S > 1 -> partials + combine
        jobs = [(qt, g, s_) for qt in range(QT) for g in range(NKV) for s_ in range(S)]
        if S > 1:
            Op = ttnn.allocate_tensor_on_device(ttnn.Shape([1, S * NH, M, HD]), ttnn.float32, ttnn.TILE_LAYOUT, self.mesh,
                                                ttnn.DRAM_MEMORY_CONFIG)
            lp = ttnn.allocate_tensor_on_device(ttnn.Shape([1, S * NH, M, 32]), ttnn.float32, ttnn.TILE_LAYOUT, self.mesh,
                                                ttnn.DRAM_MEMORY_CONFIG)
            mp = ttnn.allocate_tensor_on_device(ttnn.Shape([1, S * NH, M, 32]), ttnn.float32, ttnn.TILE_LAYOUT, self.mesh,
                                                ttnn.DRAM_MEMORY_CONFIG)
            wout = Op
        else:
            wout = out
        nc = min(len(pool), len(jobs), int(os.environ.get("INK_FPA_NC", "999")))
        per = -(-len(jobs) // nc)
        assert per <= JMAX, f"FPA: {len(jobs)} jobs over {nc} cores > {JMAX} per core"
        cores, lists = [], []
        for i in range(nc):
            js = jobs[i::nc]
            if os.environ.get("INK_FPA_DUP") and js:   # probe: the same job twice
                js = [js[0], js[0]]
            if js:
                cores.append(pool[i])
                lists.append(js)
        from ink_crs import rect_crs
        crs = rect_crs(cores)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        KF = K.dtype
        KPG = 1088 if KF == ttnn.bfloat8_b else 2048
        assert V.dtype == KF
        rr, rc, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, js in zip(cores, lists):
            enc = [(s_ << 20) | (qt << 8) | g for (qt, g, s_) in js] + [0] * (JMAX - len(js))
            rr[c.x][c.y] = [qh.buffer_address(), K.buffer_address(), V.buffer_address(), rs.buffer_address(),
                            tab.buffer_address(), cp.buffer_address(), self.ones.buffer_address(), self.e.buffer_address(),
                            len(js), (kc or K).buffer_address(), (vc or V).buffer_address()] + enc + [AT, NK, bs // 32, nkb, bs // 32]
            rc[c.x][c.y] = [len(js)]
            rw[c.x][c.y] = [wout.buffer_address(), len(js)] + enc + ([lp.buffer_address(), mp.buffer_address()] if S > 1 else
                                                                      [wout.buffer_address(), wout.buffer_address()])
        csrc = int(kc is not None)
        cst = (kc.shape[2] // 32) if kc is not None else 0   # S148b: unused without kc (NK here made a compile per chunk)
        ctr = [0, MT, self.win, self.NDV, 0, NG, self.MV, 0, self.TPG, int(glob), 0, DT, self.KB, KPG, QT, 0,
               csrc, cst, 0, S] + acc(qh, K, V, rs, tab, cp, self.ones, kc or K)   # S148: AT / NK / BS0 / NKB / CO at runtime
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("INK_FPA_FID", "HiFi4")), fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in (18, 21, 22, 23, 24, 25):   # sc, mb, mbo, al, l, oa: fp32 copy_tile reads
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg,
            defines=[(d_, "1") for d_ in os.environ.get("INK_FPA_DEFS", "").split("+") if d_])
        kernels = [kd("fpa_reader.cpp", ctr, rr, ttnn.ReaderConfigDescriptor()),
                   kd("fpa_compute.cpp", [NG, DT, self.KB, _bits(scale), self.NDV, S], rc, cc),
                   kd("fpa_writer.cpp", [NG, DT, QT, S, NH] + acc(wout), rw, ttnn.WriterConfigDescriptor())]
        B, F, U, KB = ttnn.bfloat16, ttnn.float32, ttnn.uint32, self.KB
        PGS = {B: 2048, F: 4096, ttnn.bfloat8_b: 1088}
        spec = {0: (NG * DT, B), 1: (2 * KB * DT, KF), 2: (2 * KB * DT, KF), 3: (2 * KB * 17, self.TDT), 4: (NG * 17, B),
                5: (NG, B), 6: (2, B), 8: (1, B), 9: (1, B), 10: (32, B), 16: (DT, F if S > 1 else B), 17: (KB, B), 18: (KB, F),
                19: (KB, B), 20: (1, F), 21: (1, F), 22: (NG, F), 23: (1, F), 24: (NG, F), 25: (NG * DT, F)}
        cbs = [ttnn.CBDescriptor(total_size=PGS[f] * n, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=PGS[f])]) for i, (n, f) in spec.items()]
        mpg = 4096
        while mpg < 4 * (NK + 2):   # S148: power-of-two buckets (fewer program-cache entries)
            mpg *= 2   # the meta page: one entry per key tile (globals grow with p0)
        for i, sz in ((7, mpg), (11, 64)):   # meta page, chunk params
            cbs.append(ttnn.CBDescriptor(total_size=sz, core_ranges=crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=U, page_size=sz)]))
        ttnn.generic_op([qh, K, V, rs, tab, cp, self.ones, self.e, wout] + ([kc, vc] if kc is not None else []) +
                        ([lp, mp] if S > 1 else []),
                        ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        ttnn.deallocate(rs)
        if S > 1:   # S143: out = sum_s w_s O_s / sum_s w_s l_s, w_s = exp(m_s - max_s m_s) (m, l: column 0 of their tiles)
            sl = lambda t, s_, w: ttnn.slice(t, (0, s_ * NH, 0, 0), (1, (s_ + 1) * NH, M, w))  # noqa: E731
            ms = [sl(mp, s_, 1) for s_ in range(S)]
            mx = ms[0]
            for t_ in ms[1:]:
                mx = ttnn.maximum(mx, t_)
            num = den = None
            for s_ in range(S):
                w = ttnn.exp(ttnn.subtract(ms[s_], mx))
                o_ = ttnn.multiply(sl(Op, s_, HD), w)
                l_ = ttnn.multiply(sl(lp, s_, 1), w)
                num = o_ if num is None else ttnn.add(num, o_)
                den = l_ if den is None else ttnn.add(den, l_)
            res = ttnn.multiply(num, ttnn.reciprocal(den))
            o2 = ttnn.typecast(res, ttnn.bfloat16)
            for t_ in (Op, lp, mp):
                ttnn.deallocate(t_)
            if out is not None and out is not o2:
                ttnn.copy(o2, out)
                return out
            return o2
        return out
