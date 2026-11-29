"""bsfp4 S54 / S59 (merged with ink2 S48 9a97768: ink2's API __call__ / row_buffer / cvalue, separate or in-place E) Conv4M, the 4-tap causal short conv for the M tokens of a speculation verify pass (kernels/conv4m_*), with
ink2's deferred commit (13.3b): every pass writes the row buffer E = [h3, h2, h1, x_0 .. x_{M-1}] (fp32, [1, 1, 32, C]
TILE, rows 0 .. M+2) and takes its own history from the previous pass's E rows (c, c+1, c+2), c = that pass's accepted
count (uint32 at cidx[0], a device value: one trace for every outcome). Row t of out is bitwise equal to the t-th of M
sequential one-token conv4 steps (out_t = x_t T3 + x_{t-1} T2 + x_{t-2} T1 + x_{t-3} T0, x_{-1..-3} = h1..h3).

x: [1, 1, M, C] bf16 or fp32 TILE; taps T0..T3: [1, 1, 1, C] fp32 TILE (as Conv4); out: [1, 1, M, C] fp32 / bf16.
Start of a sequence: E rows 0..2 = (h3, h2, h1) and c = 0 (seed())."""
import os
import torch
import ttnn
from ink_crs import rect_crs

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class Conv4M:
    def __init__(self, mesh, max_cores=24):
        self.mesh, self.max_cores = mesh, max_cores
        self.g = mesh.compute_with_storage_grid_size()

    def _cores(self, nt):
        nc = min(nt, self.max_cores)
        while nt % nc:
            nc -= 1
        cores = [ttnn.CoreCoord(i % self.g.x, i // self.g.x) for i in range(nc)]
        return nc, nt // nc, cores, rect_crs(cores)

    # ---- ink2 S48 API (9a97768): out, e_out = cv(x, ep, cdev, taps, M); e_out=None allocates a new buffer (ink2's
    # default), e_out=ep (or inplace=True) rewrites ep in place
    def row_buffer(self, hist):
        """an Ep from decode histories (h1, h2, h3 [1,1,1,C] fp32): rows 0..2 = h3, h2, h1 (use with c = 0)."""
        h1, h2, h3 = [ttnn.to_torch(h).float().reshape(-1, h.shape[-1])[:1] for h in hist]
        e = torch.zeros(32, h1.shape[-1])
        e[0], e[1], e[2] = h3[0], h2[0], h1[0]
        return ttnn.from_torch(e.reshape(1, 1, 32, -1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh)

    def cvalue(self, c):
        return ttnn.from_torch(torch.tensor([c] + [0] * 15, dtype=torch.int32).reshape(1, 1, 1, 16), dtype=ttnn.int32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh)

    def __call__(self, x, ep, cdev, taps, M, out=None, e_out=None, out_dtype=ttnn.float32, inplace=False, **kw):
        C = x.shape[-1]
        al = lambda dt: ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, C]), dt, ttnn.TILE_LAYOUT, self.mesh,  # noqa: E731
                                                        ttnn.DRAM_MEMORY_CONFIG)
        out = out or al(out_dtype)
        e_out = ep if inplace else (e_out or al(ttnn.float32))
        out = self.step(x, ep, cdev, taps, M, out=out, out_dtype=out_dtype, e_out=e_out, **kw)
        return out, e_out

    def alloc_e(self, C, mem=ttnn.L1_MEMORY_CONFIG):
        return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, C]), ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, mem)

    def seed(self, hist, mem=ttnn.L1_MEMORY_CONFIG):
        """host helper (tests / the first pass after a prefill): E with rows 0..2 = (h3, h2, h1) from [1,1,1,C] tensors."""
        h1, h2, h3 = (ttnn.to_torch(h).float().reshape(-1) for h in hist)
        e = torch.zeros(1, 1, 32, h1.numel())
        e[0, 0, 0], e[0, 0, 1], e[0, 0, 2] = h3, h2, h1
        return ttnn.from_torch(e, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=mem)

    def cidx(self, c=0):
        t = torch.zeros(1, 1, 1, 16, dtype=torch.int32)
        t[..., 0] = c
        return ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh)

    def step(self, x, E, cidx, taps, M, out=None, out_dtype=ttnn.float32, x_page0=0, res=None, rnd=True, dsmall=None, sw=None,
             e_out=None, cr=False, out_mc=None, x_row0=0, row0=None):
        assert x_row0 + M <= 16 or row0 is not None
        k, c, ios, out = self.build(x, E, cidx, taps, M, out, out_dtype, x_page0, res, rnd, dsmall, sw, e_out=e_out, cr=cr,
                                    out_mc=out_mc, x_row0=x_row0, row0=row0)
        ttnn.generic_op(ios, ttnn.ProgramDescriptor(kernels=k, semaphores=[], cbs=c))
        return out

    def build(self, x, E, cidx, taps, M, out=None, out_dtype=ttnn.float32, x_page0=0, res=None, rnd=True, dsmall=None, sw=None,
              cores=None, e_out=None, cr=False, out_mc=None, x_row0=0, row0=None):
        """row0 (ink2 S89, batched streams): the stream's first row in shared 32-row x / res / dsmall / out tensors
        (x rows from x_row0 + row0, res / dsmall rows from row0, out rows row0 .. row0+M-1 written alone)."""
        """E = this pass's input row buffer (the previous pass's); e_out = where this pass's buffer goes (None: E, in place)."""
        e_out = E if e_out is None else e_out
        """static (Conv4.__call__): taps T0..T3; res (Conv4.res, conv4r): + res rows [1,1,M,C] (bf16 / fp32), rnd = the
        bf16 rounding of the conv before the add; dyn (Conv4.dyn, conv4d): sw = the 4 static rows by lag + dsmall
        [1,1,M,32] bf16 (per-token head scalars), out = (sum_lag seq * (sw + d) + x) / 3. The compute is the one-token
        kernel of that variant, unchanged."""
        C = E.shape[-1]
        nt = C // 32
        assert M + 3 <= 16, "E rows must stay in the top faces"
        assert res is None or dsmall is None
        mode = 1 if res is not None else (2 if dsmall is not None else 0)
        if mode == 2:
            taps = [sw[3], sw[2], sw[1], sw[0]]   # tap k convention: t3 weights the current token (Conv4.dyn_build)
        if cores is not None:   # S57: a core pool (several jobs in one launch, ink_hnorm.launch)
            nc = min(nt, len(cores))
            while nt % nc:
                nc -= 1
            per, cores = nt // nc, cores[:nc]
            crs = rect_crs(cores)
        else:
            nc, per, cores, crs = self._cores(nt)
        self.ncores = nc
        x32 = x.dtype == ttnn.float32
        r32 = int(res is not None and res.dtype == ttnn.float32)
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, C]), out_dtype, ttnn.TILE_LAYOUT, self.mesh,
                                                 out_mc or ttnn.L1_MEMORY_CONFIG)
        t0, t1, t2, t3 = taps
        aux = res if mode == 1 else (dsmall if mode == 2 else x)
        o32 = out_dtype == ttnn.float32
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i * per, per] + [t.buffer_address() for t in (x, E, cidx, t0, t1, t2, t3)] + [x_page0, aux.buffer_address(), x_row0 + (row0 or 0), row0 or 0]
            rw[c.x][c.y] = [i * per, per, out.buffer_address(), e_out.buffer_address(), 0xFFFFFFFF if row0 is None else row0]
            rc[c.x][c.y] = [per]
        kd = lambda src, ct, rt, cfg, defs=(): ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg, defines=list(defs))
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64   # as the one-token variants
        for i in range(1, 12 if mode == 2 else 8):
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if x32:
            utd[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if mode == 1 and r32:
            utd[8] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [cb(0, per, ttnn.float32 if x32 else ttnn.bfloat16, 4096 if x32 else 2048)]
        cbs += [cb(i, per, ttnn.float32, 4096) for i in range(1, 8)]
        if mode == 1:
            cbs += [cb(8, per, ttnn.float32 if r32 else ttnn.bfloat16, 4096 if r32 else 2048), cb(9, 1, ttnn.bfloat16, 2048)]
        if mode == 0 and cr:
            cbs += [cb(9, 1, ttnn.bfloat16, 2048)]
        if mode == 2:
            cbs += [cb(i, per, ttnn.float32, 4096) for i in range(8, 12)] + [cb(12, 1, ttnn.bfloat16, 2048)]
        cbs += [cb(16, per, out_dtype, 4096 if o32 else 2048), cb(17, per, ttnn.float32, 4096),
                cb(19, per, ttnn.float32, 4096), cb(20, 1, ttnn.uint32, 64)]
        if mode == 0 and cr:   # S66: conv4r without a residual (Conv4.res(res=None, rnd)): the bf16-rounded conv, out_dtype
            comp = kd("conv4r_compute.cpp", [0, int(rnd)], rc, cc, [("C4R_NOROWS", "1")])
        elif mode == 0:
            comp = kd("conv4_compute.cpp", [], rc, cc)
        elif mode == 1:
            comp = kd("conv4r_compute.cpp", [1 if not r32 else 2, int(rnd)], rc, cc, [("C4R_NOROWS", "1")])   # all rows (one-token: rows 0-3)
        else:
            comp = kd("conv4d_compute.cpp", [], rc, cc)
        kernels = [
            kd("conv4m_reader.cpp", [int(x32), M, mode, r32] + acc(x, E, cidx, t0, t1, t2, t3, aux), rr, ttnn.ReaderConfigDescriptor()),
            kd("conv4m_writer.cpp", [4096 if o32 else 2048] + acc(out, e_out), rw, ttnn.WriterConfigDescriptor(), [("CONV4M_M", str(M))]),
            comp,
        ]
        ios = [x, E, cidx, t0, t1, t2, t3, out] + ([aux] if mode else []) + ([e_out] if e_out is not E else [])
        return kernels, cbs, ios, out
