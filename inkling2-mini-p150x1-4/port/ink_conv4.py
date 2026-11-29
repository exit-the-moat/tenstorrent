"""ink2: fused one-token 4-tap causal short conv (kernels/conv4_*.cpp), new kernel (no library ancestor; the closest
library pattern is the conv window of gdn_decode/qwen38). One program replaces typecast + mul + 3 addcmul + 3 state
copies: out = x*T3 + h1*T2 + h2*T1 + h3*T0 (fp32, taps pre-scaled by the caller), then h3 <- h2, h2 <- h1, h1 <- x.

x: [1,1,1,C] bf16 or fp32 TILE (interleaved); h1..h3, T0..T3: [1,1,1,C] fp32 TILE; out: [1,1,1,C] fp32 TILE.
"""
import os
import ttnn
import os as _os
from ink_crs import rect_crs
RECT = _os.environ.get("INK_RECT", "1") == "1"

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class Conv4:
    def __init__(self, mesh, max_cores=24):
        self.mesh, self.max_cores = mesh, max_cores
        self.g = mesh.compute_with_storage_grid_size()
        self._cfg = {}

    def _cores(self, nt, max_cores=None):
        nc = min(nt, max_cores or self.max_cores)
        while nt % nc:
            nc -= 1
        cores = [ttnn.CoreCoord(i % self.g.x, i // self.g.x) for i in range(nc)]
        return nc, nt // nc, cores, (rect_crs(cores) if RECT else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]))

    def __call__(self, x, hist, taps, out=None, x_page0=0, out_dtype=ttnn.float32):
        C = hist[0].shape[-1]
        nt = C // 32
        nc, per, cores, crs = self._cores(nt)
        x32 = x.dtype == ttnn.float32
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, C]), out_dtype, ttnn.TILE_LAYOUT, self.mesh,
                                                 ttnn.DRAM_MEMORY_CONFIG)
        h1, h2, h3 = hist
        t0, t1, t2, t3 = taps
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i * per, per] + [t.buffer_address() for t in (x, h1, h2, h3, t0, t1, t2, t3)] + [x_page0]
            rw[c.x][c.y] = [i * per, per] + [t.buffer_address() for t in (out, h1, h2, h3)]
            rc[c.x][c.y] = [per]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in range(1, 8):
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if x32:
            utd[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [cb(0, per, ttnn.float32 if x32 else ttnn.bfloat16, 4096 if x32 else 2048)]
        cbs += [cb(i, per, ttnn.float32, 4096) for i in range(1, 8)]
        o32 = out_dtype == ttnn.float32
        cbs += [cb(16, per, out_dtype, 4096 if o32 else 2048), cb(17, per, ttnn.float32, 4096), cb(18, 1, ttnn.float32, 256 * per)]
        kernels = [
            kd("conv4_reader.cpp", [int(x32)] + acc(x, h1, h2, h3, t0, t1, t2, t3), rr, ttnn.ReaderConfigDescriptor()),
            kd("conv4_writer.cpp", [4096 if o32 else 2048] + acc(out, h1, h2, h3), rw, ttnn.WriterConfigDescriptor()),
            kd("conv4_compute.cpp", [], rc, cc),
        ]
        ttnn.generic_op([x, h1, h2, h3, t0, t1, t2, t3, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out

    def pair(self, x, jobs, out_dtype=ttnn.bfloat16):
        """two (or more) conv steps on slices of the same row x in ONE program: jobs = [(hist, taps, x_page0)], same C;
        each job on its own cores (one kernel descriptor over all cores, per-core runtime args)."""
        C = jobs[0][0][0].shape[-1]
        nt = C // 32
        nj = len(jobs)
        nc = min(nt, self.max_cores // nj)
        while nt % nc:
            nc -= 1
        per = nt // nc
        cores = [ttnn.CoreCoord(i % self.g.x, i // self.g.x) for i in range(nc * nj)]
        crs = (rect_crs(cores) if RECT else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]))
        x32 = x.dtype == ttnn.float32
        o32 = out_dtype == ttnn.float32
        outs = [ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, C]), out_dtype, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
                for _ in jobs]
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for j, (hist, taps, xp0) in enumerate(jobs):
            for i in range(nc):
                c = cores[j * nc + i]
                rr[c.x][c.y] = [i * per, per] + [t.buffer_address() for t in (x,) + tuple(hist) + tuple(taps)] + [xp0]
                rw[c.x][c.y] = [i * per, per] + [t.buffer_address() for t in (outs[j],) + tuple(hist)]
                rc[c.x][c.y] = [per]
        h1, h2, h3 = jobs[0][0]
        t0, t1, t2, t3 = jobs[0][1]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in range(1, 8):
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if x32:
            utd[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [cb(0, per, ttnn.float32 if x32 else ttnn.bfloat16, 4096 if x32 else 2048)]
        cbs += [cb(i, per, ttnn.float32, 4096) for i in range(1, 8)]
        cbs += [cb(16, per, out_dtype, 4096 if o32 else 2048), cb(17, per, ttnn.float32, 4096), cb(18, 1, ttnn.float32, 256 * per)]
        kernels = [
            kd("conv4_reader.cpp", [int(x32)] + acc(x, h1, h2, h3, t0, t1, t2, t3), rr, ttnn.ReaderConfigDescriptor()),
            kd("conv4_writer.cpp", [4096 if o32 else 2048] + acc(outs[0], h1, h2, h3), rw, ttnn.WriterConfigDescriptor()),
            kd("conv4_compute.cpp", [], rc, cc),
        ]
        ios = [x]
        for hist, taps, _ in jobs:
            ios += list(hist) + list(taps)
        ios += outs
        ttnn.generic_op(ios, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return outs

    def dyn(self, x, hist, sw, dsmall, out_dtype=ttnn.bfloat16, x_page0=0, d_page0=0, x_row=0, d_page=0):
        k, c, ios, out = self.dyn_build(x, hist, sw, dsmall, out_dtype, x_page0, d_page0, x_row, d_page)
        ttnn.generic_op(ios, ttnn.ProgramDescriptor(kernels=k, semaphores=[], cbs=c))
        return out

    def dyn_build(self, x, hist, sw, dsmall, out_dtype=ttnn.bfloat16, x_page0=0, d_page0=0, x_row=0, d_page=0, cores=None):
        # ink2: cores = core pool (launch() co-scheduling); default: the first INK_CONV4D_CORES cores
        # ink2: x / dsmall may be slices of one merged projection row (x from page x_page0, dsmall at page d_page0, a
        # multiple of the DRAM bank count: same bank, base + d_page0 / banks pages)
        nbk = self.mesh.dram_grid_size().x
        assert d_page0 % nbk == 0
        """Inkling global k / v sconv step: out = (sum_lag seq[lag] * (sw[lag] + d[head, lag]) + x) / 3, seq = [x, h1, h2,
        h3], sw = 4 static rows by lag (fp32 [1,1,1,C]), dsmall = x @ wproj [1,1,1,32] bf16 (column head*4 + lag; the
        expansion to channels happens in the reader). History shift as conv4."""
        C = hist[0].shape[-1]
        nt = C // 32
        if cores is not None:
            from ink_crs import rect_crs
            nc = min(nt, len(cores))
            while nt % nc:
                nc -= 1
            per, cores = nt // nc, cores[:nc]
            crs = rect_crs(cores)
        else:
            nc, per, cores, crs = self._cores(nt, int(os.environ.get("INK_CONV4D_CORES", "32")))   # S10a: 1 tile per core
        x32 = x.dtype == ttnn.float32
        o32 = out_dtype == ttnn.float32
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, C]), out_dtype, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        h1, h2, h3 = hist
        t0, t1, t2, t3 = sw[3], sw[2], sw[1], sw[0]                  # tap k convention: t3 weights the current token
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i * per, per] + [t.buffer_address() for t in (x, h1, h2, h3, t0, t1, t2, t3)] + [x_page0, dsmall.buffer_address() + (d_page0 // nbk) * 2048, x_row, d_page]
            rw[c.x][c.y] = [i * per, per] + [t.buffer_address() for t in (out, h1, h2, h3)]
            rc[c.x][c.y] = [per]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in list(range(1, 12)):
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if x32:
            utd[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [cb(0, per, ttnn.float32 if x32 else ttnn.bfloat16, 4096 if x32 else 2048)]
        cbs += [cb(i, per, ttnn.float32, 4096) for i in range(1, 12)]
        cbs += [cb(12, 1, ttnn.bfloat16, 128)]
        cbs += [cb(16, per, out_dtype, 4096 if o32 else 2048), cb(17, per, ttnn.float32, 4096), cb(18, 1, ttnn.float32, 256 * per)]
        kernels = [
            kd("conv4d_reader.cpp", [int(x32)] + acc(x, h1, h2, h3, t0, t1, t2, t3, dsmall), rr, ttnn.ReaderConfigDescriptor()),
            kd("conv4_writer.cpp", [4096 if o32 else 2048] + acc(out, h1, h2, h3), rw, ttnn.WriterConfigDescriptor()),
            kd("conv4d_compute.cpp", [], rc, cc),
        ]
        return kernels, cbs, [x, h1, h2, h3, t0, t1, t2, t3, dsmall, out], out

    def res(self, x, hist, taps, res=None, rnd=True, out_dtype=ttnn.float32, cores=None):
        """conv4 + the layer residual update in one program: out = (bf16-rounded if rnd) conv(x) (+ res), in out_dtype.
        res: [1,1,1,C] bf16 or fp32 row or None."""
        from ink_hnorm import launch
        k, c, ios, sems, out = self.res_build(x, hist, taps, res, rnd, out_dtype, cores=cores)
        launch([(k, c, ios, sems)])
        return out

    def res_build(self, x, hist, taps, res=None, rnd=True, out_dtype=ttnn.float32, cores=None, wait=None, signal=None, out=None):
        """launch() part of res(): cores = core pool, wait = (semaphore id, count) before reading x, signal = (semaphore id,
        [CoreCoord]) bumped by every core after its writes (a consumer waits for self.res_ncores)."""
        from ink_crs import rect_crs
        C = hist[0].shape[-1]
        nt = C // 32
        if cores is not None:
            nc = min(nt, len(cores))
            while nt % nc:
                nc -= 1
            per, cores = nt // nc, cores[:nc]
            crs = rect_crs(cores)
        else:
            mc0 = self.max_cores
            self.max_cores = int(os.environ.get("CONV4R_CORES", "72"))   # ink2-small: 1 H tile per core
            try:
                nc, per, cores, crs = self._cores(nt)
            finally:
                self.max_cores = mc0
        self.res_ncores = nc
        sig = [0, 0]
        if signal is not None:
            nc_ = [self.mesh.worker_core_from_logical_core(c_) for c_ in signal[1]]
            sig = [signal[0], len(nc_)] + [v for n_ in nc_ for v in (n_.x, n_.y)]
        x32 = x.dtype == ttnn.float32
        o32 = out_dtype == ttnn.float32
        R = 0 if res is None else (2 if res.dtype == ttnn.float32 else 1)
        rr_t = res if res is not None else x
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, C]), out_dtype, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        h1, h2, h3 = hist
        t0, t1, t2, t3 = taps
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i * per, per] + [t.buffer_address() for t in (x, h1, h2, h3, t0, t1, t2, t3)] + [0, rr_t.buffer_address()] + \
                (list(wait) if wait else [0, 0])
            rw[c.x][c.y] = [i * per, per] + [t.buffer_address() for t in (out, h1, h2, h3)] + sig
            rc[c.x][c.y] = [per]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in range(1, 8):
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if x32:
            utd[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if R == 2:
            utd[8] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [cb(0, per, ttnn.float32 if x32 else ttnn.bfloat16, 4096 if x32 else 2048)]
        cbs += [cb(i, per, ttnn.float32, 4096) for i in range(1, 8)]
        if R:
            cbs += [cb(8, per, ttnn.float32 if R == 2 else ttnn.bfloat16, 4096 if R == 2 else 2048)]
        cbs += [cb(9, 1, ttnn.bfloat16, 2048)]
        cbs += [cb(16, per, out_dtype, 4096 if o32 else 2048), cb(17, per, ttnn.float32, 4096), cb(18, 1, ttnn.float32, 256 * per)]
        kernels = [
            kd("conv4r_reader.cpp", [int(x32)] + acc(x, h1, h2, h3, t0, t1, t2, t3) + [R] + acc(rr_t), rr, ttnn.ReaderConfigDescriptor()),
            kd("conv4r_writer.cpp", [4096 if o32 else 2048] + acc(out, h1, h2, h3), rw, ttnn.WriterConfigDescriptor()),
            kd("conv4r_compute.cpp", [R, int(rnd)], rc, cc),
        ]
        ios = [x, h1, h2, h3, t0, t1, t2, t3, out] + ([res] if res is not None and all(res is not t for t in (x, h1, h2, h3)) else [])
        sems = [ttnn.SemaphoreDescriptor(id=wait[0], core_ranges=crs, initial_value=0)] if wait else []
        return kernels, cbs, ios, sems, out

