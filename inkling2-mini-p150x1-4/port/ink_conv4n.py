"""ink2: Conv4 that also takes x as NX gathered partial rows [1,NX,1,C] (the TP all-gather output) and sums them in fp32
before the conv (kernels/conv4n_reader.cpp, conv4n_compute.cpp; writer = conv4_writer). NX = 1 -> the plain Conv4.
With INK_TP_RED=agcf the TP reduce is just the all-gather; this conv (every TP reduce feeds a conv step) finishes it."""
import ttnn
from ink_conv4 import Conv4, KDIR


class Conv4N(Conv4):
    def __call__(self, x, hist, taps, out=None, x_page0=0, out_dtype=ttnn.float32):
        if getattr(x, "_xc_pending", False):
            x = x.resolve()
        NX = x.shape[1]
        if NX == 1:
            return super().__call__(x, hist, taps, out=out, x_page0=x_page0, out_dtype=out_dtype)
        C = hist[0].shape[-1]
        nt = C // 32
        XHT = x.shape[-1] // 32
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
        cbs = [cb(0, per * NX, ttnn.float32 if x32 else ttnn.bfloat16, 4096 if x32 else 2048)]
        cbs += [cb(i, per, ttnn.float32, 4096) for i in range(1, 8)]
        o32 = out_dtype == ttnn.float32
        cbs += [cb(16, per, out_dtype, 4096 if o32 else 2048), cb(17, per, ttnn.float32, 4096), cb(18, 1, ttnn.float32, 256 * per)]
        kernels = [
            kd("conv4n_reader.cpp", [int(x32), NX, XHT] + acc(x, h1, h2, h3, t0, t1, t2, t3), rr, ttnn.ReaderConfigDescriptor()),
            kd("conv4_writer.cpp", [4096 if o32 else 2048] + acc(out, h1, h2, h3), rw, ttnn.WriterConfigDescriptor()),
            kd("conv4n_compute.cpp", [NX], rc, cc),
        ]
        ttnn.generic_op([x, h1, h2, h3, t0, t1, t2, t3, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out

    def res(self, x, hist, taps, res=None, rnd=True, out_dtype=ttnn.float32):
        if getattr(x, "_xc_pending", False):   # ink2 INK_FUSE_XC: exchange + this conv as one program per card
            return x.launch(self, hist, taps, res, rnd, out_dtype)
        NX = x.shape[1]
        if NX == 1:
            return Conv4.res(self, x, hist, taps, res=res, rnd=rnd, out_dtype=out_dtype)
        k_, c_, ios, sems, out = self.res_build(x, hist, taps, res, rnd, out_dtype)
        ttnn.generic_op(ios, ttnn.ProgramDescriptor(kernels=k_, semaphores=sems, cbs=c_))
        return out

    def res_build(self, x, hist, taps, res=None, rnd=True, out_dtype=ttnn.float32, cores=None, wait=None, signal=None, out=None,
                  rb=None, out_t=None):
        """rb = (receive buffer, N, NP, PB, me): INK_XC_RB, x = this card's own partial row [1,1,1,H]; the peers' rows come
        from the AGX receive buffer (needs wait)."""
        """launch() part (ink2): cores = core pool, wait = (semaphore id, count) before the gathered rows are read.
        NX = 1 (or signal / out given): Conv4.res_build (the 1-card program, used by FUSE_CRA)."""
        NX = x.shape[1] if rb is None else rb[1]
        if (NX == 1 and rb is None) or out is not None:
            return Conv4.res_build(self, x, hist, taps, res=res, rnd=rnd, out_dtype=out_dtype, cores=cores, wait=wait,
                                   signal=signal, out=out)
        XHT = x.shape[-1] // 32
        """conv4 + the layer residual update in one program: out = (bf16-rounded if rnd) conv(x) (+ res), in out_dtype.
        res: [1,1,1,C] bf16 or fp32 row or None."""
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
            nc, per, cores, crs = self._cores(nt)
        self.res_ncores = nc
        sig = []
        if signal is not None:
            nn_ = [self.mesh.worker_core_from_logical_core(c_) for c_ in signal[1]]
            sig = [signal[0], len(nn_)] + [v for n_ in nn_ for v in (n_.x, n_.y)]
        x32 = x.dtype == ttnn.float32
        o32 = out_dtype == ttnn.float32
        R = 0 if res is None else (2 if res.dtype == ttnn.float32 else 1)
        rr_t = res if res is not None else x
        out = out_t if out_t is not None else ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, C]), out_dtype, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        h1, h2, h3 = hist
        t0, t1, t2, t3 = taps
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i * per, per] + [t.buffer_address() for t in (x, h1, h2, h3, t0, t1, t2, t3)] + [0, rr_t.buffer_address()] + \
                (list(wait) if wait else []) + ([rb[0].buffer_address(), rb[4]] if rb is not None else [])
            rw[c.x][c.y] = [i * per, per] + [t.buffer_address() for t in (out, h1, h2, h3)] + sig
            rc[c.x][c.y] = [per]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg, defines=(([("CRN_RB", "1"), ("CRN_NP", str(rb[2])), ("CRN_PB", str(rb[3]))] if rb is not None else [("CRN_WAIT", "1")])
                                                         if (wait and src == "conv4rn_reader.cpp") else []))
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
        cbs = [cb(0, per * NX, ttnn.float32 if x32 else ttnn.bfloat16, 4096 if x32 else 2048)]
        cbs += [cb(i, per, ttnn.float32, 4096) for i in range(1, 8)]
        if R:
            cbs += [cb(8, per, ttnn.float32 if R == 2 else ttnn.bfloat16, 4096 if R == 2 else 2048)]
        cbs += [cb(9, 1, ttnn.bfloat16, 2048)]
        cbs += [cb(16, per, out_dtype, 4096 if o32 else 2048), cb(17, per, ttnn.float32, 4096), cb(18, 1, ttnn.float32, 256 * per)]
        kernels = [
            kd("conv4rn_reader.cpp", [int(x32), NX, XHT] + acc(x, h1, h2, h3, t0, t1, t2, t3) + [R] + acc(rr_t) + (acc(rb[0]) if rb is not None else []), rr, ttnn.ReaderConfigDescriptor()),
            kd("conv4r_writer.cpp" if signal is not None else "conv4_writer.cpp", [4096 if o32 else 2048] + acc(out, h1, h2, h3), rw, ttnn.WriterConfigDescriptor()),
            kd("conv4rn_compute.cpp", [R, int(rnd), NX], rc, cc),
        ]
        ios = [x, h1, h2, h3, t0, t1, t2, t3, out] + ([res] if res is not None and all(res is not t for t in (x, h1, h2, h3)) else []) + \
            ([rb[0]] if rb is not None else [])
        sems = [ttnn.SemaphoreDescriptor(id=wait[0], core_ranges=crs, initial_value=0)] if wait else []
        return kernels, cbs, ios, sems, out

