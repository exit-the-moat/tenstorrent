"""ink2 S105: Conv4MS, Conv4M's conv4r (the attention / MLP short conv with the residual update, or the bf16-rounded conv
without one) for S streams x R tokens in ONE program with the streams' rows in the same tile (stream-major rows s R + t
of the shared activations, kernels/conv4ms_reader.cpp / conv4ms_writer.cpp). Every stream keeps its own row buffer E_s
and accepted count cidx_s (deferred commit). The compute is the unchanged conv4r_compute (elementwise, all rows), so
every output row and E_s row is bitwise the per-stream Conv4M result. One tile per 32 channels on its own core: the
work is that of one 32-row tile instead of S tiles with R rows each."""
import os
import ttnn
from ink_conv4m import KDIR


class Conv4MS:
    def __init__(self, mesh, max_cores=None):
        self.mesh = mesh
        self.g = mesh.compute_with_storage_grid_size()
        self.max_cores = max_cores or self.g.x * self.g.y

    def build(self, x, Es, cidxs, taps, R, out, out_dtype=ttnn.float32, x_page0=0, res=None, rnd=True, cr=False,
              x_row0=0, row0=0, cores=None, whole=None):
        """Es / cidxs: per stream (S of them); out: the shared [1,1,32,C] output (rows row0 .. row0 + S R - 1 written)."""
        from ink_crs import rect_crs
        S = len(Es)
        SR = S * R
        assert SR <= 32 and R + 3 <= 16 and len(cidxs) == S
        mode = 1 if res is not None else 0
        assert mode == 1 or cr, "Conv4MS: conv4r only (res, or cr without a residual)"
        C = Es[0].shape[-1]
        nt = C // 32
        pool = cores or [ttnn.CoreCoord(i % self.g.x, i // self.g.x) for i in range(self.g.x * self.g.y)]
        nc = min(nt, len(pool), self.max_cores)
        while nt % nc:
            nc -= 1
        per, cores = nt // nc, pool[:nc]
        crs = rect_crs(cores)
        x32 = x.dtype == ttnn.float32
        r32 = int(res is not None and res.dtype == ttnn.float32)
        o32 = out_dtype == ttnn.float32
        t0, t1, t2, t3 = taps
        aux = res if mode == 1 else x
        whole = (row0 == 0 and SR == 32) if whole is None else whole
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i * per, per, x.buffer_address(), 0, 0] + [t.buffer_address() for t in (t0, t1, t2, t3)] + \
                [x_page0, aux.buffer_address(), x_row0 + row0, row0] + [e.buffer_address() for e in Es] + [ci.buffer_address() for ci in cidxs]
            rw[c.x][c.y] = [i * per, per, out.buffer_address(), 0xFFFFFFFF if whole else row0] + [e.buffer_address() for e in Es]
            rc[c.x][c.y] = [per]
        kd = lambda src, ct, rt, cfg, defs=(): ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg, defines=list(defs))
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in range(1, 8):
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
        else:
            cbs += [cb(9, 1, ttnn.bfloat16, 2048)]
        cbs += [cb(16, per, out_dtype, 4096 if o32 else 2048), cb(17, per, ttnn.float32, 4096),
                cb(19, per * S, ttnn.float32, 4096), cb(20, 1, ttnn.uint32, 64 * S)]
        comp = kd("conv4r_compute.cpp", [(1 if not r32 else 2) if mode == 1 else 0, int(rnd)], rc, cc, [("C4R_NOROWS", "1")])
        kernels = [
            kd("conv4ms_reader.cpp", [int(x32), R, mode, r32, S] + acc(x, Es[0], cidxs[0], t0, t1, t2, t3, aux), rr, ttnn.ReaderConfigDescriptor()),
            kd("conv4ms_writer.cpp", [4096 if o32 else 2048, S, SR] + acc(out, Es[0]), rw, ttnn.WriterConfigDescriptor()),
            comp,
        ]
        ios = [x, t0, t1, t2, t3, out] + list(Es) + list(cidxs) + ([aux] if mode else [])
        return kernels, cbs, ios, out
