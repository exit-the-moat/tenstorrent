"""bsfp4 CTL tail: the controller output x - tanh(F) x + tanh(G) mm from FG = h @ [Fw | Gw] (one matmul) in one
program (kernels/ctltail_*.cpp; SFPU fp32 in the eager op order). x, mm, FG fp32 TILE."""
import os
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class CtlTail:
    def __init__(self, dev):
        self.dev = dev
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]

    def __call__(self, FG, x, mm):
        from ink_crs import rect_crs
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        M, H = int(x.padded_shape[-2]), int(x.padded_shape[-1])
        MT, HT = M // 32, H // 32
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), ttnn.float32, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG)
        NJ = MT * HT
        nc = min(NJ, len(self.cores))
        cores = self.cores[:nc]
        crs = rect_crs(cores)
        per, ex = divmod(NJ, nc)
        rr, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        t0 = 0
        for i, c in enumerate(cores):
            n_ = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [n_, t0, FG.buffer_address(), x.buffer_address(), mm.buffer_address(), out.buffer_address()]
            rc[c.x][c.y] = [n_]
            t0 += n_
        ct = [HT] + acc(FG, x)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=cta, runtime_args=rt, config=cfg)
        ks = [kd("ctltail_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()), kd("ctltail_dm.cpp", [1] + ct, rr, ttnn.WriterConfigDescriptor()),
              kd("ctltail_compute.cpp", [], rc, cc)]
        cb = lambda i, n: ttnn.CBDescriptor(total_size=4096 * n, core_ranges=crs, format_descriptors=[  # noqa: E731
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=4096)])
        ttnn.generic_op([FG, x, mm, out], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=[cb(0, 8), cb(16, 2)]))
        return out
