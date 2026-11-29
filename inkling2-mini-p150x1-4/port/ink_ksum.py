"""bsfp4 KSUM: the k-sum of the PFG down scatter (ink_pfg.combine_k) as one program (kernels/ksum_*.cpp), bitwise equal."""
import os
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class KSum:
    def __init__(self, dev):
        self.dev = dev
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]

    def __call__(self, ob, M, K, H):
        from ink_crs import rect_crs
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        MT, HT = M // 32, H // 32
        y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), ttnn.float32, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG)
        NJ = MT * HT
        nc = min(NJ, len(self.cores))
        cores = self.cores[:nc]
        crs = rect_crs(cores)
        per, ex = divmod(NJ, nc)
        rr, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        t0 = 0
        for i, c in enumerate(cores):
            n_ = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [n_, t0, ob.buffer_address(), y.buffer_address()]
            rc[c.x][c.y] = [n_]
            t0 += n_
        ct = [K, MT, HT] + acc(ob, y)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=cta, runtime_args=rt, config=cfg)
        ks = [kd("ksum_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()), kd("ksum_dm.cpp", [1] + ct, rr, ttnn.WriterConfigDescriptor()),
              kd("ksum_compute.cpp", [K], rc, cc)]
        cb = lambda i, n: ttnn.CBDescriptor(total_size=4096 * n, core_ranges=crs, format_descriptors=[  # noqa: E731
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=4096)])
        ttnn.generic_op([ob, y], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=[cb(0, 2 * K), cb(16, 2)]))
        return y
