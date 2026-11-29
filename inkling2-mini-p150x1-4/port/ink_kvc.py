"""ink2 S51 (verify): local ring commit (kernels/kvc_dm.cpp). In a verify pass the block's k / v rows sit in the ring
cache's padding slots PB .. PB+M-1 (PB = 1025, in the sink tile); at the start of the next pass the c accepted rows are
copied into their ring slots (p0 + i) % WIN. c and p0 are device int32 tensors (first element)."""
import os
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class KVC:
    def __init__(self, mesh, pb=1025, win=1024):
        self.mesh, self.pb, self.win = mesh, pb, win
        g = mesh.compute_with_storage_grid_size()
        self.gx = g.x

    def __call__(self, kc, vc, cdev, pdev):
        NKV, S = kc.shape[1], kc.shape[2]
        b8 = kc.dtype == ttnn.bfloat8_b   # ink2 S136: BF8 caches
        assert vc.dtype == kc.dtype, "KVC: K and V caches in one dtype"
        assert (self.pb + 8) // 32 == self.pb // 32   # the block rows stay inside the sink tile
        cores = [ttnn.CoreCoord(i % self.gx, i // self.gx) for i in range(NKV)]
        from ink_crs import rect_crs
        crs = rect_crs(cores)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        cpg, ppg = 4 * cdev.shape[-1], 4 * pdev.shape[-1]
        for h, c in enumerate(cores):
            rr[c.x][c.y] = [h, kc.buffer_address(), cdev.buffer_address(), cpg, pdev.buffer_address(), ppg]
            rw[c.x][c.y] = [h, vc.buffer_address(), cdev.buffer_address(), cpg, pdev.buffer_address(), ppg]
        kd = lambda ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/kvc_dm.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg, defines=[("KVC_BF8", "1")] if b8 else [])
        cbs = [ttnn.CBDescriptor(total_size=4 * 2048 + 256, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=4 * 2048 + 256)]) for i in (0, 1)]
        ct = lambda cb: [cb, self.pb, self.win, S // 32] + acc(kc, cdev)  # noqa: E731
        kernels = [kd(ct(0), rr, ttnn.ReaderConfigDescriptor()), kd(ct(1), rw, ttnn.WriterConfigDescriptor())]
        ttnn.generic_op([kc, vc, cdev, pdev], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
