"""bsfp4 K1b: o [1, NH, M, HD] -> [1, 1, M, NH * HD] as one tile-move program (kernels/tperm_dm.cpp), replacing
ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), ...) after the SDPA (att_oreshape). Bitwise equal (values are not touched)."""
import os
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class TPerm:
    def __init__(self, dev):
        self.dev = dev
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]

    def __call__(self, o):
        from ink_crs import rect_crs
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        NH, M, HD = int(o.padded_shape[1]), int(o.padded_shape[2]), int(o.padded_shape[3])
        MT, CT = M // 32, HD // 32
        PB = 2048 if o.dtype == ttnn.bfloat16 else 4096
        y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, NH * HD]), o.dtype, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG)
        NJ = MT * NH * CT
        nc = min(NJ, len(self.cores))
        cores = self.cores[:nc]
        crs = rect_crs(cores)
        per, ex = divmod(NJ, nc)
        rr = ttnn.RuntimeArgs()
        t0 = 0
        for i, c in enumerate(cores):
            n_ = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [n_, t0, o.buffer_address(), y.buffer_address()]
            t0 += n_
        ct = [MT, CT, NH, PB] + acc(o, y)
        kd = lambda role, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/tperm_dm.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=[role] + ct, runtime_args=rr, config=cfg)
        cb = ttnn.CBDescriptor(total_size=PB * 4, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=o.dtype, page_size=PB)])
        ttnn.generic_op([o, y], ttnn.ProgramDescriptor(kernels=[kd(0, ttnn.ReaderConfigDescriptor()), kd(1, ttnn.WriterConfigDescriptor())],
                                                       semaphores=[], cbs=[cb]))
        return y
