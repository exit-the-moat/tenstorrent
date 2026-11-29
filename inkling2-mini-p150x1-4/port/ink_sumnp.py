"""ink2 S144: SumNP, ink2's SumN (tt-kernels inkling2/spec_ep) for prefill-sized M: out [1, 1, M, H] (bf16 or fp32) =
sum over s < NX of g[0, s] (g = the all-gather output [1, NX, M, H] bf16), fp32 SFPU adds in part order (= the ag16
chain: typecast, add x NX in order), one program over all cores (kernels/sumnp_*)."""
import os
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class SumNP:
    def __init__(self, dev):
        self.dev = dev
        self.g = dev.compute_with_storage_grid_size()

    def __call__(self, g, NX, M, dtype=ttnn.bfloat16, out=None):
        H = g.shape[-1]
        TT = (M // 32) * (H // 32)
        ncmax = self.g.x * self.g.y
        nc = min(TT, ncmax)
        per = -(-TT // nc)
        nc = -(-TT // per)
        cores = [ttnn.CoreCoord(i % self.g.x, i // self.g.x) for i in range(nc)]
        from ink_crs import rect_crs
        crs = rect_crs(cores)
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), dtype, ttnn.TILE_LAYOUT, self.dev,
                                                 ttnn.DRAM_MEMORY_CONFIG)
        OPG = 4096 if dtype == ttnn.float32 else 2048
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            i0, n = i * per, min(per, TT - i * per)
            rr[c.x][c.y] = [i0, n, g.buffer_address(), out.buffer_address()]
            rw[c.x][c.y] = [i0, n, g.buffer_address(), out.buffer_address()]
            rc[c.x][c.y] = [n]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        cc.unpack_to_dest_mode = utd
        ct = [NX, TT, OPG] + acc(g, out)
        kernels = [kd("sumnp_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
                   kd("sumnp_dm.cpp", [1] + ct, rw, ttnn.WriterConfigDescriptor()),
                   kd("sumnp_compute.cpp", [NX], rc, cc)]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        ttnn.generic_op([g, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[],
                                                          cbs=[cb(0, 2 * NX, ttnn.bfloat16, 2048), cb(16, 2, dtype, OPG)]))
        return out
