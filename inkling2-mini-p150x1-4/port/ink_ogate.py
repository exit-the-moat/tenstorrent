"""ink2 S146: OGate, the attention-output gate in one program (kernels/ogate_*): out [1, 1, M, NH * HD] =
bf16(o * sigmoid(g)), o = the attention output [1, NH, M, HD] (head-major: bsfp4's TPerm mapping folded in), g = the
gate columns [g0, g0 + NH * HD) of the projection output y [1, 1, M, Y] read in place (no slice). Replaces the gate
slice (q_slice), TPerm / permute (att_oreshape) and the att_gate chain bf(multiply(f32(o), sigmoid(f32(g))))."""
import os
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class OGate:
    def __init__(self, dev):
        self.dev = dev
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]

    def __call__(self, o, y, g0):
        from ink_crs import rect_crs
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        NH, M, HD = int(o.padded_shape[1]), int(o.padded_shape[2]), int(o.padded_shape[3])
        MT, CT, YT = M // 32, HD // 32, int(y.padded_shape[-1]) // 32
        assert g0 % 32 == 0 and o.dtype == ttnn.bfloat16 and y.dtype == ttnn.bfloat16
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, NH * HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev,
                                             ttnn.DRAM_MEMORY_CONFIG)
        NJ = MT * NH * CT
        nc = min(NJ, len(self.cores))
        cores = self.cores[:nc]
        crs = rect_crs(cores)
        per, ex = divmod(NJ, nc)
        rr, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        j0 = 0
        for i, c in enumerate(cores):
            n_ = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [n_, j0, o.buffer_address(), y.buffer_address(), out.buffer_address()]
            rc[c.x][c.y] = [n_]
            j0 += n_
        ct = [MT, CT, NH, YT, g0 // 32] + acc(o, y, out)
        kd = lambda src, ct_, rt, cfg, dfs=(): ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct_, runtime_args=rt, config=cfg, defines=list(dfs))
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        dfs = [("OG_NOTC", "1")] if os.environ.get("INK_OG_NOTC") == "1" else []
        kernels = [kd("ogate_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
                   kd("ogate_dm.cpp", [1] + ct, rr, ttnn.WriterConfigDescriptor()),
                   kd("ogate_compute.cpp", [], rc, cc, dfs)]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        ttnn.generic_op([o, y, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[
            cb(0, 2, ttnn.bfloat16, 2048), cb(1, 2, ttnn.bfloat16, 2048), cb(16, 2, ttnn.bfloat16, 2048)]))
        return out
