"""ink2: loop-controller merge in one program (kernels/cmerge_*.cpp, writer = comb8_writer): out = (x - tanh(f) x) +
tanh(g) m with fg = h @ [F | G] (one matmul with the concatenated forget/gain weights). x, m: [1,1,1,H] fp32;
fg: [1,1,1,2H] fp32 -> out [1,1,1,H] fp32. Replaces 2 tanh + 2 addcmul (and one of the two matmuls)."""
import os
import ttnn
import os as _os
from ink_crs import rect_crs
RECT = _os.environ.get("INK_RECT", "1") == "1"

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class CMerge:
    def __init__(self, mesh, max_cores=12):
        self.mesh, self.max_cores = mesh, max_cores
        self.g = mesh.compute_with_storage_grid_size()

    def __call__(self, fg, x, m):
        H = x.shape[-1]
        HT = H // 32
        nc = min(self.max_cores, HT)
        while HT % nc:
            nc -= 1
        per = HT // nc
        cores = [ttnn.CoreCoord(i % self.g.x, i // self.g.x) for i in range(nc)]
        crs = (rect_crs(cores) if RECT else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]))
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i * per, per, fg.buffer_address(), x.buffer_address(), m.buffer_address()]
            rw[c.x][c.y] = [i * per, per, out.buffer_address()]
            rc[c.x][c.y] = [per]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in range(4):
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        cbs = [cb(i, 2, ttnn.float32, 4096) for i in range(4)] + [cb(16, 2, ttnn.float32, 4096)]
        kernels = [
            kd("cmerge_reader.cpp", [HT] + acc(fg, x, m), rr, ttnn.ReaderConfigDescriptor()),
            kd("comb8_writer.cpp", [4096] + acc(out), rw, ttnn.WriterConfigDescriptor()),
            kd("cmerge_compute.cpp", [], rc, cc),
        ]
        ttnn.generic_op([fg, x, m, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out
