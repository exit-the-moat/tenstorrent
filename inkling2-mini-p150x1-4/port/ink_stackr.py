"""ink2: stack N one-row bf16 tensors [1,1,1,H] (interleaved, same buffer type) into [1,1,N,H] in one data-movement
program (kernels/stackr_reader.cpp + comb8_writer.cpp). Replaces untilize x N + concat + tilize (~9 us)."""
import os
import ttnn
import os as _os
from ink_crs import rect_crs
RECT = _os.environ.get("INK_RECT", "1") == "1"

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class StackR:
    def __init__(self, mesh, max_cores=12):
        self.mesh, self.max_cores = mesh, max_cores
        self.g = mesh.compute_with_storage_grid_size()

    def __call__(self, srcs):
        N, H = len(srcs), srcs[0].shape[-1]
        assert N <= 16 and all(s.dtype == ttnn.bfloat16 for s in srcs)
        HT = H // 32
        nc = min(self.max_cores, HT)
        while HT % nc:
            nc -= 1
        per = HT // nc
        cores = [ttnn.CoreCoord(i % self.g.x, i // self.g.x) for i in range(nc)]
        crs = (rect_crs(cores) if RECT else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]))
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, N, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i * per, per] + [s.buffer_address() for s in srcs]
            rw[c.x][c.y] = [i * per, per, out.buffer_address()]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        cbs = [cb(16, per, ttnn.bfloat16, 2048), cb(1, 1, ttnn.bfloat16, N * per * 128)]
        kernels = [kd("stackr_reader.cpp", [N] + acc(srcs[0]), rr, ttnn.ReaderConfigDescriptor()),
                   kd("comb8_writer.cpp", [2048] + acc(out), rw, ttnn.WriterConfigDescriptor())]
        uniq = []
        for t in list(srcs) + [out]:
            if all(t is not u for u in uniq):
                uniq.append(t)
        ttnn.generic_op(uniq, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out
