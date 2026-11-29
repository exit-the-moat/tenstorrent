"""bsfp4 S34: prefill band gather of the attention bias (kernels/bgk_dm.cpp): replaces
    bias = ttnn.permute(ttnn.reshape(ttnn.embedding(idx, tblT, layout=TILE), (1, mb, Wb, NH)), (0, 3, 1, 2))
with one data-movement program. idx: uint32 [mb, Wb] RM (rows m*TBL + t), tblP: [1, 1, M, TBL*NH] bf16 RM in L1 (one
page per token: ttnn.reshape of ink_prefill's tblT [M*TBL, NH]). Returns [1, NH, mb, Wb] bf16 TILE (DRAM)."""
import os
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class BandGather:
    def __init__(self, mesh):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])

    def __call__(self, idx, tblP, NH, TBL, mb, Wb, out_mc=None):
        assert mb % 32 == 0 and Wb % 32 == 0
        MT, WT = mb // 32, Wb // 32
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NH, mb, Wb]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                             out_mc or ttnn.DRAM_MEMORY_CONFIG)
        aln = 16 if tblP.memory_config().buffer_type == ttnn.BufferType.L1 else 64   # S36: DRAM tables need 64-B aligned reads
        slot = (NH * 2 + aln + aln - 1) // aln * aln if (NH * 2) % aln else NH * 2   # per-key staging (aligned rows need no slack)
        jobs, nc = MT * WT, len(self.cores)
        per, ex = divmod(jobs, nc)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rt = ttnn.RuntimeArgs()
        j0 = 0
        for i, c in enumerate(self.cores):
            nj = per + (1 if i < ex else 0)
            rt[c.x][c.y] = [idx.buffer_address(), tblP.buffer_address(), out.buffer_address(), j0, nj, MT, WT, aln, slot]
            j0 += nj
        ct = [NH, TBL] + acc(idx, tblP, out)
        kd = lambda role, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/bgk_dm.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=[role] + ct, runtime_args=rt, config=cfg)
        cb = lambda i, size: ttnn.CBDescriptor(total_size=size, core_ranges=self.crs, format_descriptors=[  # noqa: E731
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=size)])
        sz = [8192, 32 * 32 * slot + 64, NH * 2048]   # idx block + row pointers, staging with alignment slack, tiles
        cbs = [cb(i, sz[i % 3]) for i in range(6)]
        ttnn.generic_op([idx, tblP, out], ttnn.ProgramDescriptor(
            kernels=[kd(0, ttnn.ReaderConfigDescriptor()), kd(1, ttnn.WriterConfigDescriptor())], semaphores=[], cbs=cbs))
        return out
