"""dmo Q4_COMBFUSE: one-program routed combine + shared expert for one decode row.

Reuses the validated tt-kernels moe_decode/drama3 moe_combine_* kernels (1-row, H 2048, K <= 16):
    out[t] = sum_j v_j * down_j[t] + sigmoid(g) * shared[t]
When sh is None (Q4_SH9=1, K=9 where slot 8 is already the shared expert weighted by v[8]=sigmoid(g)):
    out[t] = sum_{j=0..K-1} v_j * down_j[t]   (COMB_NOSH: no shared read, no gate read, no sigmoid).
Inputs: d [1,K,1,H] bf16 TILE (L1), v [1,1,1,K] bf16 TILE, sh [1,1,1,H] bf16 TILE or None. Output [1,1,1,H] bf16 TILE.
"""
import os

import torch

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_comb")


class CombineFused:
    def __init__(self, mesh, H=2048, K=8, grid=(8, 8)):
        self.mesh, self.H, self.K = mesh, H, K
        assert H % 32 == 0
        self.HT = H // 32
        cx, cy = grid
        assert cx * cy <= self.HT and self.HT % (cx * cy) == 0
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cx - 1, cy - 1))])
        self.nc, self.cx = cx * cy, cx
        self.per = self.HT // self.nc
        self.g = ttnn.from_torch(torch.full((32, 32), 20.0, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                 layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG)

    def __call__(self, d, v, sh=None, out=None):
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, self.H]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                 self.mesh, ttnn.L1_MEMORY_CONFIG)
        nosh = sh is None
        rct = [self.K, self.HT]
        r_tensors = (d, v) if nosh else (d, v, sh, self.g)
        for t in r_tensors:
            rct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        wct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        rr, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i in range(self.nc):
            t0 = i * self.per
            x, y = i % self.cx, i // self.cx
            if nosh:
                rr[x][y] = [t0, self.per, d.buffer_address(), v.buffer_address()]
            else:
                rr[x][y] = [t0, self.per, d.buffer_address(), v.buffer_address(), sh.buffer_address(), self.g.buffer_address()]
            wr[x][y] = [t0, self.per, out.buffer_address()]
        defs = [("COMB_NOSH", "1")] if nosh else []
        kd = lambda src, ct, rt, cfg, d_=(): ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=ct, runtime_args=rt, config=cfg, defines=list(d_))
        kernels = [
            kd("moe_combine_reader.cpp", rct, rr, ttnn.ReaderConfigDescriptor(), defs),
            kd("moe_combine_compute.cpp", [self.K, self.per], ttnn.RuntimeArgs(), ttnn.ComputeConfigDescriptor(), defs),
            kd("moe_combine_writer.cpp", wct, wr, ttnn.WriterConfigDescriptor()),
        ]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(  # noqa: E731
            total_size=page * n, core_ranges=self.crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        bf = ttnn.bfloat16
        if nosh:
            cbs = [cb(1, self.K, bf, 2048), cb(2, self.K, bf, 2048), cb(4, 1, bf, 2048), cb(16, 1, bf, 2048)]
            io = [d, v, out]
        else:
            cbs = [cb(0, 1, bf, 2048), cb(1, self.K, bf, 2048), cb(2, self.K, bf, 2048), cb(3, 1, bf, 2048),
                   cb(4, 1, bf, 2048), cb(5, 1, bf, 2048), cb(16, 1, bf, 2048)]
            io = [d, v, sh, self.g, out]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out
