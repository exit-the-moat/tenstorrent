# SPDX-License-Identifier: Apache-2.0
"""1-program 110-core fused SwiGLU on interleaved [1, 1, M, 2*N] -> [1, 1, M, N]."""
from __future__ import annotations

import os
import ttnn

_KDIR = os.path.dirname(os.path.abspath(__file__))
_READER = os.path.join(_KDIR, "reader_qi21_swiglu.cpp")
_WRITER = os.path.join(_KDIR, "writer_qi21_swiglu.cpp")
_COMPUTE = os.path.join(_KDIR, "compute_qi21_swiglu.cpp")

_TILE_BYTES = {
    ttnn.bfloat16: 2048,
    ttnn.float32: 4096,
    ttnn.bfloat8_b: 1088,
}


class FusedQi21Swiglu:
    """Reusable 1-program 110-core SwiGLU over prepare_for_fused_swiglu interleaved pairs."""

    def __init__(
        self,
        device,
        fast_schraudolph: bool = True,
        fp32_dest_acc_en: bool = False,
        io_chunk: int = 4,
        chunk: int | None = None,
    ):
        self.dev = device
        self.grid = device.compute_with_storage_grid_size()
        self.fast_schraudolph = fast_schraudolph
        self.fp32_dest_acc_en = fp32_dest_acc_en
        self.chunk = chunk if chunk is not None else (2 if fp32_dest_acc_en else 4)
        self.io_chunk = io_chunk
        assert self.io_chunk % self.chunk == 0

    def __call__(self, x, out_dtype=ttnn.bfloat8_b):
        M = int(x.shape[-2])
        Mp = int(x.padded_shape[-2])
        two_N = int(x.shape[-1])
        two_Np = int(x.padded_shape[-1])
        assert two_Np % 64 == 0, f"Expected width padded to multiple of 64, got {x.padded_shape}"
        N = two_N // 2
        Ht = Mp // 32
        Wt_out = (two_Np // 32) // 2
        total_out_tiles = Ht * Wt_out

        dev = self.dev
        gx, gy = int(self.grid.x), int(self.grid.y)
        ncores = gx * gy

        out_shape = ttnn.Shape([1, 1, M, N])
        out = ttnn.allocate_tensor_on_device(out_shape, out_dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)

        all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

        def mk_cb(idx, dtype, ntiles):
            ps = _TILE_BYTES[dtype]
            return ttnn.CBDescriptor(
                total_size=ntiles * ps,
                core_ranges=all_cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=ps)],
            )

        cbs = [
            mk_cb(0, x.dtype, 4 * self.io_chunk),   # double-buffered 2*io_chunk input pairs
            mk_cb(16, out_dtype, 2 * self.io_chunk), # double-buffered io_chunk outputs
        ]

        reader_ct = [self.io_chunk] + list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        writer_ct = [self.io_chunk] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        compute_ct = [self.chunk, 1 if self.fast_schraudolph else 0]

        in_addr = x.buffer_address()
        out_addr = out.buffer_address()

        r_rt, w_rt, c_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        base = total_out_tiles // ncores
        rem = total_out_tiles % ncores
        cur, cidx = 0, 0
        for cx in range(gx):
            for cy in range(gy):
                cnt = base + (1 if cidx < rem else 0)
                t0, t1 = cur, cur + cnt
                cur = t1
                cidx += 1
                r_rt[cx][cy] = [in_addr, t0, t1]
                w_rt[cx][cy] = [out_addr, t0, t1]
                c_rt[cx][cy] = [cnt]

        r_kd = ttnn.KernelDescriptor(
            kernel_source=_READER, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_cores, compile_time_args=reader_ct, runtime_args=r_rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        w_kd = ttnn.KernelDescriptor(
            kernel_source=_WRITER, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_cores, compile_time_args=writer_ct, runtime_args=w_rt,
            config=ttnn.WriterConfigDescriptor(),
        )
        ccfg = ttnn.ComputeConfigDescriptor()
        ccfg.math_fidelity = ttnn.MathFidelity.HiFi4
        ccfg.fp32_dest_acc_en = self.fp32_dest_acc_en
        ccfg.dst_full_sync_en = (not self.fp32_dest_acc_en and self.chunk == 8)
        ccfg.math_approx_mode = False
        c_kd = ttnn.KernelDescriptor(
            kernel_source=_COMPUTE, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_cores, compile_time_args=compute_ct, runtime_args=c_rt,
            config=ccfg,
        )
        prog = ttnn.ProgramDescriptor(kernels=[r_kd, w_kd, c_kd], semaphores=[], cbs=cbs)
        ttnn.generic_op([x, out], prog)
        return out
