# SPDX-License-Identifier: Apache-2.0
"""110-core Blackhole B=128 block mean-pool kernel for [1, NH, S, 128] bfloat8_b TILE tensors."""
from __future__ import annotations

import os
import struct
import ttnn

_KDIR = os.path.dirname(os.path.abspath(__file__))


def _float_to_bf16_bits(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", val))[0]
    return ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16) & 0xFFFF


def _cb_tiles(cb_id, n_tiles, crs, fmt):
    ps = {ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048}[fmt]
    return ttnn.CBDescriptor(
        total_size=n_tiles * ps,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=fmt, page_size=ps)],
    )


def qi21_pool128(
    dev,
    x,
    *,
    logical_s: int | None = None,
    scale: float = 1.0,
    head_off: int = 0,
    num_heads: int | None = None,
):
    """Mean-pool [1, C, S, 128] bfloat8_b TILE along dim=2 in 128-token blocks -> [1, NH, n_blocks, 128] bf16 TILE."""
    assert x.shape[0] == 1 and int(x.shape[3]) == 128
    NH = int(num_heads) if num_heads is not None else int(x.shape[1])
    s_use = int(logical_s) if logical_s is not None else int(x.shape[2])
    n_blocks = (s_use // 32) // 4
    assert n_blocks > 0, f"logical_s={s_use} too small for B=128 pooling"
    s_stride_t = int(x.padded_shape[2]) // 32
    out_ht = (n_blocks + 31) // 32

    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, NH, n_blocks, 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )

    grid = dev.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    num_cores = gx * gy
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

    rt = []
    cid = 0
    for y in range(gy):
        for x_c in range(gx):
            rt.append([ttnn.CoreCoord(x_c, y), [cid]])
            cid += 1

    cbs = [
        _cb_tiles(0, 32, crs, ttnn.bfloat8_b),  # cb_in (double-buffered 16 tiles)
        _cb_tiles(1, 1, crs, ttnn.bfloat16),   # cb_scaler
        _cb_tiles(16, 8, crs, ttnn.bfloat16),  # cb_tmp (double-buffered 4 tiles)
        _cb_tiles(17, 4, crs, ttnn.bfloat16),  # cb_out (4 tiles L1 staging)
    ]

    scale_bf16 = _float_to_bf16_bits(scale / 128.0)

    kd_r = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "qi21_pool128_reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[NH, num_cores, scale_bf16, int(head_off)] + list(ttnn.TensorAccessorArgs(x).get_compile_time_args()),
        runtime_args=rt,
        common_runtime_args=[x.buffer_address(), s_stride_t, n_blocks, out_ht],
        config=ttnn.ReaderConfigDescriptor(),
    )
    kd_c = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "qi21_pool128_compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[NH, num_cores],
        runtime_args=rt,
        common_runtime_args=[n_blocks, out_ht],
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=False,
            dst_full_sync_en=False,
            math_approx_mode=False,
        ),
    )
    kd_w = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "qi21_pool128_writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[NH, num_cores] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
        runtime_args=rt,
        common_runtime_args=[out.buffer_address(), n_blocks, out_ht],
        config=ttnn.WriterConfigDescriptor(),
    )

    prog = ttnn.ProgramDescriptor(kernels=[kd_r, kd_w, kd_c], cbs=cbs)
    ttnn.generic_op([x, out], prog)
    return out
