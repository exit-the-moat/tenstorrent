# SPDX-License-Identifier: Apache-2.0
"""110-core Blackhole Non-Causal HD=128 bfloat8_b FlashAttention for Qwen-Image 2.1 (qi21_fa_bf8).

Features:
  - Zero-concat target + prefix KV: reads (k_img, v_img) + (k_pfx, v_pfx) directly with exact partial-tile tail masking!
  - Direct head-concatenated output [1, 1, Nq, NH*128] when concat_out=True (eliminates concatenate_heads!).
  - Direct bfloat8_b output packing when out_dtype=ttnn.bfloat8_b (eliminates typecast before to_out!).
  - Supports single-KV mode (k_pfx=None) for unmasked prefix image-block chunks.
  - Supports packed [1, 2*NH, S, 128] KV buffer via v_head_off=NH (saves 1 all_gather_async per block on SP=2/4!).
  - Supports SQ_T in (4, 8, 16), SK_T in (16, 24, 32), mcast_mode in ("row11", "col5", "col2", "col10", "none"),
    and split QK/PV fidelity ("LoFi", "HiFi2", "HiFi2_QK", "HiFi2_PV", "HiFi4").
  - Works SPMD on both 1x1 and 1x2 MeshDevice!
"""
from __future__ import annotations

import math
import os
import struct
import ttnn

_KDIR = os.path.dirname(os.path.abspath(__file__))


def _cb_tiles(cb_id, n_tiles, crs, fmt):
    ps = {
        ttnn.bfloat8_b: 1088,
        ttnn.bfloat16: 2048,
        ttnn.float32: 4096,
    }[fmt]
    return ttnn.CBDescriptor(
        total_size=n_tiles * ps,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=fmt, page_size=ps)],
    )


def _float_to_bf16_bits(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", val))[0]
    return ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16) & 0xFFFF


def qi21_fa_bf8(
    dev,
    q,
    k_img,
    v_img=None,
    k_pfx=None,
    v_pfx=None,
    *,
    logical_nk_img: int | None = None,
    logical_nk_pfx: int | None = None,
    concat_out: bool = True,
    out_dtype=ttnn.bfloat8_b,
    q_chunk_tiles: int = 8,
    k_chunk_tiles: int = 32,
    exp_approx: bool = True,
    math_fidelity: str = "LoFi",
    use_mcast: bool = True,
    mcast_mode: str = "row11",
    scale: float | None = None,
    v_head_off: int = 0,
):
    """Run 110-core Blackhole FlashAttention on bfloat8_b TILE inputs [1, NH, S, 128].

    If v_head_off > 0, V is read from v_img (or k_img if v_img is None) starting at head index v_head_off
    (e.g. v_head_off=32 for packed [1, 64, S, 128] KV buffers).

    Returns:
      - If concat_out=True:  [1, 1, Nq, NH*128] in out_dtype (bfloat8_b or bfloat16)
      - If concat_out=False: [1, NH, Nq, 128]   in out_dtype (bfloat8_b or bfloat16)
    """
    if v_img is None:
        assert v_head_off > 0, "v_img may only be omitted when v_head_off > 0"
        v_img = k_img
    has_pfx = k_pfx is not None
    assert q.shape[0] == 1 and q.shape[3] == 128, f"Expected [1, NH, Sq, 128], got {q.shape}"
    assert k_img.shape[0] == 1 and k_img.shape[3] == 128
    assert v_img.shape[0] == 1 and v_img.shape[3] == 128
    assert q_chunk_tiles >= 4 and q_chunk_tiles % 4 == 0 and k_chunk_tiles % 4 == 0 and k_chunk_tiles % 2 == 0
    assert out_dtype in (ttnn.bfloat8_b, ttnn.bfloat16)

    NH = int(q.shape[1])
    Nq_v = int(q.shape[2])
    Nk_v = int(logical_nk_img) if logical_nk_img is not None else int(k_img.shape[2])
    q_v_tiles = (Nq_v + 31) // 32
    k_v_tiles = (Nk_v + 31) // 32
    k_v_stride_tiles = int(k_img.padded_shape[2]) // 32
    v_partial = Nk_v % 32

    q_j_tiles = 0
    if has_pfx:
        assert v_pfx is not None
        Nk_j = int(logical_nk_pfx) if logical_nk_pfx is not None else int(k_pfx.shape[2])
        k_j_tiles = (Nk_j + 31) // 32
        k_j_stride_tiles = int(k_pfx.padded_shape[2]) // 32
        j_partial = Nk_j % 32
        kj, vj = k_pfx, v_pfx
    else:
        k_j_tiles = 0
        k_j_stride_tiles = 0
        j_partial = 0
        kj, vj = k_img, v_img

    total_q_tiles = q_v_tiles
    total_k_tiles = k_v_tiles + (k_j_tiles if has_pfx else 0)
    q_num_chunks = (total_q_tiles + q_chunk_tiles - 1) // q_chunk_tiles
    k_num_chunks = (total_k_tiles + k_chunk_tiles - 1) // k_chunk_tiles

    out_shape = ttnn.Shape([1, 1, Nq_v, NH * 128]) if concat_out else ttnn.Shape([1, NH, Nq_v, 128])
    ov = ttnn.allocate_tensor_on_device(out_shape, out_dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    oj = ov
    qj = q

    gs = dev.compute_with_storage_grid_size()
    nx, ny = int(gs.x), int(gs.y)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))])

    mode = "none" if not use_mcast else mcast_mode
    rt_rw = []
    rt_c = []
    if mode == "none":
        mcast_n = 1
        num_rows = nx * ny
        for y in range(ny):
            for x in range(nx):
                core = ttnn.CoreCoord(x, y)
                p = dev.worker_core_from_logical_core(core)
                lx, ly = 0, y * nx + x
                rt_rw.append([core, [lx, ly, int(p.x), int(p.y), int(p.x), int(p.y), int(p.x), int(p.y), int(p.x), int(p.y)]])
                rt_c.append([core, [lx, ly]])
    elif mode == "row11":
        mcast_n = nx
        num_rows = ny
        for y in range(ny):
            grp = [dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x in range(nx)]
            s0, s1 = grp[0], grp[-1]
            lo_x, lo_y = min(p.x for p in grp), min(p.y for p in grp)
            hi_x, hi_y = max(p.x for p in grp), max(p.y for p in grp)
            for x in range(nx):
                core = ttnn.CoreCoord(x, y)
                rt_rw.append([core, [x, y, int(s0.x), int(s0.y), int(s1.x), int(s1.y), int(lo_x), int(lo_y), int(hi_x), int(hi_y)]])
                rt_c.append([core, [x, y]])
    elif mode in ("col5", "col2", "col10"):
        gsize = {"col2": 2, "col5": 5, "col10": 10}[mode]
        assert ny % gsize == 0
        mcast_n = gsize
        sub_per_col = ny // gsize
        num_rows = nx * sub_per_col
        for x in range(nx):
            for sc in range(sub_per_col):
                gid = x * sub_per_col + sc
                ys = list(range(sc * gsize, (sc + 1) * gsize))
                grp = [dev.worker_core_from_logical_core(ttnn.CoreCoord(x, yy)) for yy in ys]
                s0, s1 = grp[0], grp[-1]
                lo_x, lo_y = min(p.x for p in grp), min(p.y for p in grp)
                hi_x, hi_y = max(p.x for p in grp), max(p.y for p in grp)
                for local_idx, yy in enumerate(ys):
                    core = ttnn.CoreCoord(x, yy)
                    rt_rw.append([core, [local_idx, gid, int(s0.x), int(s0.y), int(s1.x), int(s1.y), int(lo_x), int(lo_y), int(hi_x), int(hi_y)]])
                    rt_c.append([core, [local_idx, gid]])
    else:
        raise ValueError(f"Unknown mcast_mode={mode}")

    q_groups_head = (q_num_chunks + mcast_n - 1) // mcast_n

    SQ_T = q_chunk_tiles
    SK_T = k_chunk_tiles
    DHT = 4
    cbs = [
        _cb_tiles(0, SQ_T * DHT, crs, ttnn.bfloat8_b),          # cb_q
        _cb_tiles(1, 2 * SK_T * DHT, crs, ttnn.bfloat8_b),      # cb_k (double-buffered)
        _cb_tiles(2, 2 * SK_T * DHT, crs, ttnn.bfloat8_b),      # cb_v (double-buffered)
        _cb_tiles(3, 3, crs, ttnn.bfloat16),                    # cb_mask (3 tiles)
        _cb_tiles(4, 1, crs, ttnn.bfloat16),                    # cb_scale (1.0)
        _cb_tiles(5, 1, crs, ttnn.bfloat16),                    # cb_qscale (1/sqrt(128))
        _cb_tiles(6, SQ_T * DHT, crs, ttnn.bfloat16),           # cb_q_s (pre-scaled bf16 Q)
        _cb_tiles(16, 8, crs, out_dtype),                       # cb_out (streaming 2 rows, bf8 or bf16!)
        _cb_tiles(22, SQ_T * DHT, crs, ttnn.bfloat16),          # cb_o_B
        _cb_tiles(24, SQ_T * SK_T, crs, ttnn.bfloat16),         # cb_qk
        _cb_tiles(25, SQ_T * DHT, crs, ttnn.bfloat16),          # cb_o_A
        _cb_tiles(26, SQ_T, crs, ttnn.bfloat16),                # cb_m_A
        _cb_tiles(27, SQ_T, crs, ttnn.bfloat16),                # cb_m_B
        _cb_tiles(28, SQ_T, crs, ttnn.bfloat16),                # cb_l_A
        _cb_tiles(29, SQ_T, crs, ttnn.bfloat16),                # cb_l_B
        _cb_tiles(30, SQ_T, crs, ttnn.bfloat16),                # cb_alpha
    ]

    sems = [
        ttnn.SemaphoreDescriptor(id=i, core_type=ttnn.CoreType.WORKER, core_ranges=crs, initial_value=(1 if i == 8 else 0))
        for i in range(9)
    ]

    sc_val = (1.0 / math.sqrt(128.0)) if scale is None else float(scale)
    scale_bf16 = _float_to_bf16_bits(sc_val)
    is_j_int = 1 if has_pfx else 0
    concat_int = 1 if concat_out else 0
    out_bf8_int = 1 if out_dtype == ttnn.bfloat8_b else 0

    fid_map = {
        "LoFi":     (ttnn.MathFidelity.LoFi,  0, 0),
        "HiFi2":    (ttnn.MathFidelity.HiFi2, 1, 1),
        "HiFi2_QK": (ttnn.MathFidelity.LoFi,  1, 0),
        "HiFi2_PV": (ttnn.MathFidelity.LoFi,  0, 1),
        "HiFi4":    (ttnn.MathFidelity.HiFi4, 2, 2),
    }
    cc_fid, qk_fid, pv_fid = fid_map[math_fidelity]

    ct_r = (
        [SQ_T, SK_T, NH, is_j_int, v_partial, j_partial, scale_bf16, mcast_n, num_rows]
        + list(ttnn.TensorAccessorArgs(q).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(k_img).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(qj).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(kj).get_compile_time_args())
    )
    ct_w = (
        [SQ_T, SK_T, NH, is_j_int, mcast_n, num_rows, concat_int, out_bf8_int, int(v_head_off)]
        + list(ttnn.TensorAccessorArgs(v_img).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(ov).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(vj).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(oj).get_compile_time_args())
    )
    ct_c = [
        SQ_T, SK_T, NH, is_j_int, v_partial, j_partial, mcast_n, num_rows,
        1 if exp_approx else 0, out_bf8_int, qk_fid, pv_fid,
    ]

    kd_r = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "qi21_fa_bf8_reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=ct_r,
        runtime_args=rt_rw,
        common_runtime_args=[
            q.buffer_address(), k_img.buffer_address(), qj.buffer_address(), kj.buffer_address(),
            q_v_tiles, k_v_tiles, q_j_tiles, q_num_chunks, k_num_chunks, q_groups_head,
            k_v_stride_tiles, k_j_tiles, k_j_stride_tiles,
        ],
        config=ttnn.ReaderConfigDescriptor(),
    )
    kd_w = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "qi21_fa_bf8_writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=ct_w,
        runtime_args=rt_rw,
        common_runtime_args=[
            v_img.buffer_address(), ov.buffer_address(), vj.buffer_address(), oj.buffer_address(),
            q_v_tiles, k_v_tiles, q_j_tiles, q_num_chunks, k_num_chunks, q_groups_head,
            k_v_stride_tiles, k_j_tiles, k_j_stride_tiles,
        ],
        config=ttnn.WriterConfigDescriptor(),
    )
    kd_c = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "qi21_fa_bf8_compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=ct_c,
        runtime_args=rt_c,
        common_runtime_args=[q_v_tiles, k_v_tiles, k_j_tiles, q_num_chunks, k_num_chunks, q_groups_head],
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=cc_fid,
            fp32_dest_acc_en=False,
            dst_full_sync_en=False,
            math_approx_mode=False,
        ),
    )

    prog = ttnn.ProgramDescriptor(kernels=[kd_r, kd_w, kd_c], semaphores=sems, cbs=cbs)
    io_tensors = [q, k_img]
    if v_img is not k_img:
        io_tensors.append(v_img)
    if has_pfx:
        io_tensors.extend([kj, vj])
    io_tensors.append(ov)
    ttnn.generic_op(io_tensors, prog)
    return ov
