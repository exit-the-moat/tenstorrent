# SPDX-License-Identifier: Apache-2.0
"""110-core Blackhole Dynamic Block-Sparse FlashAttention for Qwen-Image 2.1 (qi21_fa_bf8_sparse).

Key design:
  - Block size B = 128 tokens (4 TILE rows).
  - On-device coarse scorer:
      1) Q_pool = qi21_pool128(q, scale=1/sqrt(128))   [1, NH, nq_b, 128] bf16 TILE
      2) K_pool = qi21_pool128(k_img, scale=1.0)       [1, NH, nk_b, 128] bf16 TILE
      3) S_128  = Q_pool @ K_pool^T                    [1, NH, nq_b, nk_b]
      4) P_128  = softmax(S_128, dim=-1)               [1, NH, nq_b, nk_b]
      5) G_sc   = G_mat @ P_128                        [1, NH, n_v_groups, nk_b]
      6) idx    = topk(G_sc, k=k_keep_blocks, dim=-1) -> ROW_MAJOR uint16
  - Pure image Q-groups attend to Top-K_keep B=128 image blocks + v_tail + ALL prefix (k_pfx, v_pfx) 100% densely!
  - Supports concat_out, out_dtype (bf8/bf16), v_head_off (packed KV), and split QK/PV fidelity.
"""
from __future__ import annotations

import math
import os
import struct
import torch
import ttnn

from .qi21_pool128 import qi21_pool128

_KDIR = os.path.dirname(os.path.abspath(__file__))
_GMAT_CACHE: dict[tuple, object] = {}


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


def _cb_raw(cb_id, n_bytes, crs, fmt=ttnn.uint16):
    return ttnn.CBDescriptor(
        total_size=n_bytes,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=fmt, page_size=n_bytes)],
    )


def _float_to_bf16_bits(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", val))[0]
    return ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16) & 0xFFFF


def _get_gmat(dev, n_v_groups: int, nq_b: int, sub_per_grp: int):
    key = (id(dev), n_v_groups, nq_b, sub_per_grp)
    t = _GMAT_CACHE.get(key)
    if t is not None:
        return t
    mat = torch.zeros(1, 1, n_v_groups, nq_b, dtype=torch.bfloat16)
    for g in range(n_v_groups):
        b0 = g * sub_per_grp
        b1 = min(b0 + sub_per_grp, nq_b)
        if b0 < b1:
            mat[0, 0, g, b0:b1] = 1.0
    is_mesh = hasattr(dev, "get_num_devices") and dev.get_num_devices() > 1
    if is_mesh:
        t = ttnn.from_torch(
            mat, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
        )
    else:
        t = ttnn.from_torch(
            mat, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    _GMAT_CACHE[key] = t
    return t


def qi21_sparse_select_blocks(
    dev,
    q,
    k_img,
    *,
    k_keep_blocks: int,
    n_v_groups_sparse: int,
    sub_per_grp: int,
    logical_nq_img: int | None = None,
    logical_nk_img: int | None = None,
    scale: float | None = None,
):
    """On-device coarse sumP block selector -> [1, NH, n_v_groups_sparse, k_keep_blocks] uint16 ROW_MAJOR."""
    NH = int(q.shape[1])
    sc = (1.0 / math.sqrt(128.0)) if scale is None else float(scale)
    q_pool = qi21_pool128(dev, q, logical_s=logical_nq_img, scale=sc, num_heads=NH)
    k_pool = qi21_pool128(dev, k_img, logical_s=logical_nk_img, scale=1.0, num_heads=NH)
    nq_b = int(q_pool.shape[2])
    nk_b = int(k_pool.shape[2])
    assert k_keep_blocks <= nk_b, f"k_keep_blocks={k_keep_blocks} > nk_b={nk_b}"

    s128 = ttnn.matmul(q_pool, k_pool, transpose_b=True, dtype=ttnn.bfloat16)
    ttnn.deallocate(q_pool)
    ttnn.deallocate(k_pool)

    p128 = ttnn.softmax(s128, dim=-1)
    ttnn.deallocate(s128)

    g_mat = _get_gmat(dev, n_v_groups_sparse, nq_b, sub_per_grp)
    g_score = ttnn.matmul(g_mat, p128, dtype=ttnn.bfloat16)
    ttnn.deallocate(p128)

    ov, oi = ttnn.topk(g_score, k=k_keep_blocks, dim=-1, largest=True, sorted=False)
    ttnn.deallocate(g_score)
    ttnn.deallocate(ov)

    idx_rm = ttnn.to_layout(oi, ttnn.ROW_MAJOR_LAYOUT)
    ttnn.deallocate(oi)
    return idx_rm


def qi21_fa_bf8_sparse(
    dev,
    q,
    k_img,
    v_img=None,
    k_pfx=None,
    v_pfx=None,
    *,
    keep_ratio: float = 0.35,
    k_keep_blocks: int | None = None,
    block_idx_rm=None,
    logical_nk_img: int | None = None,
    logical_nk_pfx: int | None = None,
    concat_out: bool = True,
    out_dtype=ttnn.bfloat8_b,
    q_chunk_tiles: int = 8,
    k_chunk_tiles: int = 32,
    exp_approx: bool = True,
    math_fidelity: str = "LoFi",
    use_mcast: bool = True,
    mcast_mode: str = "col2",
    scale: float | None = None,
    v_head_off: int = 0,
):
    """Run 110-core Dynamic Block-Sparse FlashAttention on bfloat8_b TILE inputs [1, NH, S, 128].

    Supports mcast_mode="col2" (512-tok groups), "col5" (1280-tok groups), "col10", or "none".
    Always keeps v_tail + ALL prefix (k_pfx, v_pfx) blocks 100% dense.
    """
    if v_img is None:
        assert v_head_off > 0, "v_img may only be omitted when v_head_off > 0"
        v_img = k_img
    has_pfx = k_pfx is not None
    assert q.shape[0] == 1 and int(q.shape[3]) == 128
    assert k_img.shape[0] == 1 and v_img.shape[0] == 1
    assert q_chunk_tiles >= 4 and q_chunk_tiles % 4 == 0 and k_chunk_tiles % 4 == 0 and k_chunk_tiles % 2 == 0
    assert out_dtype in (ttnn.bfloat8_b, ttnn.bfloat16)

    NH = int(q.shape[1])
    Nq_v = int(q.shape[2])
    Nk_v = int(logical_nk_img) if logical_nk_img is not None else int(k_img.shape[2])

    q_v_tiles = (Nq_v + 31) // 32
    k_v_tiles_full = (Nk_v + 31) // 32
    k_v_stride_tiles = int(k_img.padded_shape[2]) // 32
    v_partial = Nk_v % 32
    n_kb_full = (Nk_v // 32) // 4
    v_tail_tiles = k_v_tiles_full - n_kb_full * 4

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

    mode = "none" if not use_mcast else mcast_mode
    if mode == "none":
        mcast_n = 1
    elif mode in ("col2", "col5", "col10"):
        mcast_n = {"col2": 2, "col5": 5, "col10": 10}[mode]
    else:
        raise ValueError(f"Unsupported sparse mcast_mode={mode!r} (use col2, col5, col10, or none)")

    tiles_per_grp = mcast_n * q_chunk_tiles
    assert tiles_per_grp % 4 == 0
    sub_per_grp = tiles_per_grp // 4
    nq_b = (Nq_v // 32) // 4
    n_v_groups_sparse = min(q_v_tiles // tiles_per_grp, nq_b // sub_per_grp)

    if k_keep_blocks is None:
        raw_k = int(round(n_kb_full * float(keep_ratio)))
        k_keep = max(32, ((raw_k + 4) // 8) * 8)
        k_keep = min(k_keep, n_kb_full)
    else:
        k_keep = min(int(k_keep_blocks), n_kb_full)

    own_idx = False
    if block_idx_rm is None:
        if n_v_groups_sparse <= 0 or k_keep >= n_kb_full:
            from .qi21_fa_bf8 import qi21_fa_bf8
            return qi21_fa_bf8(
                dev, q, k_img, v_img, k_pfx, v_pfx,
                logical_nk_img=logical_nk_img, logical_nk_pfx=logical_nk_pfx,
                concat_out=concat_out, out_dtype=out_dtype,
                q_chunk_tiles=q_chunk_tiles, k_chunk_tiles=k_chunk_tiles,
                exp_approx=exp_approx, math_fidelity=math_fidelity,
                use_mcast=use_mcast, mcast_mode=mcast_mode, scale=scale, v_head_off=v_head_off,
            )
        block_idx_rm = qi21_sparse_select_blocks(
            dev, q, k_img,
            k_keep_blocks=k_keep,
            n_v_groups_sparse=n_v_groups_sparse,
            sub_per_grp=sub_per_grp,
            logical_nq_img=Nq_v,
            logical_nk_img=Nk_v,
            scale=scale,
        )
        own_idx = True

    k_keep_tiles = k_keep * 4
    n_kb_full_tiles = n_kb_full * 4
    k_v_tiles_sp = k_keep_tiles + v_tail_tiles

    total_q_tiles = q_v_tiles
    total_k_tiles_full = k_v_tiles_full + (k_j_tiles if has_pfx else 0)
    total_k_tiles_sp = k_v_tiles_sp + (k_j_tiles if has_pfx else 0)

    q_num_chunks = (total_q_tiles + q_chunk_tiles - 1) // q_chunk_tiles
    k_num_chunks_full = (total_k_tiles_full + k_chunk_tiles - 1) // k_chunk_tiles
    k_num_chunks_sp = (total_k_tiles_sp + k_chunk_tiles - 1) // k_chunk_tiles

    out_shape = ttnn.Shape([1, 1, Nq_v, NH * 128]) if concat_out else ttnn.Shape([1, NH, Nq_v, 128])
    ov = ttnn.allocate_tensor_on_device(out_shape, out_dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    oj = ov
    qj = q

    gs = dev.compute_with_storage_grid_size()
    nx, ny = int(gs.x), int(gs.y)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))])

    rt_rw = []
    rt_c = []
    if mode == "none":
        num_rows = nx * ny
        for y in range(ny):
            for x in range(nx):
                core = ttnn.CoreCoord(x, y)
                p = dev.worker_core_from_logical_core(core)
                lx, ly = 0, y * nx + x
                rt_rw.append([core, [lx, ly, int(p.x), int(p.y), int(p.x), int(p.y), int(p.x), int(p.y), int(p.x), int(p.y)]])
                rt_c.append([core, [lx, ly]])
    else:
        gsize = mcast_n
        assert ny % gsize == 0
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

    q_groups_head = (q_num_chunks + mcast_n - 1) // mcast_n

    SQ_T = q_chunk_tiles
    SK_T = k_chunk_tiles
    DHT = 4
    idx_cb_bytes = ((k_keep * 2 + 31) // 32) * 32
    cbs = [
        _cb_tiles(0, SQ_T * DHT, crs, ttnn.bfloat8_b),
        _cb_tiles(1, 2 * SK_T * DHT, crs, ttnn.bfloat8_b),
        _cb_tiles(2, 2 * SK_T * DHT, crs, ttnn.bfloat8_b),
        _cb_tiles(3, 3, crs, ttnn.bfloat16),
        _cb_tiles(4, 1, crs, ttnn.bfloat16),
        _cb_tiles(5, 1, crs, ttnn.bfloat16),
        _cb_tiles(6, SQ_T * DHT, crs, ttnn.bfloat16),
        _cb_raw(7, idx_cb_bytes, crs, ttnn.uint16),
        _cb_raw(8, idx_cb_bytes, crs, ttnn.uint16),
        _cb_tiles(16, 8, crs, out_dtype),
        _cb_tiles(22, SQ_T * DHT, crs, ttnn.bfloat16),
        _cb_tiles(24, SQ_T * SK_T, crs, ttnn.bfloat16),
        _cb_tiles(25, SQ_T * DHT, crs, ttnn.bfloat16),
        _cb_tiles(26, SQ_T, crs, ttnn.bfloat16),
        _cb_tiles(27, SQ_T, crs, ttnn.bfloat16),
        _cb_tiles(28, SQ_T, crs, ttnn.bfloat16),
        _cb_tiles(29, SQ_T, crs, ttnn.bfloat16),
        _cb_tiles(30, SQ_T, crs, ttnn.bfloat16),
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
        + list(ttnn.TensorAccessorArgs(block_idx_rm).get_compile_time_args())
    )
    ct_w = (
        [SQ_T, SK_T, NH, is_j_int, mcast_n, num_rows, concat_int, out_bf8_int, int(v_head_off)]
        + list(ttnn.TensorAccessorArgs(v_img).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(ov).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(vj).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(oj).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(block_idx_rm).get_compile_time_args())
    )
    ct_c = [
        SQ_T, SK_T, NH, is_j_int, v_partial, j_partial, mcast_n, num_rows,
        1 if exp_approx else 0, out_bf8_int, qk_fid, pv_fid,
    ]

    kd_r = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "qi21_fa_bf8_sparse_reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=ct_r,
        runtime_args=rt_rw,
        common_runtime_args=[
            q.buffer_address(), k_img.buffer_address(), qj.buffer_address(), kj.buffer_address(),
            q_v_tiles, k_v_tiles_full, q_j_tiles, q_num_chunks, k_num_chunks_full, q_groups_head,
            k_v_stride_tiles, k_j_tiles, k_j_stride_tiles,
            block_idx_rm.buffer_address(), k_keep_tiles, n_kb_full_tiles, k_v_tiles_sp, k_num_chunks_sp, n_v_groups_sparse,
        ],
        config=ttnn.ReaderConfigDescriptor(),
    )
    kd_w = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "qi21_fa_bf8_sparse_writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=ct_w,
        runtime_args=rt_rw,
        common_runtime_args=[
            v_img.buffer_address(), ov.buffer_address(), vj.buffer_address(), oj.buffer_address(),
            q_v_tiles, k_v_tiles_full, q_j_tiles, q_num_chunks, k_num_chunks_full, q_groups_head,
            k_v_stride_tiles, k_j_tiles, k_j_stride_tiles,
            block_idx_rm.buffer_address(), k_keep_tiles, n_kb_full_tiles, k_v_tiles_sp, k_num_chunks_sp, n_v_groups_sparse,
        ],
        config=ttnn.WriterConfigDescriptor(),
    )
    kd_c = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "qi21_fa_bf8_sparse_compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=ct_c,
        runtime_args=rt_c,
        common_runtime_args=[
            q_v_tiles, k_v_tiles_full, k_j_tiles, q_num_chunks, k_num_chunks_full, q_groups_head,
            k_v_tiles_sp, k_num_chunks_sp, n_v_groups_sparse,
        ],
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
    io_tensors.extend([block_idx_rm, ov])
    ttnn.generic_op(io_tensors, prog)
    if own_idx:
        ttnn.deallocate(block_idx_rm)
    return ov
