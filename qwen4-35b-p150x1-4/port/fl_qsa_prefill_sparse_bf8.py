# SPDX-License-Identifier: Apache-2.0
#
# fl_qsa_prefill_sparse_bf8.py: Tile-Coalesced bfloat8_b Sparse QSA Prefill (16k -> 1,048,576 tokens)
#   - 100% EXACT per-token QSA semantics (512 4-token blocks + incomplete causal tail 4*nb..pos, zero approximation)
#   - Supports BOTH:
#       * blk4_bf8  : [NKV, NB_MAX_4, 1088] uint8 RM (17*64 B exact 64B-aligned 4-token bfloat8_b blocks, 570 MB/L at 1M)
#       * tile32_bf8: [NKV, 1, T_MAX, 256] bfloat8_b TILE (zero-copy drop-in for LongKVStoreBF8, 570 MB/L at 1M)
#   - Stage 0: 110-core dual-RISC (BRISC=K, NCRISC=V) KV writer / blk4 packer
#   - Stage 1: 220-RISC (blk4) / 110-RISC (tile32) on-card QG=32 tile dedup + exact 32-bit query bitmasks
#   - Stage 2: 110-core dual-NOC double-buffered bfloat8_b Sparse-Coalesced Online FlashAttention (FP32 DEST/accum)

import os
import ttnn

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_qsa_pf")

BLK4_BYTES = 1088
TOPB_DEFAULT = 512
MAX_CHUNKS_BLK4 = 516      # 516 * 32 = 16,512 >= 32 * 512 + 8 (overflow-proof even at 100% random!)
MAX_CHUNKS_TILE32 = 4100   # 4100 * 4 = 16,400 >= 32 * 512 + 1 (overflow-proof even at 100% random!)

_SCRATCH_CACHE = {}


def _grid_all(dev):
    gs = dev.compute_with_storage_grid_size()
    nx, ny = int(gs.x), int(gs.y)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))])
    cores = [ttnn.CoreCoord(x, y) for y in range(ny) for x in range(nx)]
    return crs, cores, nx * ny


def _cb_raw(cb_id, total_bytes, page_bytes, crs, fmt=ttnn.uint8):
    return ttnn.CBDescriptor(
        total_size=total_bytes,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=fmt, page_size=page_bytes)],
    )


def _cb_tiles(cb_id, n_tiles, crs, fmt):
    ps = {
        ttnn.bfloat8_b: 1088,
        ttnn.bfloat16: 2048,
        ttnn.float32: 4096,
        ttnn.uint32: 4096,
    }[fmt]
    return ttnn.CBDescriptor(
        total_size=n_tiles * ps,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=fmt, page_size=ps)],
    )


def alloc_kv_blk4_bf8(dev, nkv, max_tokens):
    """Allocate 1M-ready blk4_bf8 K & V caches: [nkv, max_tokens//4, 1088] uint8 RM DRAM."""
    assert max_tokens % 32 == 0
    nb4 = max_tokens // 4
    shape = [nkv, nb4, BLK4_BYTES]
    k_c = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    v_c = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    return k_c, v_c


def alloc_kv_tile32_bf8(dev, nkv, max_tokens):
    """Allocate 1M-ready tile32_bf8 K & V caches: [nkv, 1, max_tokens, 256] bfloat8_b TILE DRAM (LongKVStoreBF8 layout)."""
    assert max_tokens % 32 == 0
    shape = [nkv, 1, max_tokens, 256]
    k_c = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    v_c = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    return k_c, v_c


def kv_write_bf8(dev, k_tile, v_tile, k_cache, v_cache, start, mode_tile32=False, page_table=None):
    """110-core dual-RISC (BRISC=K, NCRISC=V) KV cache append at global token offset `start` (multiple of 32).
    k_tile, v_tile: [1, nkv, S, 256] bfloat8_b TILE.
    """
    nkv = int(k_tile.shape[1])
    S = int(k_tile.shape[2])
    assert S % 32 == 0 and start % 32 == 0
    S_tiles = S // 32
    start_t = start // 32
    nb_max = (int(k_cache.shape[2]) // 32) if mode_tile32 else int(k_cache.shape[1])

    crs, cores, ncores = _grid_all(dev)
    kpath = os.path.join(_KDIR, "qsa_kv_pack_blk4_dm.cpp")

    use_pt = 1 if page_table is not None else 0
    pt_bytes = int(page_table.shape[-1]) * 4 if page_table is not None else 0

    cbs = [
        _cb_raw(0, 8 * 1088, 1088, crs),  # BRISC in (8 bf8 tiles)
        _cb_raw(1, 8 * 1088, 1088, crs),  # BRISC out (8 blk4 records)
        _cb_raw(2, 8 * 1088, 1088, crs),  # NCRISC in
        _cb_raw(3, 8 * 1088, 1088, crs),  # NCRISC out
    ]
    if page_table is not None:
        cbs.append(_cb_raw(4, pt_bytes, pt_bytes, crs, fmt=ttnn.uint32))
        cbs.append(_cb_raw(5, pt_bytes, pt_bytes, crs, fmt=ttnn.uint32))

    rt_args = [[core, [cid, ncores]] for cid, core in enumerate(cores)]

    pt_ta = list(ttnn.TensorAccessorArgs(page_table).get_compile_time_args()) if page_table is not None else []
    ct_k = [1 if mode_tile32 else 0, nkv, nb_max, 0, 1, use_pt, pt_bytes, 4] + list(ttnn.TensorAccessorArgs(k_tile).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(k_cache).get_compile_time_args()) + pt_ta
    ct_v = [1 if mode_tile32 else 0, nkv, nb_max, 2, 3, use_pt, pt_bytes, 5] + list(ttnn.TensorAccessorArgs(v_tile).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(v_cache).get_compile_time_args()) + pt_ta

    cra_k = [k_tile.buffer_address(), k_cache.buffer_address(), S_tiles, start_t] + ([page_table.buffer_address()] if page_table is not None else [])
    cra_v = [v_tile.buffer_address(), v_cache.buffer_address(), S_tiles, start_t] + ([page_table.buffer_address()] if page_table is not None else [])

    kd_k = ttnn.KernelDescriptor(
        kernel_source=kpath,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=ct_k,
        runtime_args=rt_args,
        common_runtime_args=cra_k,
        config=ttnn.ReaderConfigDescriptor(),
    )
    kd_v = ttnn.KernelDescriptor(
        kernel_source=kpath,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=ct_v,
        runtime_args=rt_args,
        common_runtime_args=cra_v,
        config=ttnn.WriterConfigDescriptor(),
    )

    prog = ttnn.ProgramDescriptor(kernels=[kd_k, kd_v], semaphores=[], cbs=cbs)
    io = [k_tile, v_tile, k_cache, v_cache] + ([page_table] if page_table is not None else [])
    ttnn.generic_op(io, prog)


def get_dedup_scratch(dev, S, mode_tile32=False, max_chunks=None):
    """Allocate or reuse persistent Stage-1 dedup scratch (meta, counts) for chunk size S."""
    assert S % 32 == 0
    G = S // 32
    if max_chunks is None:
        max_chunks = MAX_CHUNKS_TILE32 if mode_tile32 else MAX_CHUNKS_BLK4
    key = (id(dev), G, bool(mode_tile32), int(max_chunks))
    val = _SCRATCH_CACHE.get(key)
    if val is None:
        meta_cols = 48 if mode_tile32 else 64  # uint32 cols: 192 B (tile32) or 256 B (blk4)
        meta = ttnn.allocate_tensor_on_device(
            ttnn.Shape([G * max_chunks, meta_cols]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        counts = ttnn.allocate_tensor_on_device(
            ttnn.Shape([G, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        val = (meta, counts, max_chunks)
        _SCRATCH_CACHE[key] = val
    return val


def clear_dedup_scratch():
    for meta, counts, _ in _SCRATCH_CACHE.values():
        ttnn.deallocate(meta)
        ttnn.deallocate(counts)
    _SCRATCH_CACHE.clear()


def qsa_tile_dedup(dev, tb, start, mode_tile32=False, scratch=None, page_table=None):
    """Stage 1: On-card QG=32 tile dedup + exact 32-bit query bitmask builder.
    tb: [1, 1, S, TOPB] uint32 ROW_MAJOR DRAM (or [S, TOPB]).
    Returns (meta, counts, max_chunks).
    """
    S = int(tb.shape[-2])
    topb = int(tb.shape[-1])
    assert S % 32 == 0 and start % 32 == 0
    G = S // 32

    if scratch is None:
        meta, counts, max_chunks = get_dedup_scratch(dev, S, mode_tile32=mode_tile32)
    else:
        meta, counts, max_chunks = scratch

    crs, cores, ncores = _grid_all(dev)
    kpath = os.path.join(_KDIR, "qsa_tile_dedup_dm.cpp")

    use_pt = 1 if page_table is not None else 0
    pt_bytes = int(page_table.shape[-1]) * 4 if page_table is not None else 0
    ta = (
        list(ttnn.TensorAccessorArgs(tb).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(meta).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(counts).get_compile_time_args())
        + (list(ttnn.TensorAccessorArgs(page_table).get_compile_time_args()) if page_table is not None else [])
    )
    common_args = [tb.buffer_address(), meta.buffer_address(), counts.buffer_address(), int(start), G]
    if page_table is not None:
        common_args.append(page_table.buffer_address())

    if not mode_tile32:
        ht_bytes = 167936
        u_bytes = 135168
        io_bytes = 73728
        cbs = [
            _cb_raw(0, ht_bytes, 4096, crs),
            _cb_raw(1, u_bytes, 4096, crs),
            _cb_raw(2, io_bytes, 4096, crs),
            _cb_raw(3, ht_bytes, 4096, crs),
            _cb_raw(4, u_bytes, 4096, crs),
            _cb_raw(5, io_bytes, 4096, crs),
        ]
        if page_table is not None:
            cbs.append(_cb_raw(6, pt_bytes, pt_bytes, crs, fmt=ttnn.uint32))
            cbs.append(_cb_raw(7, pt_bytes, pt_bytes, crs, fmt=ttnn.uint32))
        n_workers = 2 * ncores
        rt_r = [[core, [2 * cid, n_workers]] for cid, core in enumerate(cores)]
        rt_w = [[core, [2 * cid + 1, n_workers]] for cid, core in enumerate(cores)]
        kd_r = ttnn.KernelDescriptor(
            kernel_source=kpath,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[0, topb, max_chunks, 0, 1, 2, use_pt, pt_bytes, 6] + ta,
            runtime_args=rt_r,
            common_runtime_args=common_args,
            config=ttnn.ReaderConfigDescriptor(),
        )
        kd_w = ttnn.KernelDescriptor(
            kernel_source=kpath,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[0, topb, max_chunks, 3, 4, 5, use_pt, pt_bytes, 7] + ta,
            runtime_args=rt_w,
            common_runtime_args=common_args,
            config=ttnn.WriterConfigDescriptor(),
        )
        kernels = [kd_r, kd_w]
    else:
        ht_bytes = 167936
        u_bytes = 593920
        io_bytes = 73728
        cbs = [
            _cb_raw(0, ht_bytes, 4096, crs),
            _cb_raw(1, u_bytes, 4096, crs),
            _cb_raw(2, io_bytes, 4096, crs),
        ]
        if page_table is not None:
            cbs.append(_cb_raw(6, pt_bytes, pt_bytes, crs, fmt=ttnn.uint32))
        rt_r = [[core, [cid, ncores]] for cid, core in enumerate(cores)]
        kd_r = ttnn.KernelDescriptor(
            kernel_source=kpath,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[1, topb, max_chunks, 0, 1, 2, use_pt, pt_bytes, 6] + ta,
            runtime_args=rt_r,
            common_runtime_args=common_args,
            config=ttnn.ReaderConfigDescriptor(),
        )
        kernels = [kd_r]

    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    io = [tb, meta, counts] + ([page_table] if page_table is not None else [])
    ttnn.generic_op(io, prog)
    return meta, counts, max_chunks


def qsa_sparse_fa_bf8(
    dev,
    q_full,
    k_cache,
    v_cache,
    meta,
    counts,
    max_chunks,
    nh,
    nkv,
    mode_tile32=False,
    math_fidelity="LoFi",
    exp_approx=True,
    out=None,
):
    """Stage 2: 110-core dual-NOC double-buffered bfloat8_b Sparse-Coalesced Online FlashAttention.
    q_full: [1, nh, S, 256] bfloat8_b TILE.
    Returns out: [1, nh, S, 256] bfloat16 TILE.
    """
    S = int(q_full.shape[2])
    assert S % 32 == 0 and nh % nkv == 0
    nh_g = nh // nkv
    G_per_kv = S // 32
    nb_max = (int(k_cache.shape[2]) // 32) if mode_tile32 else int(k_cache.shape[1])

    if out is None:
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, nh, S, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )

    crs, cores, ncores = _grid_all(dev)

    cbs = [
        _cb_tiles(0, nh_g * 8, crs, ttnn.bfloat8_b),          # cb_q
        _cb_tiles(1, 64, crs, ttnn.bfloat8_b),                # cb_k (2 x 32 double-buffered)
        _cb_tiles(2, 64, crs, ttnn.bfloat8_b),                # cb_v (2 x 32 double-buffered)
        _cb_tiles(3, 8, crs, ttnn.bfloat16),                  # cb_mask (2 x 4 double-buffered)
        _cb_tiles(4, nh_g * 4, crs, ttnn.float32),            # cb_s
        _cb_tiles(5, nh_g * 4, crs, ttnn.bfloat16),           # cb_p
        _cb_tiles(6, nh_g * 8, crs, ttnn.float32),            # cb_o (exact NH_G*8 for l1_acc!)
        _cb_tiles(7, nh_g, crs, ttnn.float32),                # cb_m_A
        _cb_tiles(8, nh_g, crs, ttnn.float32),                # cb_m_B
        _cb_tiles(9, nh_g, crs, ttnn.float32),                # cb_l_A
        _cb_tiles(10, nh_g, crs, ttnn.float32),               # cb_l_B
        _cb_tiles(11, nh_g, crs, ttnn.float32),               # cb_alpha
        _cb_tiles(12, 1, crs, ttnn.bfloat16),                 # cb_scale (1.0)
        _cb_tiles(13, 1, crs, ttnn.bfloat16),                 # cb_zero (0.0)
        _cb_tiles(14, 16, crs, ttnn.bfloat16),                # cb_out (2 x 8 double-buffered)
        _cb_raw(15, 128, 64, crs, fmt=ttnn.uint32),           # cb_ctrl (2 x 64B)
        _cb_raw(18, 65536, 4096, crs),                        # cb_meta_k (64 KB)
        _cb_raw(19, 16384, 4096, crs),                        # cb_meta_v (16 KB)
    ]
    if not mode_tile32:
        cbs.append(_cb_raw(16, 64 * 1088, 1088, crs))                 # cb_k_stg (2 x 32 blk4)
        cbs.append(_cb_raw(17, 64 * 1088, 1088, crs))                 # cb_v_stg (2 x 32 blk4)

    rt_args = [[core, [cid, ncores]] for cid, core in enumerate(cores)]

    m_flag = 1 if mode_tile32 else 0
    ct_r = (
        [m_flag, nh_g, nkv, nb_max, int(max_chunks)]
        + list(ttnn.TensorAccessorArgs(q_full).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(k_cache).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(meta).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(counts).get_compile_time_args())
    )
    ct_w = (
        [m_flag, nh_g, nkv, nb_max, int(max_chunks)]
        + list(ttnn.TensorAccessorArgs(v_cache).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(meta).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(counts).get_compile_time_args())
    )
    ct_c = [nh_g, nkv, 1 if exp_approx else 0]

    fid_map = {
        "LoFi": ttnn.MathFidelity.LoFi,
        "HiFi2": ttnn.MathFidelity.HiFi2,
        "HiFi3": ttnn.MathFidelity.HiFi3,
        "HiFi4": ttnn.MathFidelity.HiFi4,
    }

    kd_r = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "qsa_sparse_fa_reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=ct_r,
        runtime_args=rt_args,
        common_runtime_args=[q_full.buffer_address(), k_cache.buffer_address(), meta.buffer_address(), counts.buffer_address(), G_per_kv],
        config=ttnn.ReaderConfigDescriptor(),
    )
    kd_w = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "qsa_sparse_fa_writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=ct_w,
        runtime_args=rt_args,
        common_runtime_args=[v_cache.buffer_address(), out.buffer_address(), meta.buffer_address(), counts.buffer_address(), G_per_kv],
        config=ttnn.WriterConfigDescriptor(),
    )
    kd_c = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "qsa_sparse_fa_compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=ct_c,
        runtime_args=rt_args,
        common_runtime_args=[G_per_kv],
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=fid_map[math_fidelity],
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
            math_approx_mode=bool(exp_approx),
        ),
    )

    prog = ttnn.ProgramDescriptor(kernels=[kd_r, kd_w, kd_c], semaphores=[], cbs=cbs)
    ttnn.generic_op([q_full, k_cache, v_cache, meta, counts, out], prog)
    return out


def prefill_sparse_qsa_bf8(
    dev,
    q_full,
    k_cache,
    v_cache,
    tb,
    start,
    nh,
    nkv,
    mode_tile32=False,
    math_fidelity="HiFi2",
    exp_approx=True,
    out=None,
    scratch=None,
    page_table=None,
):
    """End-to-end Stage 1 (dedup) + Stage 2 (110-core bfloat8_b sparse FlashAttention)."""
    meta, counts, max_chunks = qsa_tile_dedup(dev, tb, start, mode_tile32=mode_tile32, scratch=scratch, page_table=page_table)
    return qsa_sparse_fa_bf8(
        dev,
        q_full,
        k_cache,
        v_cache,
        meta,
        counts,
        max_chunks,
        nh=nh,
        nkv=nkv,
        mode_tile32=mode_tile32,
        math_fidelity=math_fidelity,
        exp_approx=exp_approx,
        out=out,
    )


def qsa_sparse_bf8_enabled():
    return os.environ.get("Q4_QSA_SPARSE_BF8", "0") == "1"


def qsa_sparse_bf8_cfg():
    layout = os.environ.get("Q4_QSA_SPARSE_LAYOUT", "blk4").lower()
    mode_tile32 = layout in ("tile32", "tile32_bf8", "longkv")
    fid = os.environ.get("Q4_QSA_SPARSE_FID", "HiFi2")
    exp_approx = os.environ.get("Q4_QSA_SPARSE_EXP_APPROX", "1") == "1"
    return mode_tile32, fid, exp_approx


def ensure_qsa_sparse_kv(qsa, session=0, max_tokens=None):
    """Lazily obtain or allocate (k_cache, v_cache, mode_tile32) on `qsa` for session.
    If an external LongKVStoreBF8 pair is attached via `qsa._sbf8_ext_kv = (k_cache, v_cache)` (tile32 layout),
    it is reused zero-copy.
    """
    ext = getattr(qsa, "_sbf8_ext_kv", None)
    if ext is not None:
        return ext[0], ext[1], (bool(ext[2]) if len(ext) >= 3 else True)
    mode_tile32, _, _ = qsa_sparse_bf8_cfg()
    store = getattr(qsa, "_sbf8_kv", None)
    if store is None:
        store = {}
        qsa._sbf8_kv = store
    entry = store.get(session)
    if entry is None:
        if max_tokens is None:
            max_tokens = int(os.environ.get("Q4_QSA_SPARSE_MAX_LEN", str(getattr(qsa, "max_len", 131072))))
        max_tokens = ((max_tokens + 31) // 32) * 32
        if mode_tile32:
            kc, vc = alloc_kv_tile32_bf8(qsa.dev, qsa.nkv, max_tokens)
        else:
            kc, vc = alloc_kv_blk4_bf8(qsa.dev, qsa.nkv, max_tokens)
        entry = (kc, vc, mode_tile32)
        store[session] = entry
    return entry

