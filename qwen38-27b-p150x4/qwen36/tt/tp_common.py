# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TP helpers for Qwen3.5/3.6 on Blackhole (9B single-device + 27B TP=4 / TP=8).

Used only when num_devices > 1. DRAM-sharded matmul cfgs, prefill progcfgs,
mesh shard/replicate, FP8 dequant, HF weight reorder for per-device sharding.
"""
import math
import os

import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.blackhole.qwen36.tt import decode_mode as _dm

# Stage A1: the one decode/prefill switch of this package (tt/decode_mode.py), re-exported so the layer modules
# ask `tpc.decode_rows(rows)` / `tpc.prefill_rows(rows)` at every branch site.
decode_rows = _dm.decode_rows
prefill_rows = _dm.prefill_rows
tile_rows = _dm.tile_rows

if os.environ.get("QWEN36_HOST_TRIM", "0") == "1" and not getattr(ttnn.get_arch_name, "_ep2_cached", False):
    # ep2 t3c QWEN36_HOST_TRIM=1: ttnn.get_arch_name cached (the stock CCL / is_blackhole helpers ask for it per op:
    # 386 calls = 25 ms host per 1k prefill)
    import functools as _functools

    _ga = _functools.lru_cache(maxsize=None)(ttnn.get_arch_name)
    _ga._ep2_cached = True
    ttnn.get_arch_name = _ga

# Hardware constants
TILE_SIZE = 32
DRAM_CORES = 8
DRAM_GRID = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(DRAM_CORES - 1, 0))})


# Compute kernel configs
COMPUTE_HIFI2 = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi2,
    math_approx_mode=True,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)

COMPUTE_LOFI_PF = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.LoFi,
    math_approx_mode=True,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)


def proj_cfg():
    """ep5 tp4d QWEN36_PROJ_LOFI=1 (default off): LoFi for the GDN / attention projections in decode and prefill."""
    import os as _os

    return COMPUTE_LOFI_PF if _os.environ.get("QWEN36_PROJ_LOFI") == "1" else COMPUTE_HIFI2


def pf_proj_cfg(cfg, site):
    """ep5 tp4d QWEN36_PF_PROJ_FID="gin,ain,gout,aout" (default off): LoFi math in the named prefill projections."""
    import os as _os

    return COMPUTE_LOFI_PF if site in _os.environ.get("QWEN36_PF_PROJ_FID", "").split(",") else cfg


# Grid helpers
def prefill_grid_default():
    """BH P150: (8,10); WH: (8,8). y capped at 10 on BH (grid_x=10 breaks matmul)."""
    return (8, 10) if is_blackhole() else (8, 8)


# Max grid COLUMNS a tuned prefill config may use. A Blackhole galaxy reports a 12-wide worker
# grid, but harvested P150s expose only 11, so tuning to 12 would not port. 11 x 10 = 110 cores.
PREFILL_MAX_COLS_PORTABLE = 11

# Why TP=8 wants different values (measured at S=2048, 27B, 1x8 Ring):
#   * widest_cols -- `_best_prefill_cols` ranks candidate widths by (out_subblock_w, cols), i.e.
#     subblock first. At TP=8 the halved N makes wide grids yield a small per_core_N and hence a
#     narrow subblock, so that ranking retreats to fewer columns and leaves cores idle. Measured
#     device time is monotonically decreasing in column count instead: attn_wo went 1944us @ 60
#     cores -> 700us @ 110, and mlp_gate 2943us @ 60 -> 1935us @ 110. So take the width.
#   * in0_block_w_divisor -- `min(cap, k_tiles // grid_x)` is a function of the per-device K, which
#     halves. attn_wo/gdn_out go k_tiles 48 -> 24 and `24 // 11 = 2`, but in0_block_w only has to
#     DIVIDE k_tiles, so a larger block is legal and much faster (attn_wo @ 11 cols, from the sweep:
#     bw2 786us, bw4 719us, bw6 700us, bw8 705us).
#
# in0_block_w_cap is L1-BOUND, NOT just a legality bound. in0_block_w sizes the in0 circular
# buffer, and `_wo_proj` / the MLP prefill arm write their OUTPUT to L1 (attention/tp.py:246,
# mlp.py:284) -- so the CBs and a resident L1 output tensor compete for the same 1536 KB. Measured
# on the real model: cap=8 overflows and test_model_tp_long_prefill dies with
#   "Statically allocated circular buffers in program N clash with L1 buffers on core range
#    [0-0 - 10-8]. L1 buffer allocated at 1314560 and static circular buffer region ends at 1372032"
# from attention/tp.py:241. A standalone per-op sweep CANNOT see this: in isolation the only L1
# tenant is the op under test, so it reports a win that the full model has no room for. Any future
# raise of this cap must be validated by test_model_tp_long_prefill, not by the sweep alone.
_PREFILL_TUNING = {
    4: dict(widest_cols=False, in0_block_w_divisor=False, in0_block_w_cap=4),
    8: dict(widest_cols=True, in0_block_w_divisor=True, in0_block_w_cap=4),
}


def prefill_tuning(num_devices):
    """Prefill matmul tuning for this TP; unknown TP falls back to the frozen TP=4 values."""
    return _PREFILL_TUNING.get(num_devices, _PREFILL_TUNING[4])


def _is_ring_weight(weight):
    """ep2 r64x: True for the prefetcher's ring weight (DRAM, NdSharded) while QWEN36_PF_RING_ONLY is on."""
    try:
        return (os.environ.get("QWEN36_PF_RING_ONLY") == "1" and weight.is_sharded()
                and weight.memory_config().buffer_type == ttnn.BufferType.DRAM)
    except Exception:  # noqa: BLE001
        return False


def ring_prefill_mlp_progcfg(weight, m, k, n, fused_activation=None, max_cols=None, tuning=None):
    """2D prefill matmul program config for a weight that may be the prefetcher's ring.

    The matmul's ND-sharded reader is only used when the per-core N tiles cover the weight's N tiles exactly; the
    model's tuned factory may pad them (11 columns x 15 tiles over 160) and the op then needs an L1 in1
    (TT_THROW "Only L1 buffers can have an associated circular buffer"). For the ring, pin the column count to a
    divisor of the weight's N tiles (<= the device width); bit-identical to the interleaved reference in probe 3.
    Everything else goes through the model's own factory unchanged.
    """
    if _is_ring_weight(weight):
        # Built here, NOT through create_prefill_matmul_program_config: that factory applies the QWEN36_PF_MMCFG
        # override first (best2card pins 11x10 for 3072x5120 and 8704x5120), which re-tunes the ring back to an
        # inexact 11x15 and the 2D matmul then falls back to the interleaved L1 reader (r64y, patch 15).
        nt = math.ceil(int(n) / TILE_SIZE)
        lim = max(1, int(max_cols or prefill_grid_default()[0]))
        cols = max(d for d in range(1, lim + 1) if nt % d == 0)
        gy = prefill_grid_default()[1]
        t = _PREFILL_TUNING[4]
        k_tiles = math.ceil(int(k) / TILE_SIZE)
        if t["in0_block_w_divisor"]:
            ibw = _find_largest_divisor(k_tiles, t["in0_block_w_cap"])
        else:
            ibw = min(t["in0_block_w_cap"], max(1, k_tiles // cols))
        pcn = max(1, math.ceil(nt / cols))
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(cols, gy),
            in0_block_w=ibw,
            out_subblock_h=1,
            out_subblock_w=_get_out_subblock_w(pcn, 1),
            per_core_M=max(1, math.ceil(int(m) / TILE_SIZE / gy)),
            per_core_N=pcn,
            transpose_mcast=False,
            fused_activation=fused_activation,
            fuse_batch=False,
        )
    return create_prefill_mlp_matmul_program_config(
        m, k, n, fused_activation=fused_activation, max_cols=max_cols, tuning=tuning
    )


def _roundup(a, b):
    return b * math.ceil(a / b)


def _find_largest_divisor(n, max_div=8):
    for d in range(max_div, 0, -1):
        if n % d == 0:
            return d
    return 1


def _find_grid(n_tiles, target=32):
    max_r, max_c = 8, 8
    possible = [k for k in range(1, max_r * max_c + 1) if n_tiles % k == 0]
    possible.sort(key=lambda x: abs(x - target))
    for cores in possible:
        for rows in range(1, max_r + 1):
            if cores % rows == 0:
                cols = cores // rows
                if cols <= max_c:
                    return rows, cols
    raise ValueError(f"Cannot find grid for {n_tiles} tiles")


# DRAM-sharded config builders
def create_dram_sharded_mem_config(k, n):
    """WIDTH_SHARDED DRAM memory config for a weight matrix [k, n]."""
    padded_n = _roundup(n, TILE_SIZE * DRAM_CORES)
    shard_spec = ttnn.ShardSpec(
        DRAM_GRID,
        (k, padded_n // DRAM_CORES),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        shard_spec,
    )


def create_dram_sharded_matmul_program_config(m, k, n, num_cores=None):
    """DRAM-sharded matmul program config (decode, small M)."""
    m_tiles = math.ceil(m / TILE_SIZE)
    k_tiles = math.ceil(k / TILE_SIZE)
    n_padded = _roundup(n, TILE_SIZE * DRAM_CORES)
    n_tiles = n_padded // TILE_SIZE

    if num_cores is None:
        rows, cols = _find_grid(k_tiles)
        num_cores = rows * cols

    k_tiles_per_core = k_tiles // num_cores
    if k_tiles_per_core == 0:
        k_tiles_per_core = k_tiles
        num_cores = 1
    in0_block_w = _find_largest_divisor(k_tiles_per_core)
    per_core_N = n_tiles // num_cores if n_tiles >= num_cores else 1

    return ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
        in0_block_w=in0_block_w,
        per_core_M=m_tiles,
        per_core_N=per_core_N,
        fused_activation=None,
    )


def create_matmul_1d_decode_progcfg(m, k, n, num_cores, fused_activation=None, fp32_acc=True, grid_w=8):
    """Explicit-grid 1D (mcast_in0) decode matmul progcfg on ~`num_cores` cores — small grids beat
    the ~80-core DRAM-sharded grid on the bandwidth-bound skinny decode matmuls. Weight must be interleaved.

    Grid is shaped WIDE-first (cols up to `grid_w`, the device worker-grid width — 11 on BH P150, 8 on
    WH): for a fixed core budget a wide-short grid shortens the in0 multicast column and beats a
    tall-narrow one (~2% on this matmul; see test_mlp_matmul_sweep wide1d_* vs forced1d_*). Default
    grid_w=8 preserves the legacy shaping for callers that don't pass the device width."""
    cols = min(grid_w, num_cores)
    rows = math.ceil(num_cores / cols)
    m_tiles = math.ceil(m / TILE_SIZE)
    k_tiles = math.ceil(k / TILE_SIZE)
    n_tiles = math.ceil(n / TILE_SIZE)
    # mcast_in0: every core streams the full K, so in0_block_w must divide the full k_tiles.
    per_core_k = _find_largest_divisor(k_tiles)
    per_core_n = math.ceil(n_tiles / (cols * rows))
    cap = 4 if fp32_acc else 8  # fp32_dest_acc caps subblock area at 4
    sub_w = max(i for i in range(1, cap + 1) if per_core_n % i == 0)
    sub_h = max(i for i in range(1, cap + 1) if m_tiles % i == 0 and i * sub_w <= cap)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(cols, rows),
        in0_block_w=per_core_k,
        out_subblock_h=sub_h,
        out_subblock_w=sub_w,
        per_core_M=m_tiles,
        per_core_N=per_core_n,
        fuse_batch=True,
        fused_activation=fused_activation,
        mcast_in0=True,
    )


def matmul_1d_decode(x, weight, decode_1d_progcfg, compute_cfg, out_memory_config=ttnn.L1_MEMORY_CONFIG):
    """Small-grid 1D (mcast_in0) decode matmul on an interleaved weight; interleaves the K-sharded
    activation first since mcast_in0 needs the full K per core. See test_mlp_matmul_sweep."""
    x_il = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
    out = ttnn.linear(
        x_il,
        weight,
        compute_kernel_config=compute_cfg,
        program_config=decode_1d_progcfg,
        memory_config=out_memory_config,
    )
    if x_il is not x:
        ttnn.deallocate(x_il)
    return out


def create_activation_shard_config(k):
    """WIDTH_SHARDED L1 activation config for a [*, k] activation."""
    k_tiles = k // TILE_SIZE
    rows, cols = _find_grid(k_tiles)
    num_cores = rows * cols
    width_per_core = k // num_cores
    return ttnn.create_sharded_memory_config(
        shape=(TILE_SIZE, width_per_core),
        core_grid=ttnn.CoreGrid(x=cols, y=rows),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


# 2D prefill matmul config
def _get_out_subblock_w(per_core_n, out_subblock_h):
    for w in range(min(per_core_n, 4 // out_subblock_h), 0, -1):
        if per_core_n % w == 0:
            return w
    return 1


def _full_grid_crs(grid):
    """Full-grid allowed_worker_cores for CCL-fused matmuls, which bypass ttnn::prim::matmul()'s normalize_program_config()."""
    gx, gy = grid
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})


def create_prefill_matmul_program_config(m, k, n, grid_size=None, fused_activation=None, tuning=None):
    """2D prefill matmul progcfg (DRAM-interleaved).

    fused_activation in packer; sharded kernel rejects ttnn.linear(activation=...) with progcfg.
    tuning: a `_PREFILL_TUNING` entry (see `prefill_tuning`); None = the frozen TP=4 behavior."""
    if grid_size is None:
        grid_size = prefill_grid_default()
    tuning = tuning or _PREFILL_TUNING[4]
    per_core_M = max(1, math.ceil(m / TILE_SIZE / grid_size[1]))
    per_core_N = max(1, math.ceil(n / TILE_SIZE / grid_size[0]))

    out_subblock_h = 1
    out_subblock_w = _get_out_subblock_w(per_core_N, out_subblock_h)

    k_tiles = math.ceil(k / TILE_SIZE)
    cap = tuning["in0_block_w_cap"]
    if tuning["in0_block_w_divisor"]:
        # in0_block_w only has to divide k_tiles (no K tail in the 2D mcast kernel), so take the
        # largest legal block rather than scaling with grid width -- see _PREFILL_TUNING.
        in0_block_w = _find_largest_divisor(k_tiles, cap)
    else:
        in0_block_w = min(cap, max(1, k_tiles // grid_size[0]))

    _ov = __import__("os").environ.get("QWEN36_PF_MMCFG")
    if _ov:
        # pf4 QWEN36_PF_MMCFG="k,n,mmin:gx,gy,sh,sw/...": 2D grid + output subblock for a prefill matmul of this K x N
        # (rows > mmin); in0_block_w (the K blocking) stays the one computed above: same accumulation order.
        for ent in _ov.split("/"):
            key, cfg = ent.split(":")
            kk, nn, mm = (int(t) for t in key.split(","))
            if kk == k and nn == n and m > mm:
                _c = [int(t) for t in cfg.split(",")]
                gx, gy, sh, sw = _c[:4]
                return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=(gx, gy),
                    in0_block_w=_c[4] if len(_c) > 4 else in0_block_w,  # (a 5th field: K blocking, checked by sha256)
                    out_subblock_h=sh,
                    out_subblock_w=sw,
                    per_core_M=max(1, math.ceil(m / TILE_SIZE / gy)),
                    per_core_N=max(1, math.ceil(n / TILE_SIZE / gx)),
                    transpose_mcast=False,
                    fused_activation=fused_activation,
                    fuse_batch=False,
                )
    _r1d = int(__import__("os").environ.get("QWEN36_PF_MM1D", "0"))
    if _r1d and m <= _r1d:
        # pf4 QWEN36_PF_MM1D=<rows>: few rows -> 1D in0-mcast over the whole grid, every core reads its own weight
        # columns (the 2D config reads the weights on one grid edge only). Same in0_block_w (K blocking): bit-identical
        # per the 4-layer sweeps (logits sha256).
        g1 = (int(__import__("os").environ.get("QWEN36_PF_MM1D_COLS", "11")), 10)
        n_tiles = math.ceil(n / TILE_SIZE)
        pcn = max(1, math.ceil(n_tiles / (g1[0] * g1[1])))
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=g1,
            in0_block_w=in0_block_w,
            out_subblock_h=1,
            out_subblock_w=_get_out_subblock_w(pcn, 1),
            per_core_M=math.ceil(m / TILE_SIZE),
            per_core_N=pcn,
            fuse_batch=True,
            fused_activation=fused_activation,
            mcast_in0=True,
        )
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=grid_size,
        in0_block_w=in0_block_w,
        out_subblock_h=out_subblock_h,
        out_subblock_w=out_subblock_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        transpose_mcast=False,
        fused_activation=fused_activation,
        fuse_batch=False,
    )


def _widest_prefill_cols(n, max_cols, subblock_slack=1):
    """Widest grid whose output subblock stays within `subblock_slack` of the best achievable.

    The TP=8 counterpart to `_best_prefill_cols`. More columns is usually a win at TP=8 (the halved
    per-device N leaves cores idle), but NOT when the extra width collapses the subblock: measured
    at S=2048, mlp_gate (N=2176 -> 68 tiles) goes cols 9 -> 11, per_core_N 8 -> 7, and 7 is prime so
    out_subblock_w drops 4 -> 1 -- a 2058us -> 2118us REGRESSION, i.e. the subblock-first ranking
    was right for that shape. Guarding on the subblock keeps the wide grid exactly where it pays:

        matmul     default        this rule       measured
        attn_wo    c10_bw2_sw4    c11_bw4_sw3     803.5 -> 718.7us
        gdn_out    c10_bw2_sw4    c11_bw4_sw3     802.3 -> 719.9us
        mlp_down   c10_bw4_sw4    c11_bw4_sw3    1787.4 -> 1724.9us
        mlp_gate   c9_bw4_sw4     c9_bw4_sw4     2058.1us (unchanged -- already optimal)
    """
    n_tiles = math.ceil(n / TILE_SIZE)
    sw = {cols: _get_out_subblock_w(math.ceil(n_tiles / cols), 1) for cols in range(1, max_cols + 1)}
    floor = max(sw.values()) - subblock_slack
    return max((cols for cols, w in sw.items() if w >= floor), default=1)


def _best_prefill_cols(n, max_cols):
    """Grid width (<=max_cols) maximizing the output subblock, tie-broken to more cores — avoids the
    1x1-subblock stall (e.g. gate/up N=4352 -> 7-wide -> 1x4) the default full width can force."""
    n_tiles = math.ceil(n / TILE_SIZE)
    best_cols, best_key = 1, None
    for cols in range(1, max_cols + 1):
        sw = _get_out_subblock_w(math.ceil(n_tiles / cols), 1)
        key = (sw, cols)  # prefer wider subblock, then more columns (more compute cores)
        if best_key is None or key > best_key:
            best_key, best_cols = key, cols
    return best_cols


def create_prefill_mlp_matmul_program_config(m, k, n, fused_activation=None, max_cols=None, tuning=None):
    """FPU-tuned 2D prefill progcfg for MLP matmuls: picks the grid width that maximizes the output
    subblock (drives prefill FPU) instead of the default full width.

    max_cols caps the grid width. Default = prefill_grid_default()[0] (8). Pass the device worker-grid
    width (11 on BH P150) to let the subblock heuristic go wide -> the measured prefill winners
    (gate 9-wide, down/wo 10-wide, gdn_qkvz 11-wide; test_mlp_matmul_sweep_prefill). Fused AG/RS paths
    pin 8-wide separately and are unaffected.

    tuning: a `_PREFILL_TUNING` entry. With `widest_cols` (TP=8) the subblock-first width heuristic
    is replaced by "take the width, clamped to PREFILL_MAX_COLS_PORTABLE" -- measured device time at
    TP=8 falls monotonically with column count, so trading cores for a wider subblock loses."""
    grid = prefill_grid_default()
    tuning = tuning or _PREFILL_TUNING[4]
    limit = max_cols or grid[0]
    if tuning["widest_cols"]:
        # Cap the width at PREFILL_MAX_COLS_PORTABLE (harvested parts expose 11, not 12) and never
        # exceed the output tile count -- columns beyond it get per_core_N=1 with nothing to compute,
        # paying mcast cost for no work.
        cols = _widest_prefill_cols(n, max(1, min(limit, PREFILL_MAX_COLS_PORTABLE, math.ceil(n / TILE_SIZE))))
    else:
        cols = _best_prefill_cols(n, limit)
    return create_prefill_matmul_program_config(
        m, k, n, grid_size=(cols, grid[1]), fused_activation=fused_activation, tuning=tuning
    )


# Mesh tensor helpers
def shard_w(torch_tensor, mesh, dim, memory_config, cache_path, dtype=ttnn.bfloat8_b):
    """Torch weight [out,in] -> sharded mesh tensor. Transpose to [in,out]; dim=-1 column, dim=0 row."""
    w = torch_tensor.to(torch.bfloat16).T.contiguous()
    return ttnn.as_tensor(
        w,
        dtype=dtype,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=dim),
        layout=ttnn.TILE_LAYOUT,
        memory_config=memory_config,
        cache_file_name=cache_path,
    )


def _agmm_override(name, grid, num_links):
    """t2: env NAME="gx,gy[,links]" overrides the compute grid (and ethernet links) of a prefill AGMM; unset = as before."""
    v = __import__("os").environ.get(name)
    if not v:
        return grid, num_links
    p = [int(t) for t in v.split(",")]
    return (p[0], p[1]), (p[2] if len(p) > 2 else num_links)


def _agmm_tab(name, S, mb, nb, tr):
    """pf4: env NAME="rows:mb,nb[,transpose]/..." = M/N block sizes of a prefill AGMM by row count (first entry with
    S <= rows). Output partition only (K blocking unchanged): bit-identical (pf4 sweeps, logits sha256)."""
    v = __import__("os").environ.get(name)
    if v:
        for ent in v.split("/"):
            rows, cfg = ent.split(":")
            if S <= int(rows):
                c = [int(t) for t in cfg.split(",")]
                return c[0], c[1], (bool(c[2]) if len(c) > 2 else tr)
    return mb, nb, tr


def agmm_k_block_size(k_local, default=8):
    """Largest power-of-2 K_block_size <= `default` that divides K_tiles/device (AGMM Ring has no tail).

    TP=4: 1280->40 tiles->8; TP=8: 640->20 tiles->4. Odd divisors (e.g. 5|20) are unsafe on Ring.
    """
    k_tiles = k_local // TILE_SIZE
    b = 1 << (min(default, max(1, k_tiles)).bit_length() - 1)
    while b > 1 and k_tiles % b:
        b //= 2
    return b


def all_gather_matmul_prefill(
    x,
    weight,
    tt_ccl,
    compute_cfg,
    topology,
    grid=(7, 9),
    cluster_axis=1,
    fused_activation=None,
    out_memory_config=ttnn.DRAM_MEMORY_CONFIG,
):
    """Fused all-gather(dim=3) + column-parallel matmul for prefill (all_gather_minimal_matmul_async).

    x: K-sharded activation [.,S,K/tp]; weight: [K,N] col-sharded (K full). Gathers x to full K and
    matmuls in one op, replacing a separate all_gather + linear. fused_activation applied per tile
    before pack (non-parametrized op, e.g. ttnn.UnaryOpType.SILU). out_memory_config places the result
    (default DRAM; L1 keeps it resident for downstream slices)."""
    S, K_local = x.shape[-2], x.shape[-1]
    assert _dm.prefill_rows(S, "tp.agmm.qkv"), f"all_gather_matmul_prefill is a prefill op, got {S} rows in a decode step"
    x4 = ttnn.reshape(x, (1, 1, S, K_local))
    # AG-bound: 2 ethernet links parallelize the gather (P150x4 max; traced_8k TTFT win). grid.x must
    # = num_links*workers, and the 7-wide default (prime) forces 1 link -> widen to 8 (2 links, 4 workers).
    num_links = 2
    grid = (8, grid[1])
    grid, num_links = _agmm_override("QWEN36_AGMM_QKV", grid, num_links)
    workers = grid[0] // num_links
    _mb, _nb = (int(t) for t in __import__("os").environ.get("QWEN36_AGMM_QKV_BLK", "4,8").split(","))  # t2
    _tr = True
    _mb, _nb, _tr = _agmm_tab("QWEN36_AGMM_QKV_TAB", S, _mb, _nb, _tr)
    _sh, _sw = (int(t) for t in __import__("os").environ.get("QWEN36_AGMM_QKV_SUB", "1,4").split(","))  # pf4
    cfg = ttnn.MinimalMatmulConfig(
        M_block_size=_mb,
        K_block_size=agmm_k_block_size(K_local),
        N_block_size=_nb,
        subblock_h=_sh,
        subblock_w=_sw,
        compute_with_storage_grid_size=ttnn.CoreCoord(grid[0], grid[1]),
    )
    if _solo(x4):
        return _mm_solo(x4, weight, cfg, compute_cfg, out_memory_config, fused_activation=fused_activation)
    out = ttnn.experimental.all_gather_minimal_matmul_async(
        input_tensor=x4,
        weight_tensor=weight,
        config=cfg,
        fused_activation=fused_activation,
        compute_kernel_config=compute_cfg,
        multi_device_global_semaphore=tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis),
        num_links=num_links,
        topology=topology,
        cluster_axis=cluster_axis,
        memory_config=out_memory_config,
        dtype=ttnn.bfloat16,
        force_transpose=_tr,
        num_workers_per_link=workers,
        num_buffers_per_channel=8,
    )[0]

    return out


def tp1():
    """df1c QWEN36_TP1=1: the TP code path on a 1x1 mesh (CCL ops become no-ops / plain matmuls)."""
    return __import__("os").environ.get("QWEN36_TP1") == "1"


def tp_path(num_devices):
    return num_devices > 1 or tp1()


def _solo(t):
    """df1c: True when t lives on a 1-device mesh (TP1)."""
    try:
        return t.device().get_num_devices() == 1
    except Exception:  # noqa: BLE001
        return False


def _mm_solo(x4, weight, cfg, compute_cfg, out_memory_config, fused_activation=None, fuse_swiglu=False):
    """df1c TP1: the AGMM without the gather (x is already full K on the one device)."""
    fa = fused_activation
    if fa is not None and not isinstance(fa, ttnn.UnaryWithParam):
        fa = ttnn.UnaryWithParam(fa)
    kw = dict(config=cfg, compute_kernel_config=compute_cfg, memory_config=out_memory_config, dtype=ttnn.bfloat16)
    if fuse_swiglu:
        kw["fuse_swiglu"] = True
    elif fa is not None:
        kw["fused_activation"] = fa
    return ttnn.experimental.minimal_matmul(x4, weight, **kw)


def mlp_gateup_agmm_enabled(num_devices):
    """Fuse the ff_norm all-gather into the MLP gate/up matmul (prefill). TP-only (needs the gather).
    t2 QWEN36_MLP_ONECOPY=1: off, so the packed prefill copy w_gate_up (3.21 GB per card) is never built; prefill then
    gathers in ff_norm and runs gate/up from the decode copies w1/w3 (2D prefill program configs)."""
    if __import__("os").environ.get("QWEN36_MLP_ONECOPY") == "1":
        return False
    return num_devices > 1 or tp1()


def all_gather_swiglu_prefill(
    x, weight, tt_ccl, compute_cfg, topology, grid=(7, 9), cluster_axis=1, out_memory_config=ttnn.DRAM_MEMORY_CONFIG
):
    """Fused all-gather + col-parallel gate/up matmul + SwiGLU for prefill (packing gate+up lets ff_norm's AG fuse in).

    x: K-sharded [.,S,K/tp]; weight: tile-pair-interleaved [gate|up] [K, 2N/tp]. Emits silu(gate)*up of width N/tp."""
    S, K_local = x.shape[-2], x.shape[-1]
    assert _dm.prefill_rows(S, "tp.agmm.swiglu"), f"all_gather_swiglu_prefill is a prefill op, got {S} rows in a decode step"
    x4 = ttnn.reshape(x, (1, 1, S, K_local))
    num_links = 2
    grid = (8, grid[1])
    grid, num_links = _agmm_override("QWEN36_AGMM_GU", grid, num_links)
    workers = grid[0] // num_links
    _mb, _nb = (int(t) for t in __import__("os").environ.get("QWEN36_AGMM_GU_BLK", "8,16").split(","))  # t2
    _tr = True
    _mb, _nb, _tr = _agmm_tab("QWEN36_AGMM_GU_TAB", S, _mb, _nb, _tr)
    _sh, _sw = (int(t) for t in __import__("os").environ.get("QWEN36_AGMM_GU_SUB", "1,4").split(","))  # pf4
    cfg = ttnn.MinimalMatmulConfig(
        M_block_size=_mb,
        K_block_size=agmm_k_block_size(K_local),
        N_block_size=_nb,
        subblock_h=_sh,
        subblock_w=_sw,
        compute_with_storage_grid_size=ttnn.CoreCoord(grid[0], grid[1]),
    )
    if _solo(x4):
        return _mm_solo(x4, weight, cfg, compute_cfg, out_memory_config, fuse_swiglu=True)
    return ttnn.experimental.all_gather_minimal_matmul_async(
        input_tensor=x4,
        weight_tensor=weight,
        config=cfg,
        compute_kernel_config=compute_cfg,
        multi_device_global_semaphore=tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis),
        num_links=num_links,
        topology=topology,
        cluster_axis=cluster_axis,
        memory_config=out_memory_config,
        dtype=ttnn.bfloat16,
        force_transpose=_tr,
        num_workers_per_link=workers,
        num_buffers_per_channel=8,
        fuse_swiglu=True,
    )[0]


def build_mmrs_decode_state(mesh_device, M, K_local, N, nd, dtype=ttnn.bfloat16):
    """Build (progcfg, intermediate_buffer, output_buffer) for a decode matmul_reduce_scatter out-proj.

    M = LOGICAL decode batch (max_batch_size) — the op returns the persistent buffer with its logical
    shape, so an oversized (tile-padded) M leaks into the residual stream. TILE layout pads M<32.
    dtype MUST match the out-proj input activation (bf16 for MLP/attn; FLOAT32 for GDN, which keeps
    fp32 for stability) — the op's default output dtype is the input's, and writing it into a
    mismatched buffer corrupts the output. Matmul on reduced grid (8,6); RS workers at offset (0,6).
    interm [1,1,M,N], out [1,1,M,N/nd]."""
    cg = (8, 6)
    per_core_N = max(1, math.ceil(N / TILE_SIZE / cg[0]))
    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=cg,
        in0_block_w=min(4, max(1, K_local // TILE_SIZE // cg[0])),
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=max(1, math.ceil(M / TILE_SIZE / cg[1])),
        per_core_N=per_core_N,
        out_block_w=max(1, per_core_N // 2),
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=False,
        allowed_worker_cores=_full_grid_crs(cg),
    )
    mk = lambda w: ttnn.from_torch(
        torch.zeros(1, 1, M, w),
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=dtype,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    return pc, mk(N), mk(N // nd)


def matmul_reduce_scatter_decode(
    x, weight, tt_ccl, interm_buf, out_buf, progcfg, compute_cfg, topology, rs_offset=(0, 6)
):
    """Fused row-parallel matmul + reduce-scatter(dim=3) for decode (matmul_reduce_scatter_async).

    x: K-sharded [.,M,K_local]; weight: [K_local,N] K-sharded. Matmul runs on progcfg's (reduced)
    grid; RS workers land at rs_offset (disjoint rows) to avoid the collision that deadlocks a
    full-grid fused CCL. Persistent buffers are caller-owned. Returns [.,M,N/nd] (fractured, DRAM)."""
    _, rs_out = ttnn.experimental.matmul_reduce_scatter_async(
        x,
        weight,
        persistent_intermediate_buffer=interm_buf,
        persistent_output_buffer=out_buf,
        dim=3,
        multi_device_global_semaphore=tt_ccl.get_and_cycle_rs_semaphore_handles(),
        reduce_scatter_core_grid_offset=rs_offset,
        barrier_semaphore=tt_ccl.get_and_cycle_barrier_semaphore_handle(),
        num_links=1,
        memory_config_rs=ttnn.DRAM_MEMORY_CONFIG,
        topology=topology,
        subdevice_id=None,
        memory_config_mm=ttnn.DRAM_MEMORY_CONFIG,
        program_config=progcfg,
        compute_kernel_config=compute_cfg,
    )
    # rs_out IS the persistent output buffer; clone so the caller can deallocate its copy while the
    # persistent buffer survives for the next token (else layer.py's deallocate frees it -> corruption).
    return ttnn.clone(rs_out, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _mmrs_prefill_shared_bufs(tt_ccl, M, N, nd, dtype):
    """Lazily allocate (and cache on tt_ccl) shared persistent buffers for the prefill fused out-proj.

    Prefill M (=chunk seq, e.g. 2048) makes per-layer buffers huge (fp32 [1,1,2048,5120]≈42MB × 64
    layers = infeasible). Prefill runs layers sequentially and each op's output is cloned before the
    next layer reuses the buffer, so ONE shared set per (M,N,nd,dtype) is safe. Allocated during the
    pre-capture warmup forward (eager), reused inside the trace. Keyed so variable M/dtype coexist."""
    cache = getattr(tt_ccl, "_qwen36_mmrs_prefill_bufs", None)
    if cache is None:
        cache = {}
        tt_ccl._qwen36_mmrs_prefill_bufs = cache
    key = (M, N, nd, str(dtype))
    if key not in cache:
        mesh = tt_ccl.mesh_device
        mk = lambda w: ttnn.from_torch(
            torch.zeros(1, 1, M, w),
            device=mesh,
            layout=ttnn.TILE_LAYOUT,
            dtype=dtype,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        cache[key] = (mk(N), mk(N // nd))
    return cache[key]


def matmul_reduce_scatter_prefill(x, weight, tt_ccl, compute_cfg, topology, nd, dtype, grid=(8, 8), rs_offset=(0, 8)):
    """Fused row-parallel out-proj matmul + reduce-scatter for PREFILL (matmul_reduce_scatter_async).

    Unlike decode (M=1, where the 2D matmul collapses to ~8 cores and this loses), at prefill M>>1 the
    2D matmul fills the grid, so overlapping the RS with the matmul is a WIN (biggest for the fp32
    GDN-out with its large RS). grid=(8,8): matmul rows 0-7, RS workers rows 8-9. x: K-sharded
    [.,M,K_local]; weight [K_local,N]. Returns [1,1,M,N/nd] (cloned; shared buffer survives)."""
    M, K_local = x.shape[-2], x.shape[-1]
    N = weight.shape[-1]
    interm, out_buf = _mmrs_prefill_shared_bufs(tt_ccl, M, N, nd, dtype)
    x4 = ttnn.reshape(x, (1, 1, M, K_local))
    # RS-bound: 2 ethernet links parallelize the fp32 cross-device reduce (P150x4 max; traced_8k win).
    # grid (8,8) leaves rows 8-9 for the 2 RS worker rows.
    num_links = 2
    _g = __import__("os").environ.get("QWEN36_MMRS_GRID")  # t2: "gx,gy" (RS workers on the rows below)
    if _g:
        grid = tuple(int(t) for t in _g.split(","))
        rs_offset = (0, grid[1])
    per_core_N = max(1, math.ceil(N / TILE_SIZE / grid[0]))
    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=min(4, max(1, K_local // TILE_SIZE // grid[0])),
        out_subblock_h=1,
        # Keep 1x1: op242 is RS-bound and this op is pipelined to overlap the matmul with the RS.
        # Widening the subblock desyncs that overlap and measured net-negative on traced_8k TTFT.
        out_subblock_w=1,
        per_core_M=max(1, math.ceil(M / TILE_SIZE / grid[1])),
        per_core_N=per_core_N,
        out_block_w=max(1, per_core_N // 2),
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=False,
        allowed_worker_cores=_full_grid_crs(grid),
    )
    _, rs = ttnn.experimental.matmul_reduce_scatter_async(
        x4,
        weight,
        persistent_intermediate_buffer=interm,
        persistent_output_buffer=out_buf,
        dim=3,
        multi_device_global_semaphore=tt_ccl.get_and_cycle_rs_semaphore_handles(),
        reduce_scatter_core_grid_offset=rs_offset,
        barrier_semaphore=tt_ccl.get_and_cycle_barrier_semaphore_handle(),
        num_links=num_links,
        memory_config_rs=ttnn.DRAM_MEMORY_CONFIG,
        topology=topology,
        subdevice_id=None,
        memory_config_mm=ttnn.DRAM_MEMORY_CONFIG,
        program_config=pc,
        compute_kernel_config=compute_cfg,
    )
    return ttnn.clone(rs, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def sharded_decode_matmul(
    x,
    weight,
    compute_cfg,
    decode_progcfg,
    act_shard_cfg,
    prefill_progcfg_fn,
    prefill_k,
    decode_out_memory_config=ttnn.DRAM_MEMORY_CONFIG,
):
    """DRAM-WIDTH_SHARDED weight matmul; branches on M (decode vs prefill).

    Decode (M<=32): L1-sharded act + DRAM-sharded kernel. Prefill: 2D matmul.
    Gate on x.shape[-2] (seq/M), not x.shape[1] (Z=1 in both modes). Decode result placement is
    `decode_out_memory_config` (default DRAM-interleaved; pass L1 to keep the small decode
    activation resident). Prefill result is always DRAM-interleaved."""
    seq = x.shape[-2]
    if _dm.decode_rows(seq, "tp.sharded_decode_matmul"):
        # Reshard act to L1 if needed; skip dealloc when x already sharded (GDN reuses x).
        already_sharded = x.memory_config() == act_shard_cfg
        x_sh = x if already_sharded else ttnn.to_memory_config(x, act_shard_cfg)
        out = ttnn.linear(
            x_sh,
            weight,
            compute_kernel_config=compute_cfg,
            program_config=decode_progcfg,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
        )
        if not already_sharded:
            ttnn.deallocate(x_sh)
        return ttnn.to_memory_config(out, decode_out_memory_config)
    pc = prefill_progcfg_fn(seq, prefill_k, weight.shape[-1])
    return ttnn.linear(
        x, weight, compute_kernel_config=compute_cfg, program_config=pc, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def replicate(torch_tensor, mesh, cache_path, dtype=ttnn.bfloat16):
    """Small tensor (norm/bias) -> replicated on every device."""
    if torch_tensor.dim() == 1:
        torch_tensor = torch_tensor.unsqueeze(0).unsqueeze(0)
    elif torch_tensor.dim() == 2:
        torch_tensor = torch_tensor.unsqueeze(0)
    return ttnn.as_tensor(
        torch_tensor.to(torch.bfloat16),
        dtype=dtype,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cache_file_name=cache_path,
    )


def shard_small(torch_tensor, mesh, cache_path, dim=-1, dtype=ttnn.bfloat16):
    """Small per-head tensor (conv taps, A_log, dt_bias) -> sharded."""
    if torch_tensor.dim() == 1:
        torch_tensor = torch_tensor.unsqueeze(0).unsqueeze(0)
    elif torch_tensor.dim() == 2:
        torch_tensor = torch_tensor.unsqueeze(0)
    return ttnn.as_tensor(
        torch_tensor.to(torch.bfloat16),
        dtype=dtype,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=dim),
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cache_file_name=cache_path,
    )


def replicate_kv_weight(weight, n_kv_heads, tp, head_dim):
    """Replicate KV weight so each device gets >=1 head. No-op when tp <= n_kv_heads."""
    if tp <= n_kv_heads:
        return weight
    chunks = weight.reshape(n_kv_heads, head_dim, -1)
    parts = []
    for d in range(tp):
        kv_idx = (d * n_kv_heads) // tp
        parts.append(chunks[kv_idx])
    return torch.cat(parts, dim=0).reshape(tp * head_dim, -1)


# FP8 dequantization
def dequant_fp8_block(weight_fp8, scale_inv, block_size=128):
    """Dequantize a block-wise FP8 weight tensor to bfloat16."""
    out_f, in_f = weight_fp8.shape
    weight_bf16 = weight_fp8.to(torch.bfloat16).reshape(out_f // block_size, block_size, in_f // block_size, block_size)
    weight_bf16 = weight_bf16 * scale_inv[:, None, :, None].to(torch.bfloat16)
    return weight_bf16.reshape(out_f, in_f)


# Weight-prep (reorder HF weights for per-device sharding)
def prepare_attn_qkv(q_w, k_w, v_w, qg_per, kv_per, tp):
    """Fuse attn q+gate/k/v for column-parallel shard: each device gets [qg_d|k_d|v_d].

    q_w: [n_heads*head_dim*2, in]; k_w/v_w: [n_kv_heads*head_dim, in].
    qg_per/kv_per: per-device out block sizes."""
    parts = []
    for d in range(tp):
        parts.append(q_w[d * qg_per : (d + 1) * qg_per, :])
        parts.append(k_w[d * kv_per : (d + 1) * kv_per, :])
        parts.append(v_w[d * kv_per : (d + 1) * kv_per, :])
    return torch.cat(parts, dim=0)


def prepare_attn_qkv_deint(q_w, k_w, v_w, nh_local, hd, kv_per, tp):
    """Like prepare_attn_qkv but de-interleaves [q,g] per head -> [all_q|all_gate|k|v] per device.

    Avoids prefill relayout in _make_heads (column perm only; numerically identical).
    q_w: [nh_total*hd*2, in]; nh_local/kv_per: per-device block sizes."""
    hd2 = hd * 2
    parts = []
    for d in range(tp):
        base = d * nh_local * hd2
        q_rows = [q_w[base + h * hd2 : base + h * hd2 + hd, :] for h in range(nh_local)]
        g_rows = [q_w[base + h * hd2 + hd : base + h * hd2 + hd2, :] for h in range(nh_local)]
        # Per-device layout [all_q | k | v | all_gate]: q/k/v contiguous so _make_heads* can hand
        # the fused q|k|v block straight to nlp_create_qkv_heads (no re-concat); gate trails, applied
        # post-SDPA. (Column perm only; numerically identical to [q|gate|k|v].)
        parts.append(torch.cat(q_rows, dim=0))  # all_q
        parts.append(k_w[d * kv_per : (d + 1) * kv_per, :])
        parts.append(v_w[d * kv_per : (d + 1) * kv_per, :])
        parts.append(torch.cat(g_rows, dim=0))  # all_gate (last)
    return torch.cat(parts, dim=0)


def prepare_gdn_qkv(qkv_w, key_dim, value_dim, nk, dk, nv, dv, tp):
    """Interleave GDN Q/K/V heads for row-parallel shard (contiguous q/k/v block per device).

    qkv_w: [key_dim*2 + value_dim, hidden]."""
    q_part = qkv_w[:key_dim, :]
    k_part = qkv_w[key_dim : 2 * key_dim, :]
    v_part = qkv_w[2 * key_dim :, :]

    q_per = nk // tp
    v_per = nv // tp
    shards = []
    for s in range(tp):
        q_s = q_part[s * q_per * dk : (s + 1) * q_per * dk, :]
        k_s = k_part[s * q_per * dk : (s + 1) * q_per * dk, :]
        v_s = v_part[s * v_per * dv : (s + 1) * v_per * dv, :]
        shards.append(torch.cat([q_s, k_s, v_s], dim=0))
    return torch.cat(shards, dim=0)


def prepare_conv_taps(conv_w, key_dim, nk, dk, nv, dv, kernel_size, tp):
    """Split fused conv1d into kernel taps, reordered to match prepare_gdn_qkv grouping."""
    cw = conv_w.float()
    q_per = nk // tp
    v_per = nv // tp
    taps = []
    for j in range(kernel_size):
        tap = cw[:, 0, j]
        q_tap = tap[:key_dim]
        k_tap = tap[key_dim : 2 * key_dim]
        v_tap = tap[2 * key_dim :]
        shards = []
        for s in range(tp):
            q_s = q_tap[s * q_per * dk : (s + 1) * q_per * dk]
            k_s = k_tap[s * q_per * dk : (s + 1) * q_per * dk]
            v_s = v_tap[s * v_per * dv : (s + 1) * v_per * dv]
            shards.append(torch.cat([q_s, k_s, v_s]))
        taps.append(torch.cat(shards))
    return taps


# ep2 QWEN36_CCL_AR=1 (default off; TP decode only): keep the residual stream REPLICATED (full width on every
# device, in the decode norm's width-sharded L1 layout) instead of fractured. Each row-parallel output then needs ONE
# all-reduce (ttnn.experimental.all_reduce_async, the one-shot L1 all-reduce with a persistent buffer) instead of a
# reduce-scatter here plus an all-gather before the next norm: 2 CCLs per layer instead of 4. Same sums (a + b of
# the two partials, then the residual add, then the norm on the full width), so the logits should not change.
import contextlib as _contextlib
import os as _os

_AR = {"on": False, "ring_mc": None}


def ar_ring(t):
    """ep2 QWEN36_AR_RING: a row-parallel decode output in the ring residual layout (the prefetched matmuls
    write it there already; the plain ones of the skipped eager frame are converted, so both frames match)."""
    mc = _AR["ring_mc"]
    if not _AR["on"] or mc is None or t.memory_config() == mc:
        return t
    r = ttnn.to_memory_config(t, mc)
    ttnn.deallocate(t)
    return r


def ccl_ar_enabled():
    return _os.environ.get("QWEN36_CCL_AR") == "1"


def ar_active():
    return _AR["on"]


@_contextlib.contextmanager
def ar_decode(on=True):
    prev = _AR["on"]
    _AR["on"] = bool(on)
    try:
        yield
    finally:
        _AR["on"] = prev


class DecodeAllReduce:
    """One-shot all-reduce of a decode partial [1,1,B,dim] into the replicated residual layout (res_mc).

    Persistent L1 buffers (one per dtype, width-sharded on res_mc's grid, ring_size x the output shard) and two
    global semaphores, cycled per call (the kernel resets its semaphore after the wait). Built before any trace
    capture (model __init__)."""

    def __init__(self, mesh, tt_ccl, args, res_mc):
        self.mesh, self.tt_ccl, self.args, self.res_mc = mesh, tt_ccl, args, res_mc
        self.nd = mesh.get_num_devices()
        if self.nd == 1:  # df1c TP1: no buffers, semaphores or links
            self.rows = res_mc.shard_spec.shape[0]
            self.mcs = {}
            self.impl = "solo"
            self.logged = set()
            return
        spec = res_mc.shard_spec
        self.grid = spec.grid
        h, w = spec.shape[0], spec.shape[1]
        self.rows = h  # widest decode rows the residual grid serves (Stage A2: one config per tile row below)
        ncores = spec.grid.num_cores()
        buf_mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(spec.grid, [h, w * self.nd], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.dts = [ttnn.bfloat16] + ([ttnn.float32] if _os.environ.get("QWEN36_CCL_AR_F32BUF", "0") == "1" else [])
        if _os.environ.get("QWEN36_CCL_AR_IMPL", "ar") != "ar" or self.nd % 2 == 1:  # ep5 tp3: odd mesh -> ag
            self.dts = []
        # Stage A2 (r64b): one buffer per decode width actually served (a width-sharded buffer's height must match
        # the partial's tile-padded rows: a 64-slot model still gets 1..32-row steps from vLLM's bucketing).
        self.bufs = {}
        self.mcs = {}
        self._mc0 = res_mc
        self._buf0 = buf_mc

        def _mk(rows):
            hh = TILE_SIZE * max(1, -(-int(rows) // TILE_SIZE))
            if hh in self.mcs:
                return
            mc = self._mc0 if hh == h else ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(spec.grid, [hh, w], ttnn.ShardOrientation.ROW_MAJOR),
            )
            bmc = self._buf0 if hh == h else ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(spec.grid, [hh, w * self.nd], ttnn.ShardOrientation.ROW_MAJOR),
            )
            self.mcs[hh] = mc
            self.bufs[hh] = {
                str(dt): ttnn.from_torch(
                    torch.zeros(1, 1, hh, w * self.nd * ncores),
                    device=mesh,
                    layout=ttnn.TILE_LAYOUT,
                    dtype=dt,
                    memory_config=bmc,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                )
                for dt in self.dts
            }

        self._mk = _mk
        _mk(h)  # the widest width, built before any trace capture (as before)
        self.sems = (
            [ttnn.create_global_semaphore(mesh, tt_ccl.sub_device_crs, 0) for _ in range(2)] if self.dts else []
        )
        self.i = 0
        nl = _os.environ.get("QWEN36_CCL_AR_LINKS")
        self.num_links = int(nl) if nl else tt_ccl.get_num_links(1)
        self.fp32acc = _os.environ.get("QWEN36_CCL_AR_FP32ACC", "0") == "1"
        self.noc1 = _os.environ.get("QWEN36_CCL_AR_NOC1", "0") == "1"
        # QWEN36_CCL_AR_IMPL: ar (default: all_reduce_async, persistent buffer) | ag (all_gather_async + local add)
        self.impl = _os.environ.get("QWEN36_CCL_AR_IMPL", "ar")
        if self.impl == "ar" and self.nd % 2 == 1:  # ep5 tp3: all_reduce_async needs an even ring
            self.impl = "ag"
        nl = _os.environ.get("QWEN36_CCL_AR_AG_LINKS")
        self.ag_links = int(nl) if nl else tt_ccl.get_num_links(1)
        self.logged = set()

    def _ag_split(self, partial, tag):
        """ep5 tp3: rows > QWEN36_AR_ODD_SPLIT (32): one gather + sum per 32-row tile row, stacked (the odd-mesh gather of
        a 2-tile-row partial hung the 1x3 mesh)."""
        step = int(_os.environ.get("QWEN36_AR_ODD_SPLIT", "32"))
        B, N = int(partial.shape[-2]), int(partial.shape[-1])
        pi = partial
        if pi.is_sharded():
            pi = ttnn.sharded_to_interleaved(partial, ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(partial)
        outs = []
        for r0 in range(0, B, step):
            r1 = min(B, r0 + step)
            piece = ttnn.slice(pi, [0, 0, r0, 0], [1, 1, r1, N], memory_config=ttnn.L1_MEMORY_CONFIG)
            outs.append(self._ag_sum(piece, tag, out_mc=ttnn.L1_MEMORY_CONFIG))
        ttnn.deallocate(pi)
        out = ttnn.concat(outs, dim=2, memory_config=ttnn.L1_MEMORY_CONFIG)
        for o in outs:
            ttnn.deallocate(o)
        res = ttnn.to_memory_config(out, self._width_mc(B))
        ttnn.deallocate(out)
        return res

    def _ag_sum(self, partial, tag, out_mc=None):
        """QWEN36_CCL_AR_IMPL=ag: the stock all_gather_async (barrier semaphore, no persistent buffer) stacks the
        two partials on dim 1, ttnn.add(p0, p1) writes the sum in the residual layout."""
        shape = list(partial.shape)
        if self.nd % 2 == 1 and _os.environ.get("QWEN36_ODD_AG", "stock") == "stock":  # ep5 tp3
            g = ttnn.all_gather(partial, dim=1, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(partial)
            B, N = shape[-2], shape[-1]
            mc = out_mc if out_mc is not None else self._width_mc(B)
            return self._ag_sum_n(g, B, N, mc)
        g = ttnn.experimental.all_gather_async(
            partial,
            persistent_output_buffer=None,
            dim=1,
            multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(),
            num_links=self.ag_links,
            topology=self.args.ccl_topology(),
            memory_config=ttnn.L1_MEMORY_CONFIG,
            barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(),
            chunks_per_sync=10,
            num_workers_per_link=2,
            num_buffers_per_channel=2,
        )
        ttnn.deallocate(partial)
        B, N = shape[-2], shape[-1]
        if self.nd == 2:
            g0 = ttnn.slice(g, [0, 0, 0, 0], [1, 1, B, N], memory_config=ttnn.L1_MEMORY_CONFIG)
            g1 = ttnn.slice(g, [0, 1, 0, 0], [1, 2, B, N], memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(g)
            out = ttnn.add(g0, g1, memory_config=self.res_mc)
            ttnn.deallocate(g0)
            ttnn.deallocate(g1)
            return out
        # ep5 tp3: n partials, summed in mesh order into the residual layout of this width
        mc = out_mc if out_mc is not None else self._width_mc(B)
        return self._ag_sum_n(g, B, N, mc)

    def _ag_sum_n(self, g, B, N, mc):
        acc = ttnn.slice(g, [0, 0, 0, 0], [1, 1, B, N], memory_config=ttnn.L1_MEMORY_CONFIG)
        for d in range(1, self.nd):
            gd = ttnn.slice(g, [0, d, 0, 0], [1, d + 1, B, N], memory_config=ttnn.L1_MEMORY_CONFIG)
            nxt = ttnn.add(acc, gd, memory_config=mc if d == self.nd - 1 else ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(acc)
            ttnn.deallocate(gd)
            acc = nxt
        ttnn.deallocate(g)
        return acc

    def _width_mc(self, rows):
        """ep5 tp3: the replicated residual layout for `rows` decode rows (width-sharded on res_mc's grid)."""
        hh = TILE_SIZE * max(1, -(-int(rows) // TILE_SIZE))
        mc = self.mcs.get(hh)
        if mc is None:
            spec = self.res_mc.shard_spec
            mc = self.res_mc if hh == spec.shape[0] else ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                ttnn.ShardSpec(spec.grid, [hh, spec.shape[1]], ttnn.ShardOrientation.ROW_MAJOR))
            self.mcs[hh] = mc
        return mc

    def __call__(self, partial, tag=""):
        if self.impl == "solo":  # df1c TP1
            rows = partial.shape[-2]
            hh = TILE_SIZE * max(1, -(-int(rows) // TILE_SIZE))
            mc = self.mcs.get(hh)
            if mc is None:
                spec = self.res_mc.shard_spec
                mc = self.res_mc if hh == spec.shape[0] else ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                    ttnn.ShardSpec(spec.grid, [hh, spec.shape[1]], ttnn.ShardOrientation.ROW_MAJOR))
                self.mcs[hh] = mc
            if partial.memory_config() == mc:
                return partial
            out = ttnn.to_memory_config(partial, mc)
            ttnn.deallocate(partial)
            return out
        if self.impl == "ag":
            if tag not in self.logged:
                self.logged.add(tag)
                from loguru import logger

                logger.info(
                    f"ep2 QWEN36_CCL_AR {tag}: partial {partial.dtype} {list(partial.shape)} "
                    f"{partial.memory_config().buffer_type} -> all_gather_async(dim 1) + fast_reduce_nc, links={self.ag_links}"
                )
            _sp = int(_os.environ.get("QWEN36_AR_ODD_SPLIT", "32"))
            if self.nd % 2 == 1 and _sp > 0 and int(partial.shape[-2]) > _sp:
                return self._ag_split(partial, tag)
            return self._ag_sum(partial, tag)
        p = partial
        rows = p.shape[-2]
        hh = TILE_SIZE * max(1, -(-int(rows) // TILE_SIZE))
        if hh not in self.mcs:
            self._mk(rows)  # first step of this width (before that bucket's trace capture)
        res_mc = self.mcs[hh]
        if not _dm.decode_rows(rows, "tp.decode_ar") or rows > self.rows:
            raise RuntimeError(
                f"QWEN36_CCL_AR {tag}: {rows} rows do not fit the {self.rows}-row residual grid "
                f"(decode step={_dm.active()}, max_rows={_dm.max_rows()}); a wider grid is Stage A2"
            )
        if p.memory_config() != res_mc:
            p = ttnn.to_memory_config(partial, res_mc)
            ttnn.deallocate(partial)
        buf = self.bufs[hh].get(str(p.dtype))
        if buf is None:
            raise RuntimeError(f"QWEN36_CCL_AR: no buffer for {p.dtype} ({tag}); set QWEN36_CCL_AR_F32BUF=1")
        if tag not in self.logged:
            self.logged.add(tag)
            from loguru import logger

            logger.info(
                f"ep2 QWEN36_CCL_AR {tag}: partial {partial.dtype} {list(partial.shape)} "
                f"{partial.memory_config().buffer_type} -> all_reduce_async links={self.num_links} fp32acc={self.fp32acc}"
            )
        out = ttnn.experimental.all_reduce_async(
            p,
            buf,
            cluster_axis=1,
            mesh_device=self.mesh,
            multi_device_global_semaphore=self.sems[self.i],
            memory_config=res_mc,
            topology=self.args.ccl_topology(),
            num_links=self.num_links,
            fp32_dest_acc=self.fp32acc,
            use_noc1_only=self.noc1,
        )
        self.i ^= 1
        ttnn.deallocate(p)
        return out


def ar_partial_mc():
    """Decode row-parallel out-proj output: DRAM for the reduce-scatter (as before); L1 under QWEN36_CCL_AR (the
    all-reduce reads L1 width-sharded, so the partial is resharded L1 -> L1 instead of DRAM -> L1)."""
    if _AR["on"] and _os.environ.get("QWEN36_CCL_AR_PL1", "1") == "1":
        return ttnn.L1_MEMORY_CONFIG
    return ttnn.DRAM_MEMORY_CONFIG


def decode_all_reduce(partial, tt_ccl, tag=""):
    """Row-parallel decode output -> replicated sum (QWEN36_CCL_AR), via the DecodeAllReduce on tt_ccl."""
    return tt_ccl._qwen36_ar(partial, tag)


def pf_rs4_enabled():
    return os.environ.get("QWEN36_PF_RS4", "0") == "1"


def prefill_reduce_scatter(x, mesh, tt_ccl, topology, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """pf4 QWEN36_PF_RS4=1: the prefill reduce-scatter (dim 3, 2 cards) of tt_all_reduce on all 4 ethernet links
    (tt_ccl.get_num_links gives 2) with 2 workers per link, chunks_per_sync 8, 4 buffers per channel. Same sum per
    element (a + b), so bit-identical (dev bench pf4/rs_bench.py: fp32 [2048, 5120] 0.53 -> 0.29 ms, bf16 0.34 -> 0.17).
    Falls back to tt_all_reduce when off, for sharded inputs or other meshes."""
    from models.tt_transformers.tt.ccl import tt_all_reduce

    # ep5 tp4 QWEN36_PF_RS_TUNE4=1 (default): on a 1x4 mesh the same reduce_scatter_minimal_async with more workers per
    # link (QWEN36_PF_RS_WORKERS, default 8): bit-identical output, dev bench rs_bench.py bf16 [2048, 5120] 0.367 -> 0.222 ms
    if (list(mesh.shape) == [1, 4] and os.environ.get("QWEN36_PF_RS_TUNE4", "1") == "1" and not x.is_sharded()
            and not _dm.decode_rows(x.shape[-2], "tp.prefill_rs")):
        s = x.shape
        if s[0] != 1 or s[1] != 1:
            x = ttnn.reshape(x, (1, 1, s[-4] * s[-3] * s[-2] if len(s) == 4 else s[-3] * s[-2], s[-1]))
        out = ttnn.experimental.reduce_scatter_minimal_async(
            x, persistent_output_buffers=None, dim=3,
            multi_device_global_semaphore=tt_ccl.get_and_cycle_rs_semaphore_handles(),
            barrier_semaphore=tt_ccl.get_and_cycle_barrier_semaphore_handle(),
            num_links=int(os.environ.get("QWEN36_PF_RS_LINKS4", "2")), memory_config=memory_config,
            intermediate_memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=topology,
            chunks_per_sync=int(os.environ.get("QWEN36_PF_RS_CHUNKS", "8")),
            num_workers_per_link=int(os.environ.get("QWEN36_PF_RS_WORKERS", "8")),
            num_buffers_per_channel=int(os.environ.get("QWEN36_PF_RS_BUFS", "4")))
        x.deallocate(True)
        return out
    if not pf_rs4_enabled() or x.is_sharded() or list(mesh.shape) != [1, 2] or _dm.decode_rows(x.shape[-2], "tp.prefill_rs"):
        return tt_all_reduce(x, mesh, tt_ccl, cluster_axis=0, dim=3, topology=topology, memory_config=memory_config,
                             **({"dtype": ttnn.float32} if x.dtype == ttnn.float32 else {}))
    s = x.shape
    if s[0] != 1 or s[1] != 1:
        x = ttnn.reshape(x, (1, 1, s[-4] * s[-3] * s[-2] if len(s) == 4 else s[-3] * s[-2], s[-1]))
    if os.environ.get("QWEN36_PF_RS_L1") == "1":  # pf5: prefill RS output in L1 (consumed by the residual add next)
        memory_config = ttnn.L1_MEMORY_CONFIG
    out = ttnn.experimental.reduce_scatter_minimal_async(
        x, persistent_output_buffers=None, dim=3,
        multi_device_global_semaphore=tt_ccl.get_and_cycle_rs_semaphore_handles(),
        barrier_semaphore=tt_ccl.get_and_cycle_barrier_semaphore_handle(),
        num_links=int(os.environ.get("QWEN36_PF_RS4_LINKS", "4")), memory_config=memory_config,
        intermediate_memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=topology,
        chunks_per_sync=8, num_workers_per_link=2, num_buffers_per_channel=4)
    x.deallocate(True)
    return out


def trim_dim(t, dim):
    """ep5 tp3: slice a row-parallel prefill partial back to the model width (ring-only N padding is zeros)."""
    n = int(t.shape[-1])
    if n <= int(dim):
        return t
    sh = list(t.shape)
    out = ttnn.slice(t, [0] * len(sh), sh[:-1] + [int(dim)], memory_config=t.memory_config())
    ttnn.deallocate(t)
    return out
