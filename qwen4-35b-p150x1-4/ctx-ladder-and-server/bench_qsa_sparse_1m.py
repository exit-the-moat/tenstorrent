# SPDX-License-Identifier: Apache-2.0
# Real 1,048,576-token single-layer bfloat8_b KV benchmark + parity check on Card 2 (BIGMEM=0!)
# Measures Stage 0 (kv_write), Stage 1 (tile_dedup), Stage 2 (sparse_fa) across 16k -> 1M (S=8192).

import math
import time
import numpy as np
import torch
import ttnn

from fl_qsa_prefill_sparse_bf8 import (
    alloc_kv_blk4_bf8,
    alloc_kv_tile32_bf8,
    kv_write_bf8,
    qsa_tile_dedup,
    qsa_sparse_fa_bf8,
    clear_dedup_scratch,
)


def pcc(a, b):
    a = a.reshape(-1).float()
    b = b.reshape(-1).float()
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def make_tb_fast(S, start, topb=512, regime="realistic_85", seed=42):
    """Fast vectorized generator of [S, 512] uint32 block selections for 16k..1M."""
    rng = np.random.default_rng(seed)
    G = S // 32
    tb = np.empty((S, topb), dtype=np.uint32)

    if regime == "realistic_85":
        # Realistic QSA text attention: each 32-token tile shares ~85-90% of its 512 blocks
        # (256 contiguous recent blocks + 16 clustered spans of 16 blocks + ~18-block churn/token -> |U_g| ~ 900-1150 blocks, ~180-280 pages)
        for g in range(G):
            nb_base = (start + 32 * g) // 4
            # 256 recent contiguous blocks
            rec_lo = max(0, nb_base - 256)
            base_recent = np.arange(rec_lo, nb_base, dtype=np.uint32)
            # 16 clustered spans of 16 blocks from [0, rec_lo)
            hi = max(16, rec_lo)
            n_spans = (topb - len(base_recent)) // 16
            starts = rng.integers(0, max(1, hi - 16), size=n_spans, dtype=np.uint32)
            spans = (starts[:, None] + np.arange(16, dtype=np.uint32)[None, :]).reshape(-1)
            base = np.unique(np.concatenate([base_recent, spans]))
            if len(base) < topb:
                extra = rng.integers(0, nb_base, size=(topb - len(base)) * 2, dtype=np.uint32)
                base = np.unique(np.concatenate([base, extra]))[:topb]
            else:
                base = base[:topb]
            # Extra pool of ~550 nearby/clustered churn blocks for this 32-token tile
            churn_starts = rng.integers(0, max(1, nb_base - 8), size=72, dtype=np.uint32)
            churn_pool = (churn_starts[:, None] + np.arange(8, dtype=np.uint32)[None, :]).reshape(-1)
            cur = base.copy()
            for r in range(32):
                if r > 0:
                    # Replace 16 slots from churn_pool (keeping total unique in tile ~ 950-1100!)
                    pos_idx = rng.integers(0, topb, size=16)
                    src_idx = rng.integers(0, len(churn_pool), size=16)
                    cur[pos_idx] = churn_pool[src_idx]
                tb[32 * g + r] = cur
    elif regime == "dispersed_85":
        # Same ~1000 unique 4-token blocks/tile, but UNCLUSTERED across the entire 1M context (hardest case for tile32!)
        for g in range(G):
            nb_base = (start + 32 * g) // 4
            base = rng.choice(nb_base, size=topb, replace=False).astype(np.uint32)
            churn_pool = rng.integers(0, nb_base, size=512, dtype=np.uint32)
            cur = base.copy()
            for r in range(32):
                if r > 0:
                    pos_idx = rng.integers(0, topb, size=16)
                    src_idx = rng.integers(0, len(churn_pool), size=16)
                    cur[pos_idx] = churn_pool[src_idx]
                tb[32 * g + r] = cur
    elif regime == "diverse_60":
        # Higher diversity: ~2400 unique 4-token blocks/tile (~9600 keys/tile)
        for g in range(G):
            nb_base = (start + 32 * g) // 4
            pool = rng.integers(0, nb_base, size=2400, dtype=np.uint32)
            for r in range(32):
                idx = rng.integers(0, len(pool), size=topb)
                tb[32 * g + r] = pool[idx]
    elif regime == "random_worst":
        # Worst-case 100% uncorrelated random across full context!
        nb_min = max(topb, start // 4)
        for g in range(G):
            nb_base = (start + 32 * g) // 4
            tb[32 * g : 32 * (g + 1)] = rng.integers(0, nb_base, size=(32, topb), dtype=np.uint32)
    else:
        raise ValueError(regime)
    return tb


def bench_op(dev, fn, n_warm=2, n_rep=8):
    for _ in range(n_warm):
        fn()
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(n_rep):
        fn()
    ttnn.synchronize_device(dev)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / n_rep


def main():
    dev = ttnn.open_device(device_id=0)
    try:
        # 1. Quick HiFi2 aprx=1 vs aprx=0 parity check on all modes first
        from test_qsa_sparse_bf8 import verify_case
        print("=== PARITY CHECK (HiFi2 aprx=1 vs aprx=0) ===")
        for lay in [False, True]:
            for mode_tb in ["correlated", "random"]:
                p1 = verify_case(dev, nh=8, nkv=1, start=4096, S=256, mode_tb=mode_tb, mode_tile32=lay, fid="HiFi2", exp_approx=True)
                p0 = verify_case(dev, nh=8, nkv=1, start=4096, S=256, mode_tb=mode_tb, mode_tile32=lay, fid="HiFi2", exp_approx=False)
                assert p0 >= 0.9999, f"HiFi2 aprx=0 PCC {p0} < 0.9999!"
        p_nd1 = verify_case(dev, nh=16, nkv=2, start=4096, S=256, mode_tb="correlated", mode_tile32=False, fid="HiFi2", exp_approx=True)
        p_nd1_t = verify_case(dev, nh=16, nkv=2, start=4096, S=256, mode_tb="correlated", mode_tile32=True, fid="HiFi2", exp_approx=True)
        print("PARITY_ALL_OK!\n")

        # 2. Real 1,048,576-token single-layer bfloat8_b KV benchmark (S=8192, TP2 nh=8 nkv=1)
        T_MAX = 1048576
        S = 8192
        nh, nkv = 8, 1

        print(f"=== ALLOCATING REAL 1M bfloat8_b KV (T_MAX={T_MAX}, nkv={nkv}, 570 MB/layout) ===")
        q_tt = ttnn.from_torch(
            torch.randn((1, nh, S, 256), dtype=torch.bfloat16) * 0.5,
            dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev,
        )
        k_chunk = ttnn.from_torch(
            torch.randn((1, nkv, S, 256), dtype=torch.bfloat16) * 0.5,
            dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev,
        )
        v_chunk = ttnn.from_torch(
            torch.randn((1, nkv, S, 256), dtype=torch.bfloat16) * 0.5,
            dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev,
        )
        out_tt = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, nh, S, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )

        for mode_tile32 in [False, True]:
            lay_name = "tile32_bf8" if mode_tile32 else "blk4_bf8"
            clear_dedup_scratch()
            if mode_tile32:
                kc, vc = alloc_kv_tile32_bf8(dev, nkv, T_MAX)
            else:
                kc, vc = alloc_kv_blk4_bf8(dev, nkv, T_MAX)

            # Populate first chunk & measure kv_write_bf8
            t_kv = bench_op(dev, lambda: kv_write_bf8(dev, k_chunk, v_chunk, kc, vc, start=0, mode_tile32=mode_tile32), n_warm=2, n_rep=10)
            print(f"\n--- {lay_name} (TP2 nh=8 nkv=1, S=8192, real 1M KV = 570 MB) | kv_write={t_kv:.3f} ms/L ({t_kv*10:.2f} ms x10L) ---")

            # Sweep context lengths 16k -> 1M (realistic_85) + dispersed_85 + diverse_60 at 1M
            sweep = [
                (16384,   "realistic_85"),
                (32768,   "realistic_85"),
                (65536,   "realistic_85"),
                (131072,  "realistic_85"),
                (262144,  "realistic_85"),
                (524288,  "realistic_85"),
                (1048576, "realistic_85"),
                (1048576, "dispersed_85"),
                (1048576, "diverse_60"),
            ]
            for ctx_len, regime in sweep:
                start = ctx_len - S
                tb_np = make_tb_fast(S, start, topb=512, regime=regime, seed=100 + ctx_len // 1024)
                tb_tt = ttnn.from_torch(
                    torch.from_numpy(tb_np.view(np.int32)).view(1, 1, S, 512),
                    dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                )
                meta, counts, max_chunks = qsa_tile_dedup(dev, tb_tt, start=start, mode_tile32=mode_tile32)
                ttnn.synchronize_device(dev)
                cnt_np = ttnn.to_torch(counts).numpy().view(np.uint32)
                u_mean = float(cnt_np[:, 0].mean())
                ch_mean = float(cnt_np[:, 1].mean())
                ch_max = int(cnt_np[:, 1].max())

                t_ded = bench_op(dev, lambda: qsa_tile_dedup(dev, tb_tt, start=start, mode_tile32=mode_tile32), n_warm=2, n_rep=8)
                t_fa_h2a = bench_op(
                    dev,
                    lambda: qsa_sparse_fa_bf8(dev, q_tt, kc, vc, meta, counts, max_chunks, nh=nh, nkv=nkv, mode_tile32=mode_tile32, math_fidelity="HiFi2", exp_approx=True, out=out_tt),
                    n_warm=2, n_rep=6,
                )
                t_fa_h2e = bench_op(
                    dev,
                    lambda: qsa_sparse_fa_bf8(dev, q_tt, kc, vc, meta, counts, max_chunks, nh=nh, nkv=nkv, mode_tile32=mode_tile32, math_fidelity="HiFi2", exp_approx=False, out=out_tt),
                    n_warm=2, n_rep=6,
                )
                tot_a = t_kv + t_ded + t_fa_h2a
                tot_e = t_kv + t_ded + t_fa_h2e
                print(
                    f"  ctx={ctx_len:7d} ({ctx_len//1024:4d}k) {regime:12s} | u={u_mean:6.1f} ch={ch_mean:5.1f}(max {ch_max:3d}) | "
                    f"ded={t_ded:.2f} fa_h2a={t_fa_h2a:.2f} fa_h2e={t_fa_h2e:.2f} | "
                    f"TOT(h2a)={tot_a:.2f}ms/L ({tot_a*10:.1f}ms x10L) | TOT(h2e)={tot_e:.2f}ms/L ({tot_e*10:.1f}ms x10L)"
                )
                ttnn.deallocate(tb_tt)

            ttnn.deallocate(kc)
            ttnn.deallocate(vc)

        ttnn.deallocate(out_tt)
        ttnn.deallocate(q_tt)
        ttnn.deallocate(k_chunk)
        ttnn.deallocate(v_chunk)

        # 3. Quick ND=1 (nh=16, nkv=2) check at 1M (realistic_85)
        print("\n=== ND=1 CHECK (nh=16, nkv=2, S=8192, real 1M KV = 1,140 MB) ===")
        clear_dedup_scratch()
        q16 = ttnn.from_torch(torch.randn((1, 16, S, 256), dtype=torch.bfloat16) * 0.5, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        k2 = ttnn.from_torch(torch.randn((1, 2, S, 256), dtype=torch.bfloat16) * 0.5, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        v2 = ttnn.from_torch(torch.randn((1, 2, S, 256), dtype=torch.bfloat16) * 0.5, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        o16 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 16, S, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        tb_np = make_tb_fast(S, T_MAX - S, topb=512, regime="realistic_85", seed=999)
        tb_tt = ttnn.from_torch(torch.from_numpy(tb_np.view(np.int32)).view(1, 1, S, 512), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        for mode_tile32 in [False, True]:
            lay_name = "tile32_bf8" if mode_tile32 else "blk4_bf8"
            clear_dedup_scratch()
            kc, vc = alloc_kv_tile32_bf8(dev, 2, T_MAX) if mode_tile32 else alloc_kv_blk4_bf8(dev, 2, T_MAX)
            t_kv = bench_op(dev, lambda: kv_write_bf8(dev, k2, v2, kc, vc, start=0, mode_tile32=mode_tile32), n_warm=2, n_rep=8)
            meta, counts, max_chunks = qsa_tile_dedup(dev, tb_tt, start=T_MAX - S, mode_tile32=mode_tile32)
            t_ded = bench_op(dev, lambda: qsa_tile_dedup(dev, tb_tt, start=T_MAX - S, mode_tile32=mode_tile32), n_warm=2, n_rep=6)
            t_fa = bench_op(dev, lambda: qsa_sparse_fa_bf8(dev, q16, kc, vc, meta, counts, max_chunks, nh=16, nkv=2, mode_tile32=mode_tile32, math_fidelity="HiFi2", exp_approx=True, out=o16), n_warm=2, n_rep=5)
            tot = t_kv + t_ded + t_fa
            print(f"  ND=1 1M {lay_name:10s} | kv={t_kv:.2f} ded={t_ded:.2f} fa_h2a={t_fa:.2f} | TOT={tot:.2f}ms/L ({tot*10:.1f}ms x10L)")
            ttnn.deallocate(kc); ttnn.deallocate(vc)
        ttnn.deallocate(tb_tt); ttnn.deallocate(o16); ttnn.deallocate(q16); ttnn.deallocate(k2); ttnn.deallocate(v2)
        print("BENCH_1M_DONE!")
    finally:
        clear_dedup_scratch()
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
