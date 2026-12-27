# SPDX-License-Identifier: Apache-2.0
# Final verification on Card 2 (BIGMEM=0):
#   1. Realistic peaked attention logits parity (blk4 & tile32, HiFi2 aprx=1 & aprx=0)
#   2. Exact 1M boundary parity (start=1,048,320 -> T_end=1,048,576, exact tail causality pos%4 in 0..3)
#   3. Worst-case 100% random uncorrelated 1M stress test (S=8192, start=1,040,384, ~15,800 unique blocks/tile!)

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
from test_qsa_sparse_bf8 import pcc, make_tb, ref_qsa_fp32


def test_peaked_parity(dev):
    print("=== 1. REALISTIC PEAKED-LOGIT PARITY (simulating sharp Qwen4 attention) ===")
    nh, nkv, start, S = 8, 1, 4096, 256
    T_end = start + S
    torch.manual_seed(321)
    k_src = torch.randn((1, nkv, T_end, 256), dtype=torch.bfloat16) * 1.2
    v_src = torch.randn((1, nkv, T_end, 256), dtype=torch.bfloat16) * 0.8
    q_src = torch.randn((1, nh, S, 256), dtype=torch.bfloat16) * 1.2
    # Inject strong attention sinks / needle keys (matching real NIAH/Qwen4!)
    for r in range(S):
        k_src[0, 0, (r * 13) % start, :] += q_src[0, r % nh, r, :] * 1.5
    q_tt = ttnn.from_torch(q_src, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    k_tt = ttnn.from_torch(k_src, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    v_tt = ttnn.from_torch(v_src, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    q_q = ttnn.to_torch(q_tt)[0].float()
    k_q = ttnn.to_torch(k_tt)[0].float()
    v_q = ttnn.to_torch(v_tt)[0].float()

    tb_np = make_tb(S, start, T_end // 4, topb=512, mode="correlated", seed=55)
    tb_tt = ttnn.from_torch(torch.from_numpy(tb_np.view(np.int32)).view(1, 1, S, 512), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    out_ref = ref_qsa_fp32(q_q, k_q, v_q, tb_np, start=start)

    for mode_tile32 in [False, True]:
        clear_dedup_scratch()
        kc, vc = alloc_kv_tile32_bf8(dev, nkv, T_end) if mode_tile32 else alloc_kv_blk4_bf8(dev, nkv, T_end)
        kv_write_bf8(dev, k_tt, v_tt, kc, vc, start=0, mode_tile32=mode_tile32)
        meta, counts, max_chunks = qsa_tile_dedup(dev, tb_tt, start=start, mode_tile32=mode_tile32)
        for aprx in [True, False]:
            out_tt = qsa_sparse_fa_bf8(dev, q_tt, kc, vc, meta, counts, max_chunks, nh=nh, nkv=nkv, mode_tile32=mode_tile32, math_fidelity="HiFi2", exp_approx=aprx)
            ttnn.synchronize_device(dev)
            out_got = ttnn.to_torch(out_tt)[0].float()
            vp = pcc(out_got, out_ref)
            md = float((out_got - out_ref).abs().max())
            rmsd = float(((out_got - out_ref) ** 2).mean().sqrt())
            assert not torch.isnan(out_got).any() and vp >= 0.9999, f"Peaked PCC {vp} < 0.9999!"
            print(f"  peaked {'tile32' if mode_tile32 else 'blk4  '} HiFi2 aprx={int(aprx)} | PCC={vp:.6f} maxdiff={md:.4f} rmsd={rmsd:.5f}")
            ttnn.deallocate(out_tt)
        ttnn.deallocate(kc); ttnn.deallocate(vc)
    ttnn.deallocate(tb_tt); ttnn.deallocate(q_tt); ttnn.deallocate(k_tt); ttnn.deallocate(v_tt)


def test_1m_boundary_and_random_stress(dev):
    print("\n=== 2. EXACT 1M BOUNDARY PARITY (start=1,048,320..1,048,576) + 1M RANDOM STRESS ===")
    T_MAX = 1048576
    nh, nkv = 8, 1
    S_chk = 256
    start_chk = T_MAX - S_chk  # 1,048,320

    # Populate two 256-token regions in real 1M KV: [0..256) and [1,048,320..1,048,576) + a few mid-context blocks
    torch.manual_seed(777)
    k_lo = torch.randn((1, nkv, 2048, 256), dtype=torch.bfloat16) * 0.9
    v_lo = torch.randn((1, nkv, 2048, 256), dtype=torch.bfloat16) * 0.9
    k_hi = torch.randn((1, nkv, S_chk, 256), dtype=torch.bfloat16) * 0.9
    v_hi = torch.randn((1, nkv, S_chk, 256), dtype=torch.bfloat16) * 0.9
    q_hi = torch.randn((1, nh, S_chk, 256), dtype=torch.bfloat16) * 0.9

    k_lo_tt = ttnn.from_torch(k_lo, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    v_lo_tt = ttnn.from_torch(v_lo, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    k_hi_tt = ttnn.from_torch(k_hi, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    v_hi_tt = ttnn.from_torch(v_hi, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    q_hi_tt = ttnn.from_torch(q_hi, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)

    # Quantized values for exact CPU ref (only need the accessed blocks!)
    k_lo_q = ttnn.to_torch(k_lo_tt)[0].float()
    v_lo_q = ttnn.to_torch(v_lo_tt)[0].float()
    k_hi_q = ttnn.to_torch(k_hi_tt)[0].float()
    v_hi_q = ttnn.to_torch(v_hi_tt)[0].float()
    q_hi_q = ttnn.to_torch(q_hi_tt)[0].float()

    # Build tb referencing both early blocks [0..511] AND top-of-1M blocks [262080..nb-1]!
    rng = np.random.default_rng(88)
    tb_np = np.zeros((S_chk, 512), dtype=np.uint32)
    for r in range(S_chk):
        pos = start_chk + r
        nb = (pos + 1) // 4  # up to 262,144!
        hi_blks = np.arange(start_chk // 4, nb, dtype=np.uint32)
        n_lo = 512 - len(hi_blks)
        lo_blks = rng.choice(512, size=n_lo, replace=False).astype(np.uint32)
        tb_np[r] = np.concatenate([lo_blks, hi_blks])

    # Compute exact FP32 ref at pos 1,048,320..1,048,575
    out_ref = torch.zeros((nh, S_chk, 256), dtype=torch.float32)
    scale = 1.0 / math.sqrt(256)
    for r in range(S_chk):
        pos = start_chk + r
        nb = (pos + 1) // 4
        blks = tb_np[r][tb_np[r] < nb]
        ks, vs = [], []
        for b in blks:
            if b < 512:
                ks.append(k_lo_q[0, b * 4 : b * 4 + 4])
                vs.append(v_lo_q[0, b * 4 : b * 4 + 4])
            else:
                off = int(b) * 4 - start_chk
                ks.append(k_hi_q[0, off : off + 4])
                vs.append(v_hi_q[0, off : off + 4])
        if pos % 4 < 3:
            off0 = nb * 4 - start_chk
            off1 = pos - start_chk + 1
            ks.append(k_hi_q[0, off0:off1])
            vs.append(v_hi_q[0, off0:off1])
        kk = torch.cat(ks, dim=0)
        vv = torch.cat(vs, dim=0)
        sc = (q_hi_q[:, r, :] @ kk.T) * scale
        out_ref[:, r, :] = torch.softmax(sc, dim=-1) @ vv

    tb_tt = ttnn.from_torch(torch.from_numpy(tb_np.view(np.int32)).view(1, 1, S_chk, 512), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)

    for mode_tile32 in [False, True]:
        clear_dedup_scratch()
        kc, vc = alloc_kv_tile32_bf8(dev, nkv, T_MAX) if mode_tile32 else alloc_kv_blk4_bf8(dev, nkv, T_MAX)
        kv_write_bf8(dev, k_lo_tt, v_lo_tt, kc, vc, start=0, mode_tile32=mode_tile32)
        kv_write_bf8(dev, k_hi_tt, v_hi_tt, kc, vc, start=start_chk, mode_tile32=mode_tile32)
        meta, counts, max_chunks = qsa_tile_dedup(dev, tb_tt, start=start_chk, mode_tile32=mode_tile32)
        out_tt = qsa_sparse_fa_bf8(dev, q_hi_tt, kc, vc, meta, counts, max_chunks, nh=nh, nkv=nkv, mode_tile32=mode_tile32, math_fidelity="HiFi2", exp_approx=False)
        ttnn.synchronize_device(dev)
        out_got = ttnn.to_torch(out_tt)[0].float()
        vp = pcc(out_got, out_ref)
        md = float((out_got - out_ref).abs().max())
        assert not torch.isnan(out_got).any() and vp >= 0.9999, f"1M boundary PCC {vp} < 0.9999!"
        print(f"  1M boundary {'tile32' if mode_tile32 else 'blk4  '} (pos 1,048,320..1,048,575) | PCC={vp:.6f} maxdiff={md:.4f}")
        ttnn.deallocate(out_tt)

        # Stress test 100% random worst-case at 1M (S=8192, start=1,040,384) on blk4!
        if not mode_tile32:
            clear_dedup_scratch()
            S8 = 8192
            # Zero-initialize full 1M KV so random blocks don't read uninitialized DRAM NaNs (exp=255)
            ttnn.deallocate(kc); ttnn.deallocate(vc)
            kc = ttnn.zeros((nkv, T_MAX // 4, 1088), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            vc = ttnn.zeros((nkv, T_MAX // 4, 1088), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            kv_write_bf8(dev, k_lo_tt, v_lo_tt, kc, vc, start=0, mode_tile32=False)
            kv_write_bf8(dev, k_hi_tt, v_hi_tt, kc, vc, start=start_chk, mode_tile32=False)
            q8 = ttnn.from_torch(torch.randn((1, nh, S8, 256), dtype=torch.bfloat16) * 0.5, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
            o8 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nh, S8, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            tb_rand = rng.integers(0, (T_MAX - S8) // 4, size=(S8, 512), dtype=np.uint32)
            tb_r_tt = ttnn.from_torch(torch.from_numpy(tb_rand.view(np.int32)).view(1, 1, S8, 512), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            # Warmup 1 call, then time
            m_r, c_r, mc_r = qsa_tile_dedup(dev, tb_r_tt, start=T_MAX - S8, mode_tile32=False)
            qsa_sparse_fa_bf8(dev, q8, kc, vc, m_r, c_r, mc_r, nh=nh, nkv=nkv, mode_tile32=False, math_fidelity="HiFi2", exp_approx=True, out=o8)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            m_r, c_r, mc_r = qsa_tile_dedup(dev, tb_r_tt, start=T_MAX - S8, mode_tile32=False)
            ttnn.synchronize_device(dev)
            t1 = time.perf_counter()
            qsa_sparse_fa_bf8(dev, q8, kc, vc, m_r, c_r, mc_r, nh=nh, nkv=nkv, mode_tile32=False, math_fidelity="HiFi2", exp_approx=True, out=o8)
            ttnn.synchronize_device(dev)
            t2 = time.perf_counter()
            c_np = ttnn.to_torch(c_r).numpy().view(np.uint32)
            o8_h = ttnn.to_torch(o8)
            has_nan = bool(torch.isnan(o8_h).any() or torch.isinf(o8_h).any())
            print(
                f"  1M WORST-CASE 100% RANDOM blk4 (S=8192) | u_mean={c_np[:,0].mean():.1f} ch_max={c_np[:,1].max()} | "
                f"ded={(t1-t0)*1e3:.2f}ms fa={(t2-t1)*1e3:.2f}ms tot={(t2-t0)*1e3:.2f}ms/L ({(t2-t0)*1e4:.1f}ms x10L) | nan={has_nan}"
            )
            assert not has_nan
            ttnn.deallocate(tb_r_tt); ttnn.deallocate(o8); ttnn.deallocate(q8)

        ttnn.deallocate(kc); ttnn.deallocate(vc)

    ttnn.deallocate(tb_tt); ttnn.deallocate(k_lo_tt); ttnn.deallocate(v_lo_tt); ttnn.deallocate(k_hi_tt); ttnn.deallocate(v_hi_tt); ttnn.deallocate(q_hi_tt)
    print("\nALL_FINAL_CHECKS_PASSED!")


def main():
    dev = ttnn.open_device(device_id=0)
    try:
        test_peaked_parity(dev)
        test_1m_boundary_and_random_stress(dev)
    finally:
        clear_dedup_scratch()
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
