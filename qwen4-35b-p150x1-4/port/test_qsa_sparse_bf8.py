# SPDX-License-Identifier: Apache-2.0
# Unit parity test for fl_qsa_prefill_sparse_bf8 (Stage 0 kv_write, Stage 1 dedup, Stage 2 sparse_fa)
# Tests BOTH blk4_bf8 and tile32_bf8 against EXACT FP32 QSA attention on:
#   1. Realistic correlated block selections (~85% overlap within QG=32 tile)
#   2. Worst-case 100% random uncorrelated block selections
#   3. Exact incomplete-tail causality (pos % 4 in {0, 1, 2, 3})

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


def make_tb(S, start, nb_total, topb=512, mode="correlated", seed=42):
    rng = np.random.default_rng(seed)
    tb = np.zeros((S, topb), dtype=np.uint32)
    if mode == "correlated":
        # Neighboring tokens share ~90% of blocks (tile union ~ 800-1100 blocks)
        cur = None
        for r in range(S):
            nb = (start + r + 1) // 4
            if cur is None or (r % 32 == 0):
                # Pick base 512 blocks: 256 contiguous recent + 256 clustered earlier
                recent = np.arange(max(0, nb - 256), nb, dtype=np.uint32)
                rem = topb - len(recent)
                # Pick 16 spans of 16 blocks each from [0, nb-256)
                hi = max(1, nb - 256)
                pool = set(recent.tolist())
                while len(pool) < topb:
                    st = int(rng.integers(0, max(1, hi - 16)))
                    for b in range(st, min(hi, st + 16)):
                        pool.add(b)
                        if len(pool) == topb:
                            break
                cur = np.array(sorted(pool)[:topb], dtype=np.uint32)
            else:
                # Replace ~25 blocks (~5% churn per token -> ~85% overlap across 32-token tile)
                cur = cur.copy()
                n_rep = min(24, topb)
                idx = rng.choice(topb, size=n_rep, replace=False)
                # Ensure distinct & < nb
                cur_set = set(cur.tolist())
                for k_i in idx:
                    cur_set.discard(int(cur[k_i]))
                new_vals = []
                while len(new_vals) < n_rep:
                    cand = int(rng.integers(0, nb))
                    if cand not in cur_set:
                        cur_set.add(cand)
                        new_vals.append(cand)
                cur[idx] = np.array(new_vals, dtype=np.uint32)
            tb[r] = cur
    elif mode == "random":
        for r in range(S):
            nb = (start + r + 1) // 4
            tb[r] = rng.choice(nb, size=topb, replace=False).astype(np.uint32)
    else:
        raise ValueError(mode)
    return tb


def ref_qsa_fp32(q_f32, k_f32, v_f32, tb, start):
    """Exact FP32 QSA attention matching flash_qsa._indices_dev + _sparse_sub_mask.
    q_f32: [nh, S, 256]
    k_f32, v_f32: [nkv, T_end, 256]
    tb: [S, topb] uint32
    """
    nh, S, HD = q_f32.shape
    nkv = k_f32.shape[0]
    nh_g = nh // nkv
    scale = 1.0 / math.sqrt(HD)
    out = torch.zeros((nh, S, HD), dtype=torch.float32)

    for r in range(S):
        pos = start + r
        nb = (pos + 1) // 4
        blks = tb[r]
        blks = blks[blks < nb]
        # Unique complete blocks (topk returns distinct blocks)
        toks = (blks[:, None].astype(np.int64) * 4 + np.arange(4)[None, :]).reshape(-1)
        # Incomplete tail: 4*nb .. pos (if pos % 4 < 3)
        if pos % 4 < 3:
            tail = np.arange(nb * 4, pos + 1, dtype=np.int64)
            toks = np.concatenate([toks, tail])
        toks_t = torch.from_numpy(toks)
        for kv_h in range(nkv):
            kk = k_f32[kv_h, toks_t, :]  # [Lk, 256]
            vv = v_f32[kv_h, toks_t, :]  # [Lk, 256]
            qq = q_f32[kv_h * nh_g : (kv_h + 1) * nh_g, r, :]  # [nh_g, 256]
            sc = (qq @ kk.T) * scale
            p = torch.softmax(sc, dim=-1)
            out[kv_h * nh_g : (kv_h + 1) * nh_g, r, :] = p @ vv
    return out


def verify_case(dev, nh, nkv, start, S, mode_tb, mode_tile32, fid="LoFi", exp_approx=True):
    T_end = start + S
    torch.manual_seed(123)
    # Generate realistic bf8-quantizable Q, K, V
    k_src = torch.randn((1, nkv, T_end, 256), dtype=torch.bfloat16) * 0.7
    v_src = torch.randn((1, nkv, T_end, 256), dtype=torch.bfloat16) * 0.7
    q_src = torch.randn((1, nh, S, 256), dtype=torch.bfloat16) * 0.7

    # Put Q, K, V through bfloat8_b so we compare kernel math against exact FP32 on the same bf8 tensors!
    q_tt = ttnn.from_torch(q_src, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    k_tt = ttnn.from_torch(k_src, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    v_tt = ttnn.from_torch(v_src, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)

    q_q = ttnn.to_torch(q_tt)[0].float()
    k_q = ttnn.to_torch(k_tt)[0].float()
    v_q = ttnn.to_torch(v_tt)[0].float()

    # Allocate cache & write via Stage 0 kv_write_bf8 (in chunks of S!)
    if mode_tile32:
        kc, vc = alloc_kv_tile32_bf8(dev, nkv, T_end)
    else:
        kc, vc = alloc_kv_blk4_bf8(dev, nkv, T_end)

    kv_write_bf8(dev, k_tt, v_tt, kc, vc, start=0, mode_tile32=mode_tile32)
    ttnn.synchronize_device(dev)

    tb_np = make_tb(S, start, T_end // 4, topb=512, mode=mode_tb, seed=77)
    tb_tt = ttnn.from_torch(
        torch.from_numpy(tb_np.view(np.int32)).view(1, 1, S, 512),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
    )

    # Stage 1 + Stage 2
    meta, counts, max_chunks = qsa_tile_dedup(dev, tb_tt, start=start, mode_tile32=mode_tile32)
    out_tt = qsa_sparse_fa_bf8(
        dev, q_tt, kc, vc, meta, counts, max_chunks, nh=nh, nkv=nkv,
        mode_tile32=mode_tile32, math_fidelity=fid, exp_approx=exp_approx,
    )
    ttnn.synchronize_device(dev)

    cnt_np = ttnn.to_torch(counts).numpy().view(np.uint32)
    out_got = ttnn.to_torch(out_tt)[0].float()
    out_ref = ref_qsa_fp32(q_q, k_q, v_q, tb_np, start=start)

    val_pcc = pcc(out_got, out_ref)
    maxdiff = float((out_got - out_ref).abs().max())
    rmsd = float(((out_got - out_ref) ** 2).mean().sqrt())
    has_nan = bool(torch.isnan(out_got).any() or torch.isinf(out_got).any())

    tag = f"nh={nh} nkv={nkv} start={start} S={S} tb={mode_tb:10s} lay={'tile32' if mode_tile32 else 'blk4  '} {fid} aprx={int(exp_approx)}"
    print(f"[PARITY] {tag} | u_mean={cnt_np[:,0].mean():.1f} ch_mean={cnt_np[:,1].mean():.1f} | PCC={val_pcc:.6f} maxdiff={maxdiff:.4f} rmsd={rmsd:.5f} nan={has_nan}")

    ttnn.deallocate(out_tt)
    ttnn.deallocate(tb_tt)
    ttnn.deallocate(kc)
    ttnn.deallocate(vc)
    ttnn.deallocate(q_tt)
    ttnn.deallocate(k_tt)
    ttnn.deallocate(v_tt)
    assert not has_nan, f"NaN/Inf in {tag}"
    return val_pcc


def main():
    dev = ttnn.open_device(device_id=0)
    try:
        # Quick small-S parity first (fast FP32 CPU ref, tests all edge cases!)
        verify_case(dev, nh=8, nkv=1, start=4096, S=256, mode_tb="correlated", mode_tile32=False, fid="LoFi",  exp_approx=True)
        verify_case(dev, nh=8, nkv=1, start=4096, S=256, mode_tb="correlated", mode_tile32=False, fid="LoFi",  exp_approx=False)
        verify_case(dev, nh=8, nkv=1, start=4096, S=256, mode_tb="correlated", mode_tile32=False, fid="HiFi2", exp_approx=False)
        verify_case(dev, nh=8, nkv=1, start=4096, S=256, mode_tb="correlated", mode_tile32=False, fid="HiFi4", exp_approx=False)
        verify_case(dev, nh=8, nkv=1, start=4096, S=256, mode_tb="random",     mode_tile32=False, fid="LoFi",  exp_approx=False)
        verify_case(dev, nh=8, nkv=1, start=4096, S=256, mode_tb="correlated", mode_tile32=True,  fid="LoFi",  exp_approx=False)
        verify_case(dev, nh=8, nkv=1, start=4096, S=256, mode_tb="random",     mode_tile32=True,  fid="LoFi",  exp_approx=False)
        verify_case(dev, nh=16, nkv=2, start=4096, S=256, mode_tb="correlated", mode_tile32=False, fid="LoFi", exp_approx=False)
        verify_case(dev, nh=16, nkv=2, start=4096, S=256, mode_tb="correlated", mode_tile32=True,  fid="LoFi", exp_approx=False)
        print("ALL_PARITY_DONE!")
    finally:
        clear_dedup_scratch()
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
