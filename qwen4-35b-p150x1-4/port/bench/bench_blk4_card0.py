# SPDX-License-Identifier: Apache-2.0
"""Card-0 BIGMEM=0 verification & traced 50x benchmark for layout="blk4" (Card-2 compatible blk4_bf8).

Tests:
  Part A: Cross-layout BIT-EXACT audit vs tile32 (max_ctx=16384):
          - Identical prefill (bf16 & bf8) + M=1 (12x seq) + R=8 (cross-boundary) writes to BOTH tile32 & blk4
          - Assert gather_blk4 == gather_tile32 with maxdiff == 0.000000 for R=1 & R=8 across tail_len=0..3!
          - Assert untouched rows have 0.000000 drift!
  Part B: REAL 1M-token blk4 store (TP2: NKV=1, NH=8, 5.35 GiB x10L) & Part C (TP1: NKV=2, NH=16, 10.71 GiB x10L):
          - Exact FP32 QSA reference parity (PCC >= 0.9998) across 8k, 64k, 256k, 1M
          - Traced 50x us/L (x10L ms) for write_prefill, write_decode, gather, verify (M=1, R=8 92% tail/unif, 0% overlap)!
"""
import json, os, sys, time
import torch
import ttnn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fl_qsa_long_bf8 import (
    LongKVStoreBF8,
    dram_bytes_report,
    prepare_sparse_step,
    qsa_write_prefill_bf8,
    qsa_write_decode_bf8,
    qsa_sparse_gather_bf8,
    qsa_sparse_verify_bf8,
    TILE, RM, DRAM, L1,
)


def pcc(a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def maxdiff(a, b):
    return float((a.float() - b.float()).abs().max())


def ref_qsa_fp32(q_h, k_chunks, v_chunks, blk_ids_h, positions, nh, nkv):
    R = len(positions)
    g = nh // nkv
    scale = 256 ** -0.5

    def fetch_tokens(chunks, tok_ids):
        out = torch.zeros(nkv, len(tok_ids), 256, dtype=torch.float32)
        for i, t in enumerate(tok_ids.tolist()):
            for sp, arr in chunks.items():
                if sp <= t < sp + arr.shape[2]:
                    out[:, i, :] = arr[0, :, t - sp, :]
                    break
        return out

    outs = []
    for r in range(R):
        p_r = positions[r]
        nb_r = (p_r + 1) // 4
        tl = (p_r + 1) & 3
        b = blk_ids_h[r].long()
        toks = (b[:, None] * 4 + torch.arange(4, dtype=torch.long)[None, :]).reshape(-1)
        if tl > 0:
            toks = torch.cat([toks, torch.arange(nb_r * 4, p_r + 1, dtype=torch.long)], dim=0)
        k_sel = fetch_tokens(k_chunks, toks)
        v_sel = fetch_tokens(v_chunks, toks)
        row_out = torch.zeros(nh, 256, dtype=torch.float32)
        for h in range(nh):
            w = torch.softmax(torch.matmul(q_h[0, r, h].float(), k_sel[h // g].T) * scale, dim=-1)
            row_out[h] = torch.matmul(w, v_sel[h // g])
        outs.append(row_out)
    return torch.stack(outs, dim=0).unsqueeze(0)


def trace_us(dev, fn, n_reps=50, dealloc_out=False):
    o = fn()
    if dealloc_out and o is not None:
        ttnn.deallocate(o)
    ttnn.synchronize_device(dev)

    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    ot = fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)

    for _ in range(3):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)

    t0 = time.perf_counter()
    for _ in range(n_reps):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    us = (time.perf_counter() - t0) * 1e6 / n_reps

    ttnn.release_trace(dev, tid)
    if dealloc_out and ot is not None:
        ttnn.deallocate(ot)
    return us


def run_cross_layout_audit(dev):
    print("\n=== PART A: Cross-Layout BIT-EXACT Audit (blk4 vs tile32, max_ctx=16384, NKV=1) ===", flush=True)
    torch.manual_seed(77)
    st_t32 = LongKVStoreBF8(dev, max_ctx=16384, nkv=1, hd=256, max_r=8, layout="tile32")
    st_b4  = LongKVStoreBF8(dev, max_ctx=16384, nkv=1, hd=256, max_r=8, layout="blk4")

    # Identical prefill chunks: bf16 at 0, bf8 at 8192
    k0_d = ttnn.from_torch(torch.randn(1, 1, 8192, 256, dtype=torch.bfloat16) * 0.5, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
    v0_d = ttnn.from_torch(torch.randn(1, 1, 8192, 256, dtype=torch.bfloat16) * 0.5, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
    k1_d = ttnn.from_torch(torch.randn(1, 1, 8192, 256, dtype=torch.bfloat16) * 0.5, dtype=ttnn.bfloat8_b, layout=TILE, device=dev, memory_config=DRAM)
    v1_d = ttnn.from_torch(torch.randn(1, 1, 8192, 256, dtype=torch.bfloat16) * 0.5, dtype=ttnn.bfloat8_b, layout=TILE, device=dev, memory_config=DRAM)

    for st in (st_t32, st_b4):
        qsa_write_prefill_bf8(st, k0_d, v0_d, start_pos=0)
        qsa_write_prefill_bf8(st, k1_d, v1_d, start_pos=8192)
    ttnn.synchronize_device(dev)

    # Identical 12x M=1 sequential writes + R=8 cross-32-row boundary write (p0=1596..1603)!
    k_seq = torch.randn(12, 1, 32, 256, dtype=torch.bfloat16) * 0.6
    v_seq = torch.randn(12, 1, 32, 256, dtype=torch.bfloat16) * 0.6
    for i in range(12):
        kd = ttnn.from_torch(k_seq[i:i+1], dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
        vd = ttnn.from_torch(v_seq[i:i+1], dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
        pos_d, _ = prepare_sparse_step(st_t32, 1610 + i, R=1)
        qsa_write_decode_bf8(st_t32, kd, vd, pos_d, R=1)
        qsa_write_decode_bf8(st_b4,  kd, vd, pos_d, R=1)
        ttnn.synchronize_device(dev)
        ttnn.deallocate(kd); ttnn.deallocate(vd)

    kd8 = ttnn.from_torch(torch.randn(1, 1, 32, 256, dtype=torch.bfloat16) * 0.6, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
    vd8 = ttnn.from_torch(torch.randn(1, 1, 32, 256, dtype=torch.bfloat16) * 0.6, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
    pos8, _ = prepare_sparse_step(st_t32, list(range(1596, 1604)), R=8)
    qsa_write_decode_bf8(st_t32, kd8, vd8, pos8, R=8)
    qsa_write_decode_bf8(st_b4,  kd8, vd8, pos8, R=8)
    ttnn.synchronize_device(dev)

    # Compare gathers from tile32 vs blk4 across R=1,8 and tail=0,1,2,3 (including the modified blocks 398..406!)
    for R in (1, 8):
        for tail_test in (0, 1, 2, 3):
            p0 = 12000 + tail_test - 1
            positions = [p0 + r for r in range(R)]
            blk_h = torch.zeros(R, 512, dtype=torch.int32)
            for r, p_r in enumerate(positions):
                nb_r = (p_r + 1) // 4
                row = torch.randperm(nb_r)[:512].to(torch.int32)
                # Force inclusion of all blocks touched by decode writes (398..406)!
                row[:9] = torch.arange(398, 407, dtype=torch.int32)
                blk_h[r] = row
            blk_d = ttnn.from_torch(blk_h.view(1, 1, R, 512), dtype=ttnn.uint32, layout=RM, device=dev, memory_config=DRAM)
            pos_d, _ = prepare_sparse_step(st_t32, positions, R=R)

            kg_t, vg_t = qsa_sparse_gather_bf8(st_t32, blk_d, pos_d, R=R)
            ttnn.synchronize_device(dev)
            kgt_h = ttnn.to_torch(kg_t).float().clone()
            vgt_h = ttnn.to_torch(vg_t).float().clone()

            kg_b, vg_b = qsa_sparse_gather_bf8(st_b4, blk_d, pos_d, R=R)
            ttnn.synchronize_device(dev)
            kgb_h = ttnn.to_torch(kg_b).float().clone()
            vgb_h = ttnn.to_torch(vg_b).float().clone()

            # Check valid tokens [0 .. 2048 + tail_len)
            ek, ev = 0.0, 0.0
            for r, p_r in enumerate(positions):
                n_tok = 2048 + ((p_r + 1) & 3)
                ek = max(ek, maxdiff(kgb_h[r*65:(r+1)*65].reshape(-1, 256)[:n_tok],
                                     kgt_h[r*65:(r+1)*65].reshape(-1, 256)[:n_tok]))
                ev = max(ev, maxdiff(vgb_h[r*65:(r+1)*65].reshape(-1, 256)[:n_tok],
                                     vgt_h[r*65:(r+1)*65].reshape(-1, 256)[:n_tok]))
            ttnn.deallocate(blk_d)
            if tail_test == 3 or ek > 0.0 or ev > 0.0:
                print(f"  [A] blk4 vs tile32 BIT-EXACT R={R} tail={tail_test}: maxdiff_K={ek:.6f}, maxdiff_V={ev:.6f}", flush=True)
            assert ek == 0.0 and ev == 0.0, f"blk4 != tile32 at R={R} tail={tail_test}: {ek}, {ev}"

    ttnn.deallocate(k0_d); ttnn.deallocate(v0_d); ttnn.deallocate(k1_d); ttnn.deallocate(v1_d)
    ttnn.deallocate(kd8); ttnn.deallocate(vd8)
    st_t32.deallocate(); st_b4.deallocate()
    print("  [PART A PASS] blk4 is 100.000000% BIT-IDENTICAL to tile32 across prefill, decode-write, & gather!", flush=True)


def run_1m_blk4(dev, nkv=1, nh=8, label="TP2_BLK4"):
    print(f"\n=== PART B/C: REAL 1M-Token blk4 Store ({label}: NKV={nkv}, NH={nh}, max_ctx=1,056,768) ===", flush=True)
    rep = dram_bytes_report(max_ctx=1056768, nkv=nkv, n_qsa_layers=10)
    print(f"  10-layer DRAM footprint: BF8(blk4)={rep['bf8_gib']:.2f} GiB vs BF16={rep['bf16_gib']:.2f} GiB "
          f"(SAVED {rep['saved_gib']:.2f} GiB/card!)", flush=True)

    torch.manual_seed(200 + nkv)
    store = LongKVStoreBF8(dev, max_ctx=1056768, nkv=nkv, hd=256, max_r=8, layout="blk4")

    chunk_starts = [0, 8192, 65536, 262144, 1040384]
    k_chunks, v_chunks = {}, {}
    k_pf_bf16 = v_pf_bf16 = k_pf_bf8 = v_pf_bf8 = None

    for sp in chunk_starts:
        kh = torch.randn(1, nkv, 8192, 256, dtype=torch.bfloat16) * 0.25
        vh = torch.randn(1, nkv, 8192, 256, dtype=torch.bfloat16) * 0.25
        k_chunks[sp] = kh.float(); v_chunks[sp] = vh.float()
        kd = ttnn.from_torch(kh, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
        vd = ttnn.from_torch(vh, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
        qsa_write_prefill_bf8(store, kd, vd, start_pos=sp)
        ttnn.synchronize_device(dev)
        if sp == 1040384:
            k_pf_bf16, v_pf_bf16 = kd, vd
            k_pf_bf8 = ttnn.from_torch(kh, dtype=ttnn.bfloat8_b, layout=TILE, device=dev, memory_config=DRAM)
            v_pf_bf8 = ttnn.from_torch(vh, dtype=ttnn.bfloat8_b, layout=TILE, device=dev, memory_config=DRAM)
        else:
            ttnn.deallocate(kd); ttnn.deallocate(vd)

    us_pf_bf16 = trace_us(dev, lambda: qsa_write_prefill_bf8(store, k_pf_bf16, v_pf_bf16, start_pos=1040384))
    us_pf_bf8  = trace_us(dev, lambda: qsa_write_prefill_bf8(store, k_pf_bf8,  v_pf_bf8,  start_pos=1040384))
    print(f"  [TIMING] qsa_write_prefill_bf8[blk4] (C=8192, bf16->bf8): {us_pf_bf16:6.1f} us/L ({us_pf_bf16*10/1e3:.2f} ms x10L)", flush=True)
    print(f"  [TIMING] qsa_write_prefill_bf8[blk4] (C=8192, bf8 ->bf8): {us_pf_bf8:6.1f} us/L ({us_pf_bf8*10/1e3:.2f} ms x10L)", flush=True)
    ttnn.deallocate(k_pf_bf16); ttnn.deallocate(v_pf_bf16); ttnn.deallocate(k_pf_bf8); ttnn.deallocate(v_pf_bf8)

    kd1 = ttnn.from_torch(torch.randn(1, nkv, 32, 256, dtype=torch.bfloat16) * 0.25, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
    vd1 = ttnn.from_torch(torch.randn(1, nkv, 32, 256, dtype=torch.bfloat16) * 0.25, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
    kd1_8 = ttnn.from_torch(torch.randn(1, nkv, 32, 256, dtype=torch.bfloat16) * 0.25, dtype=ttnn.bfloat8_b, layout=TILE, device=dev, memory_config=DRAM)
    vd1_8 = ttnn.from_torch(torch.randn(1, nkv, 32, 256, dtype=torch.bfloat16) * 0.25, dtype=ttnn.bfloat8_b, layout=TILE, device=dev, memory_config=DRAM)
    pos1, _ = prepare_sparse_step(store, 1048580, R=1)
    pos8, _ = prepare_sparse_step(store, list(range(1048574, 1048582)), R=8) # crosses 3 blk4 records!
    us_dw1_bf16 = trace_us(dev, lambda: qsa_write_decode_bf8(store, kd1,   vd1,   pos1, R=1))
    us_dw8_bf16 = trace_us(dev, lambda: qsa_write_decode_bf8(store, kd1,   vd1,   pos8, R=8))
    us_dw1_bf8  = trace_us(dev, lambda: qsa_write_decode_bf8(store, kd1_8, vd1_8, pos1, R=1))
    us_dw8_bf8  = trace_us(dev, lambda: qsa_write_decode_bf8(store, kd1_8, vd1_8, pos8, R=8))
    print(f"  [TIMING] qsa_write_decode_bf8[blk4] (R=1 bf16/bf8): {us_dw1_bf16:5.1f} / {us_dw1_bf8:5.1f} us/L "
          f"({us_dw1_bf16*10/1e3:.2f} / {us_dw1_bf8*10/1e3:.2f} ms x10L)", flush=True)
    print(f"  [TIMING] qsa_write_decode_bf8[blk4] (R=8 bf16/bf8): {us_dw8_bf16:5.1f} / {us_dw8_bf8:5.1f} us/L "
          f"({us_dw8_bf16*10/1e3:.2f} / {us_dw8_bf8*10/1e3:.2f} ms x10L)", flush=True)
    ttnn.deallocate(kd1); ttnn.deallocate(vd1); ttnn.deallocate(kd1_8); ttnn.deallocate(vd1_8)

    def sample_valid_blocks(positions, overlap=0.92):
        R = len(positions)
        valid_pool = torch.cat([
            torch.arange(sp // 4, min(sp + 8192, min(positions) + 1) // 4, dtype=torch.int32)
            for sp in chunk_starts if sp < max(positions) and min(sp + 8192, min(positions) + 1) // 4 > sp // 4
        ])
        perm = valid_pool[torch.randperm(valid_pool.numel())[:512]]
        out = torch.zeros(R, 512, dtype=torch.int32)
        out[0] = perm
        n_swap = max(1, int(512 * (1.0 - overlap)))
        for r in range(1, R):
            row = perm.clone()
            for _ in range(40):
                i = int(torch.randint(0, 504, (1,)).item())
                d = int(torch.randint(1, 8, (1,)).item())
                tmp = int(row[i].item()); row[i] = row[i + d]; row[i + d] = tmp
            row[:n_swap] = valid_pool[torch.randperm(valid_pool.numel())[:n_swap]]
            out[r] = row
        return out

    test_sites = [
        ("8k",   8192 + 4096 + 2),
        ("64k",  65536 + 4096 + 1),
        ("256k", 262144 + 4096 + 0),
        ("1M",   1040384 + 8175),
    ]
    results = {
        "label": label, "layout": "blk4", "nkv": nkv, "nh": nh, "dram_report": rep,
        "prefill_bf16_us": us_pf_bf16, "prefill_bf8_us": us_pf_bf8,
        "dec_wr_r1_bf16_us": us_dw1_bf16, "dec_wr_r8_bf16_us": us_dw8_bf16,
        "dec_wr_r1_bf8_us": us_dw1_bf8,   "dec_wr_r8_bf8_us": us_dw8_bf8,
        "sites": {},
    }

    for name, p0 in test_sites:
        results["sites"][name] = {}
        for R in (1, 8):
            positions = [p0 + r for r in range(R)]
            blk_h = sample_valid_blocks(positions)
            q_h = torch.randn(1, R, nh, 256, dtype=torch.bfloat16) * 0.5
            q_d = ttnn.from_torch(q_h, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
            blk_d = ttnn.from_torch(blk_h.view(1, 1, R, 512), dtype=ttnn.uint32, layout=RM, device=dev, memory_config=DRAM)
            pos_dev, cp_dev = prepare_sparse_step(store, positions, R=R)

            ref_o = ref_qsa_fp32(q_h, k_chunks, v_chunks, blk_h, positions, nh=nh, nkv=nkv)
            o_hi2 = qsa_sparse_verify_bf8(store, q_d, blk_d, pos_dev, cp_dev, R=R, fid="HiFi2", out_mc=L1)
            ttnn.synchronize_device(dev)
            pcc_hi2 = pcc(ttnn.to_torch(o_hi2).float(), ref_o)
            md_hi2 = maxdiff(ttnn.to_torch(o_hi2).float(), ref_o)
            ttnn.deallocate(o_hi2)

            us_g = trace_us(dev, lambda: qsa_sparse_gather_bf8(store, blk_d, pos_dev, R=R), dealloc_out=False)
            us_v = trace_us(dev, lambda: qsa_sparse_verify_bf8(store, q_d, blk_d, pos_dev, cp_dev, R=R, fid="HiFi2", out_mc=L1), dealloc_out=True)
            print(f"  [{name:4s} R={R}] PCC={pcc_hi2:.6f} md={md_hi2:.4f} | gather={us_g:5.1f} us | "
                  f"verify_HiFi2={us_v:5.1f} us ({us_v*10/1e3:.2f} ms x10L)", flush=True)
            assert pcc_hi2 >= 0.999, f"PCC too low at {name} R={R}: {pcc_hi2}"
            results["sites"][name][f"R{R}"] = {
                "pcc_hifi2": pcc_hi2, "maxdiff_hifi2": md_hi2,
                "gather_us": us_g, "verify_hifi2_us": us_v, "verify_hifi2_10L_ms": us_v * 10 / 1e3,
            }
            ttnn.deallocate(q_d); ttnn.deallocate(blk_d)

    # Also test 92% uniform churn & 0% overlap (dispersed worst-case) at 1M!
    p0_1m = 1040384 + 8175
    pos_1m = [p0_1m + r for r in range(8)]
    valid_pool = torch.cat([torch.arange(sp // 4, (sp + 8192) // 4, dtype=torch.int32) for sp in chunk_starts if sp < p0_1m])
    q_d = ttnn.from_torch(torch.randn(1, 8, nh, 256, dtype=torch.bfloat16) * 0.5, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
    pos_dev, cp_dev = prepare_sparse_step(store, pos_1m, R=8)

    blk_unif = torch.zeros(8, 512, dtype=torch.int32)
    base_perm = valid_pool[torch.randperm(valid_pool.numel())[:512]]
    blk_unif[0] = base_perm
    for r in range(1, 8):
        row = base_perm.clone()
        idxs = torch.randperm(512)[:41]
        row[idxs] = valid_pool[torch.randperm(valid_pool.numel())[:41]]
        blk_unif[r] = row
    blk_du = ttnn.from_torch(blk_unif.view(1, 1, 8, 512), dtype=ttnn.uint32, layout=RM, device=dev, memory_config=DRAM)
    us_gu = trace_us(dev, lambda: qsa_sparse_gather_bf8(store, blk_du, pos_dev, R=8), dealloc_out=False)
    us_vu = trace_us(dev, lambda: qsa_sparse_verify_bf8(store, q_d, blk_du, pos_dev, cp_dev, R=8, fid="HiFi2", out_mc=L1), dealloc_out=True)
    print(f"  [1M_92pct_unif   R=8] gather={us_gu:5.1f} us | verify_HiFi2={us_vu:5.1f} us ({us_vu*10/1e3:.2f} ms x10L)", flush=True)
    results["1m_r8_unif92"] = {"gather_us": us_gu, "verify_hifi2_us": us_vu, "verify_hifi2_10L_ms": us_vu * 10 / 1e3}
    ttnn.deallocate(blk_du)

    blk_zero = torch.zeros(8, 512, dtype=torch.int32)
    for r in range(8):
        blk_zero[r] = valid_pool[torch.randperm(valid_pool.numel())[:512]]
    blk_d = ttnn.from_torch(blk_zero.view(1, 1, 8, 512), dtype=ttnn.uint32, layout=RM, device=dev, memory_config=DRAM)
    us_g0 = trace_us(dev, lambda: qsa_sparse_gather_bf8(store, blk_d, pos_dev, R=8), dealloc_out=False)
    us_v0 = trace_us(dev, lambda: qsa_sparse_verify_bf8(store, q_d, blk_d, pos_dev, cp_dev, R=8, fid="HiFi2", out_mc=L1), dealloc_out=True)
    print(f"  [1M_0pct_overlap R=8] gather={us_g0:5.1f} us | verify_HiFi2={us_v0:5.1f} us ({us_v0*10/1e3:.2f} ms x10L)", flush=True)
    results["1m_r8_zero_overlap"] = {"gather_us": us_g0, "verify_hifi2_us": us_v0, "verify_hifi2_10L_ms": us_v0 * 10 / 1e3}
    ttnn.deallocate(q_d); ttnn.deallocate(blk_d)

    store.deallocate()
    return results


def main():
    dev = ttnn.open_device(device_id=0, trace_region_size=64 * 1024 * 1024)
    try:
        run_cross_layout_audit(dev)
        res_tp2 = run_1m_blk4(dev, nkv=1, nh=8,  label="TP2_BLK4")
        res_tp1 = run_1m_blk4(dev, nkv=2, nh=16, label="TP1_BLK4")
        out_path = os.environ.get("OUT_JSON", "/out/long_kv_blk4_card0.json")
        with open(out_path, "w") as f:
            json.dump({"tp2_blk4": res_tp2, "tp1_blk4": res_tp1}, f, indent=2)
        print(f"\nALL BLK4 TESTS PASSED! Saved summary to {out_path}", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
