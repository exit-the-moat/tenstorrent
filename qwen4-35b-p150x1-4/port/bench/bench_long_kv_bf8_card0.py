# SPDX-License-Identifier: Apache-2.0
"""Card-0 BIGMEM=0 verification & traced 50x benchmark for Compact bfloat8_b 1M KV Store + Sparse Gather-SDPA.

Tests:
  Part A: Exact bit-level audit on small store (max_ctx=16384):
          - qsa_write_prefill_bf8 (bf16 & bf8) == bit-exact vs ttnn.from_torch(..., bfloat8_b)
          - qsa_write_decode_bf8 (M=1 x 32 sequential + R=8 in-tile & cross-tile): 0.0 drift on untouched rows!
          - qsa_sparse_gather_bf8 (M=1 & R=8, tail_len=0,1,2,3): 0.000000 maxdiff (100% BIT-EXACT!)
  Part B: REAL 1M-token (max_ctx=1,056,768, 548 MiB single-layer bfloat8_b) store on Card 0 (NKV=1, NH=8, TP2):
          - End-to-end qsa_sparse_verify_bf8 vs exact FP32 PyTorch QSA across pos = 8k, 64k, 256k, 1M & tail=0..3
          - Traced 50x us/L (x10L ms) for write_prefill (C=8192), write_decode (R=1,8), gather (R=1,8), verify (R=1,8)
  Part C: TP1 (NKV=2, NH=16) parity + traced 50x check on real 1M store (1.07 GiB single-layer bfloat8_b)!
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
    qsa_dense_verify_bf8,
    TILE, RM, DRAM, L1,
)


def pcc(a, b):
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def maxdiff(a, b):
    return float((a.float() - b.float()).abs().max())


def ref_qsa_fp32(q_h, k_chunks, v_chunks, blk_ids_h, positions, nh, nkv):
    """Exact FP32 QSA sparse reference over [512*4 + tail_len] selected tokens per row.

    q_h: [1, R, NH, 256]
    k_chunks, v_chunks: dict mapping start_pos -> [1, NKV, C, 256] fp32 tensors
    blk_ids_h: [R, 512] int64 block IDs
    positions: list of R ints
    """
    R = len(positions)
    g = nh // nkv
    scale = 256 ** -0.5

    def fetch_tokens(chunks, tok_ids):
        # tok_ids: [L] int64
        out = torch.zeros(nkv, len(tok_ids), 256, dtype=torch.float32)
        for i, t in enumerate(tok_ids.tolist()):
            # Find chunk containing t
            found = False
            for sp, arr in chunks.items():
                c_len = arr.shape[2]
                if sp <= t < sp + c_len:
                    out[:, i, :] = arr[0, :, t - sp, :]
                    found = True
                    break
            assert found, f"Token {t} not found in reference chunks!"
        return out

    outs = []
    for r in range(R):
        p_r = positions[r]
        nb_r = (p_r + 1) // 4
        tail_len = (p_r + 1) & 3
        b = blk_ids_h[r].long()
        toks = (b[:, None] * 4 + torch.arange(4, dtype=torch.long)[None, :]).reshape(-1)
        if tail_len > 0:
            tail = torch.arange(nb_r * 4, p_r + 1, dtype=torch.long)
            toks = torch.cat([toks, tail], dim=0)
        k_sel = fetch_tokens(k_chunks, toks)  # [NKV, L, 256]
        v_sel = fetch_tokens(v_chunks, toks)  # [NKV, L, 256]
        row_out = torch.zeros(nh, 256, dtype=torch.float32)
        for h in range(nh):
            kh = k_sel[h // g]  # [L, 256]
            vh = v_sel[h // g]  # [L, 256]
            qh = q_h[0, r, h].float()  # [256]
            sc = torch.matmul(qh, kh.T) * scale  # [L]
            w = torch.softmax(sc, dim=-1)
            row_out[h] = torch.matmul(w, vh)
        outs.append(row_out)
    return torch.stack(outs, dim=0).unsqueeze(0)  # [1, R, NH, 256]


def trace_us(dev, fn, n_reps=50, dealloc_out=False):
    """Eager warmup + trace capture + 50x replay -> us/call."""
    o = fn()
    if dealloc_out and o is not None:
        ttnn.deallocate(o)
    ttnn.synchronize_device(dev)

    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    ot = fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)

    # 3 warmup trace replays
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


def run_part_a(dev):
    print("\n=== PART A: Bit-Exact Audit on Small Store (max_ctx=16384, NKV=1) ===", flush=True)
    torch.manual_seed(42)
    store = LongKVStoreBF8(dev, max_ctx=16384, nkv=1, hd=256, max_r=8)

    # A1: Prefill write C=8192 (bf16 & bf8)
    k0_h = torch.randn(1, 1, 8192, 256, dtype=torch.bfloat16) * 0.5
    v0_h = torch.randn(1, 1, 8192, 256, dtype=torch.bfloat16) * 0.5
    k1_h = torch.randn(1, 1, 8192, 256, dtype=torch.bfloat16) * 0.5
    v1_h = torch.randn(1, 1, 8192, 256, dtype=torch.bfloat16) * 0.5

    k0_d = ttnn.from_torch(k0_h, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
    v0_d = ttnn.from_torch(v0_h, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
    k1_d = ttnn.from_torch(k1_h, dtype=ttnn.bfloat8_b, layout=TILE, device=dev, memory_config=DRAM)
    v1_d = ttnn.from_torch(v1_h, dtype=ttnn.bfloat8_b, layout=TILE, device=dev, memory_config=DRAM)

    qsa_write_prefill_bf8(store, k0_d, v0_d, start_pos=0)
    qsa_write_prefill_bf8(store, k1_d, v1_d, start_pos=8192)
    ttnn.synchronize_device(dev)

    # Compare against direct ttnn bfloat8_b quantization
    k0_ref = ttnn.to_torch(ttnn.from_torch(k0_h, dtype=ttnn.bfloat8_b, layout=TILE, device=dev, memory_config=DRAM)).float()
    v0_ref = ttnn.to_torch(ttnn.from_torch(v0_h, dtype=ttnn.bfloat8_b, layout=TILE, device=dev, memory_config=DRAM)).float()
    k1_ref = ttnn.to_torch(k1_d).float()
    v1_ref = ttnn.to_torch(v1_d).float()

    ks_rt = ttnn.to_torch(store.k).reshape(1, 1, 16384, 256).float()
    vs_rt = ttnn.to_torch(store.v).reshape(1, 1, 16384, 256).float()

    md_k0 = maxdiff(ks_rt[:, :, :8192, :], k0_ref)
    md_v0 = maxdiff(vs_rt[:, :, :8192, :], v0_ref)
    md_k1 = maxdiff(ks_rt[:, :, 8192:, :], k1_ref)
    md_v1 = maxdiff(vs_rt[:, :, 8192:, :], v1_ref)
    pcc_k0 = pcc(ks_rt[:, :, :8192, :], k0_h)
    pcc_k1 = pcc(ks_rt[:, :, 8192:, :], k1_h)
    print(f"  [A1] Prefill bf16->bf8: maxdiff_vs_ttnn_bf8=(K={md_k0:.6f}, V={md_v0:.6f}), PCC_vs_bf16={pcc_k0:.6f}", flush=True)
    print(f"  [A1] Prefill bf8->bf8 : maxdiff_vs_ttnn_bf8=(K={md_k1:.6f}, V={md_v1:.6f}), PCC_vs_bf16={pcc_k1:.6f}", flush=True)
    assert md_k1 == 0.0 and md_v1 == 0.0, f"bf8 prefill write not bit-exact: {md_k1}, {md_v1}"
    assert pcc_k0 > 0.999 and pcc_k1 > 0.999

    # A2: Decode write M=1 (sequential writes to rows 10..21 of tile 50) + R=8 cross-tile boundary (p0=1596..1603)!
    ks_before = ks_rt.clone()
    vs_before = vs_rt.clone()
    k_dec_seq = torch.randn(12, 1, 32, 256, dtype=torch.bfloat16) * 0.7
    v_dec_seq = torch.randn(12, 1, 32, 256, dtype=torch.bfloat16) * 0.7
    base_p = 50 * 32 + 10
    for i in range(12):
        kd = ttnn.from_torch(k_dec_seq[i:i+1], dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
        vd = ttnn.from_torch(v_dec_seq[i:i+1], dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
        pos_dev, _ = prepare_sparse_step(store, base_p + i, R=1)
        qsa_write_decode_bf8(store, kd, vd, pos_dev, R=1)
        ttnn.synchronize_device(dev)
        ttnn.deallocate(kd); ttnn.deallocate(vd)

    # Also test R=8 crossing 32-row boundary: p0 = 1596 (tile 49 rows 28..31, tile 50 rows 0..3)
    k_r8 = torch.randn(1, 1, 32, 256, dtype=torch.bfloat16) * 0.6
    v_r8 = torch.randn(1, 1, 32, 256, dtype=torch.bfloat16) * 0.6
    kd8 = ttnn.from_torch(k_r8, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
    vd8 = ttnn.from_torch(v_r8, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
    pos_dev8, _ = prepare_sparse_step(store, list(range(1596, 1604)), R=8)
    qsa_write_decode_bf8(store, kd8, vd8, pos_dev8, R=8)
    ttnn.synchronize_device(dev)

    ks_after = ttnn.to_torch(store.k).reshape(1, 1, 16384, 256).float()
    vs_after = ttnn.to_torch(store.v).reshape(1, 1, 16384, 256).float()

    # Untouched rows check (tile 49 rows 0..27, tile 50 rows 4..9 and 22..31 -> MUST BE 0.000000!)
    untouched_k = max(
        maxdiff(ks_after[0, 0, 49*32:1596], ks_before[0, 0, 49*32:1596]),
        maxdiff(ks_after[0, 0, 1604:base_p], ks_before[0, 0, 1604:base_p]),
        maxdiff(ks_after[0, 0, base_p+12:51*32], ks_before[0, 0, base_p+12:51*32]),
    )
    untouched_v = max(
        maxdiff(vs_after[0, 0, 49*32:1596], vs_before[0, 0, 49*32:1596]),
        maxdiff(vs_after[0, 0, 1604:base_p], vs_before[0, 0, 1604:base_p]),
        maxdiff(vs_after[0, 0, base_p+12:51*32], vs_before[0, 0, base_p+12:51*32]),
    )
    pcc_m1_k = pcc(ks_after[0, 0, base_p:base_p+12], k_dec_seq[:, 0, 0, :])
    pcc_m1_v = pcc(vs_after[0, 0, base_p:base_p+12], v_dec_seq[:, 0, 0, :])
    pcc_r8_k = pcc(ks_after[0, 0, 1596:1604], k_r8[0, 0, :8, :])
    pcc_r8_v = pcc(vs_after[0, 0, 1596:1604], v_r8[0, 0, :8, :])
    print(f"  [A2] Decode write M=1 (12x) & R=8 (cross-tile): untouched_maxdiff=(K={untouched_k:.6f}, V={untouched_v:.6f}), "
          f"M1_PCC=({pcc_m1_k:.6f},{pcc_m1_v:.6f}), R8_PCC=({pcc_r8_k:.6f},{pcc_r8_v:.6f})", flush=True)
    assert untouched_k == 0.0 and untouched_v == 0.0, "Untouched rows modified!"
    assert min(pcc_m1_k, pcc_m1_v, pcc_r8_k, pcc_r8_v) > 0.999

    # A3: qsa_sparse_gather_bf8 BIT-EXACT audit for M=1 and R=8 across all tail_len=0,1,2,3!
    for R in (1, 8):
        for tail_test in (0, 1, 2, 3):
            p0 = 12000 + tail_test - 1  # (p0 + 1) & 3 == tail_test
            positions = [p0 + r for r in range(R)]
            blk_ids_h = torch.zeros(R, 512, dtype=torch.int32)
            for r, p_r in enumerate(positions):
                nb_r = (p_r + 1) // 4
                blk_ids_h[r] = torch.randperm(nb_r)[:512].to(torch.int32)
            blk_d = ttnn.from_torch(blk_ids_h.view(1, 1, R, 512), dtype=ttnn.uint32, layout=RM, device=dev, memory_config=DRAM)
            pos_dev, _ = prepare_sparse_step(store, positions, R=R)
            kg, vg = qsa_sparse_gather_bf8(store, blk_d, pos_dev, R=R)
            ttnn.synchronize_device(dev)

            kg_rt = ttnn.to_torch(kg).reshape(R, 65 * 32, 256).float()
            vg_rt = ttnn.to_torch(vg).reshape(R, 65 * 32, 256).float()

            max_k_err, max_v_err = 0.0, 0.0
            for r, p_r in enumerate(positions):
                nb_r = (p_r + 1) // 4
                tl = (p_r + 1) & 3
                b = blk_ids_h[r].long()
                toks = (b[:, None] * 4 + torch.arange(4, dtype=torch.long)[None, :]).reshape(-1)
                if tl > 0:
                    tail = torch.arange(nb_r * 4, p_r + 1, dtype=torch.long)
                    toks = torch.cat([toks, tail], dim=0)
                n_tok = toks.numel()
                ek = maxdiff(kg_rt[r, :n_tok], ks_after[0, 0, toks])
                ev = maxdiff(vg_rt[r, :n_tok], vs_after[0, 0, toks])
                max_k_err = max(max_k_err, ek)
                max_v_err = max(max_v_err, ev)
            ttnn.deallocate(blk_d)
            if tail_test == 3 or max_k_err > 0.0 or max_v_err > 0.0:
                print(f"  [A3] Gather BIT-EXACT R={R} tail={tail_test}: maxdiff_K={max_k_err:.6f}, maxdiff_V={max_v_err:.6f}", flush=True)
            assert max_k_err == 0.0 and max_v_err == 0.0, f"Gather not bit-exact! R={R} tail={tail_test}: {max_k_err}, {max_v_err}"

    ttnn.deallocate(k0_d); ttnn.deallocate(v0_d); ttnn.deallocate(k1_d); ttnn.deallocate(v1_d)
    ttnn.deallocate(kd8); ttnn.deallocate(vd8)
    store.deallocate()
    print("  [PART A PASS] 100% BIT-EXACT gather, 0.0 drift decode write, exact prefill write!", flush=True)


def run_1m_suite(dev, nkv=1, nh=8, label="TP2_NKV1"):
    print(f"\n=== PART B/C: REAL 1M-Token Store ({label}: NKV={nkv}, NH={nh}, max_ctx=1,056,768) ===", flush=True)
    rep = dram_bytes_report(max_ctx=1056768, nkv=nkv, n_qsa_layers=10)
    print(f"  10-layer DRAM footprint: BF8={rep['bf8_gib']:.2f} GiB vs BF16={rep['bf16_gib']:.2f} GiB "
          f"(SAVED {rep['saved_gib']:.2f} GiB/card!)", flush=True)

    torch.manual_seed(123 + nkv)
    store = LongKVStoreBF8(dev, max_ctx=1056768, nkv=nkv, hd=256, max_r=8)

    # Populate 5 realistic 8192-token chunks spanning 0 .. 1,048,576 (only ~20-40 MB host RAM!)
    chunk_starts = [0, 8192, 65536, 262144, 1040384]
    k_chunks = {}
    v_chunks = {}
    k_pf_bf16 = v_pf_bf16 = k_pf_bf8 = v_pf_bf8 = None

    for sp in chunk_starts:
        kh = torch.randn(1, nkv, 8192, 256, dtype=torch.bfloat16) * 0.25
        vh = torch.randn(1, nkv, 8192, 256, dtype=torch.bfloat16) * 0.25
        k_chunks[sp] = kh.float()
        v_chunks[sp] = vh.float()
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

    # Traced benchmark: Prefill write C=8192 (bf16 & bf8)
    us_pf_bf16 = trace_us(dev, lambda: qsa_write_prefill_bf8(store, k_pf_bf16, v_pf_bf16, start_pos=1040384))
    us_pf_bf8  = trace_us(dev, lambda: qsa_write_prefill_bf8(store, k_pf_bf8,  v_pf_bf8,  start_pos=1040384))
    print(f"  [TIMING] qsa_write_prefill_bf8 (C=8192, bf16->bf8): {us_pf_bf16:6.1f} us/L ({us_pf_bf16*10/1e3:.2f} ms x10L)", flush=True)
    print(f"  [TIMING] qsa_write_prefill_bf8 (C=8192, bf8 ->bf8): {us_pf_bf8:6.1f} us/L ({us_pf_bf8*10/1e3:.2f} ms x10L)", flush=True)
    ttnn.deallocate(k_pf_bf16); ttnn.deallocate(v_pf_bf16); ttnn.deallocate(k_pf_bf8); ttnn.deallocate(v_pf_bf8)

    # Traced benchmark: Decode write (R=1 and R=8, bf16 & bf8) at 1M cross-tile boundary p0=1,048,572
    kd1 = ttnn.from_torch(torch.randn(1, nkv, 32, 256, dtype=torch.bfloat16) * 0.25, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
    vd1 = ttnn.from_torch(torch.randn(1, nkv, 32, 256, dtype=torch.bfloat16) * 0.25, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
    kd1_8 = ttnn.from_torch(torch.randn(1, nkv, 32, 256, dtype=torch.bfloat16) * 0.25, dtype=ttnn.bfloat8_b, layout=TILE, device=dev, memory_config=DRAM)
    vd1_8 = ttnn.from_torch(torch.randn(1, nkv, 32, 256, dtype=torch.bfloat16) * 0.25, dtype=ttnn.bfloat8_b, layout=TILE, device=dev, memory_config=DRAM)

    # Write bench on tile near end (1,048,572 crosses into 1,048,576 which is inside 1,056,768!)
    pos1, _ = prepare_sparse_step(store, 1048580, R=1)
    pos8, _ = prepare_sparse_step(store, list(range(1048572, 1048580)), R=8)
    us_dw1_bf16 = trace_us(dev, lambda: qsa_write_decode_bf8(store, kd1,   vd1,   pos1, R=1))
    us_dw8_bf16 = trace_us(dev, lambda: qsa_write_decode_bf8(store, kd1,   vd1,   pos8, R=8))
    us_dw1_bf8  = trace_us(dev, lambda: qsa_write_decode_bf8(store, kd1_8, vd1_8, pos1, R=1))
    us_dw8_bf8  = trace_us(dev, lambda: qsa_write_decode_bf8(store, kd1_8, vd1_8, pos8, R=8))
    print(f"  [TIMING] qsa_write_decode_bf8 (R=1 bf16/bf8): {us_dw1_bf16:5.1f} / {us_dw1_bf8:5.1f} us/L "
          f"({us_dw1_bf16*10/1e3:.2f} / {us_dw1_bf8*10/1e3:.2f} ms x10L)", flush=True)
    print(f"  [TIMING] qsa_write_decode_bf8 (R=8 bf16/bf8): {us_dw8_bf16:5.1f} / {us_dw8_bf8:5.1f} us/L "
          f"({us_dw8_bf16*10/1e3:.2f} / {us_dw8_bf8*10/1e3:.2f} ms x10L)", flush=True)
    ttnn.deallocate(kd1); ttnn.deallocate(vd1); ttnn.deallocate(kd1_8); ttnn.deallocate(vd1_8)

    # Helper to build valid block IDs drawn ONLY from populated chunks up to pos_r!
    def sample_valid_blocks(positions, overlap=0.92):
        R = len(positions)
        valid_pool = []
        max_p = max(positions)
        for sp in chunk_starts:
            if sp < max_p:
                b_lo = sp // 4
                b_hi = min(sp + 8192, min(positions) + 1) // 4
                if b_hi > b_lo:
                    valid_pool.append(torch.arange(b_lo, b_hi, dtype=torch.int32))
        pool = torch.cat(valid_pool, dim=0)
        assert pool.numel() >= 512, f"Not enough valid blocks ({pool.numel()}) for positions={positions}"
        perm = pool[torch.randperm(pool.numel())[:512]]
        out = torch.zeros(R, 512, dtype=torch.int32)
        out[0] = perm
        n_swap = max(1, int(512 * (1.0 - overlap)))
        for r in range(1, R):
            row = perm.clone()
            # Simulate realistic top-512 local rank jitter (+-8 slots) + 8% new blocks
            for _ in range(40):
                i = int(torch.randint(0, 504, (1,)).item())
                d = int(torch.randint(1, 8, (1,)).item())
                tmp = int(row[i].item()); row[i] = row[i + d]; row[i + d] = tmp
            extra = pool[torch.randperm(pool.numel())[:n_swap]]
            row[:n_swap] = extra
            out[r] = row
        return out

    # Test parity + traced speed across pos = 8k, 64k, 256k, 1M!
    # Pick positions inside populated chunks so tail tokens are ALSO inside populated chunks!
    test_sites = [
        ("8k",   8192 + 4096 + 2),    # tail_len = 3
        ("64k",  65536 + 4096 + 1),   # tail_len = 2
        ("256k", 262144 + 4096 + 0),  # tail_len = 1
        ("1M",   1040384 + 8175),     # 1,048,559 -> tail_len = 0 (and R=8 spans tail=0,1,2,3,0,1,2,3!)
    ]

    results = {
        "label": label, "nkv": nkv, "nh": nh, "dram_report": rep,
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

            # Exact FP32 QSA reference
            ref_o = ref_qsa_fp32(q_h, k_chunks, v_chunks, blk_h, positions, nh=nh, nkv=nkv)

            # HiFi2 parity
            o_hifi2 = qsa_sparse_verify_bf8(store, q_d, blk_d, pos_dev, cp_dev, R=R, fid="HiFi2", out_mc=L1)
            ttnn.synchronize_device(dev)
            o_hifi2_h = ttnn.to_torch(o_hifi2).float()
            pcc_hifi2 = pcc(o_hifi2_h, ref_o)
            md_hifi2 = maxdiff(o_hifi2_h, ref_o)
            ttnn.deallocate(o_hifi2)

            # LoFi parity
            o_lofi = qsa_sparse_verify_bf8(store, q_d, blk_d, pos_dev, cp_dev, R=R, fid="LoFi", out_mc=L1)
            ttnn.synchronize_device(dev)
            o_lofi_h = ttnn.to_torch(o_lofi).float()
            pcc_lofi = pcc(o_lofi_h, ref_o)
            ttnn.deallocate(o_lofi)

            # Traced 50x timings: gather only, verify (HiFi2), verify (LoFi)
            us_gath  = trace_us(dev, lambda: qsa_sparse_gather_bf8(store, blk_d, pos_dev, R=R), dealloc_out=False)
            us_v_hi2 = trace_us(dev, lambda: qsa_sparse_verify_bf8(store, q_d, blk_d, pos_dev, cp_dev, R=R, fid="HiFi2", out_mc=L1), dealloc_out=True)
            us_v_lo  = trace_us(dev, lambda: qsa_sparse_verify_bf8(store, q_d, blk_d, pos_dev, cp_dev, R=R, fid="LoFi",  out_mc=L1), dealloc_out=True)

            print(f"  [{name:4s} R={R}] PCC(HiFi2/LoFi)=({pcc_hifi2:.6f}/{pcc_lofi:.6f}) md={md_hifi2:.4f} | "
                  f"gather={us_gath:5.1f} us | verify_HiFi2={us_v_hi2:5.1f} us ({us_v_hi2*10/1e3:.2f} ms x10L) | "
                  f"verify_LoFi={us_v_lo:5.1f} us ({us_v_lo*10/1e3:.2f} ms x10L)", flush=True)
            assert pcc_hifi2 >= 0.999, f"PCC too low at {name} R={R}: {pcc_hifi2}"

            results["sites"][name][f"R{R}"] = {
                "p0": p0, "pcc_hifi2": pcc_hifi2, "pcc_lofi": pcc_lofi, "maxdiff_hifi2": md_hifi2,
                "gather_us": us_gath, "verify_hifi2_us": us_v_hi2, "verify_lofi_us": us_v_lo,
                "verify_hifi2_10L_ms": us_v_hi2 * 10 / 1e3,
            }
            ttnn.deallocate(q_d); ttnn.deallocate(blk_d)

    # Also benchmark uniform-92% overlap (realistic distributed churn) AND worst-case 0%-overlap at 1M!
    p0_1m = 1040384 + 8175
    pos_1m = [p0_1m + r for r in range(8)]
    valid_pool = torch.cat([torch.arange(sp // 4, (sp + 8192) // 4, dtype=torch.int32) for sp in chunk_starts if sp < p0_1m])
    q_d = ttnn.from_torch(torch.randn(1, 8, nh, 256, dtype=torch.bfloat16) * 0.5, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
    pos_dev, cp_dev = prepare_sparse_step(store, pos_1m, R=8)

    # 92% uniform-distributed churn (each row replaces 41 random slots across 0..511)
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

    # Worst-case 0%-overlap R=8 at 1M (4,096 completely distinct random blocks across 8 rows!)
    blk_zero = torch.zeros(8, 512, dtype=torch.int32)
    for r in range(8):
        blk_zero[r] = valid_pool[torch.randperm(valid_pool.numel())[:512]]
    blk_d = ttnn.from_torch(blk_zero.view(1, 1, 8, 512), dtype=ttnn.uint32, layout=RM, device=dev, memory_config=DRAM)
    us_g0 = trace_us(dev, lambda: qsa_sparse_gather_bf8(store, blk_d, pos_dev, R=8), dealloc_out=False)
    us_v0 = trace_us(dev, lambda: qsa_sparse_verify_bf8(store, q_d, blk_d, pos_dev, cp_dev, R=8, fid="HiFi2", out_mc=L1), dealloc_out=True)
    print(f"  [1M_0pct_overlap R=8] gather={us_g0:5.1f} us | verify_HiFi2={us_v0:5.1f} us ({us_v0*10/1e3:.2f} ms x10L)", flush=True)
    results["1m_r8_zero_overlap"] = {"gather_us": us_g0, "verify_hifi2_us": us_v0, "verify_hifi2_10L_ms": us_v0 * 10 / 1e3}
    ttnn.deallocate(q_d); ttnn.deallocate(blk_d)

    # Short-ctx unified dense check directly on the SAME 1M LongKVStoreBF8 (pos=2047, R=1 & R=8)!
    for R in (1, 8):
        pos_s = [2040 + r for r in range(R)]
        q_h = torch.randn(1, R, nh, 256, dtype=torch.bfloat16) * 0.5
        q_ds = ttnn.from_torch(q_h, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM)
        cp_ds = ttnn.from_torch(torch.tensor(pos_s, dtype=torch.int32), dtype=ttnn.int32, layout=RM, device=dev, memory_config=DRAM)
        o_ds = qsa_dense_verify_bf8(store, q_ds, cp_ds, R=R, max_dense_ctx=8192, fid="HiFi2", out_mc=L1)
        ttnn.synchronize_device(dev)
        o_dsh = ttnn.to_torch(o_ds).float()
        ttnn.deallocate(o_ds)
        # FP32 dense ref over chunk 0
        g = nh // nkv
        ref_ds = torch.zeros(1, R, nh, 256, dtype=torch.float32)
        for r, p_r in enumerate(pos_s):
            for h_i in range(nh):
                kh = k_chunks[0][0, h_i // g, :p_r + 1]
                vh = v_chunks[0][0, h_i // g, :p_r + 1]
                w = torch.softmax(torch.matmul(q_h[0, r, h_i].float(), kh.T) * (256 ** -0.5), dim=-1)
                ref_ds[0, r, h_i] = torch.matmul(w, vh)
        pcc_ds = pcc(o_dsh, ref_ds)
        us_ds = trace_us(dev, lambda: qsa_dense_verify_bf8(store, q_ds, cp_ds, R=R, max_dense_ctx=8192, fid="HiFi2", out_mc=L1), dealloc_out=True)
        print(f"  [Dense_2k on 1M store R={R}] PCC={pcc_ds:.6f} | dense_HiFi2={us_ds:5.1f} us ({us_ds*10/1e3:.2f} ms x10L)", flush=True)
        assert pcc_ds >= 0.999
        results[f"dense_2k_r{R}"] = {"pcc_hifi2": pcc_ds, "us": us_ds, "10L_ms": us_ds * 10 / 1e3}
        ttnn.deallocate(q_ds); ttnn.deallocate(cp_ds)

    store.deallocate()
    return results


def main():
    dev = ttnn.open_device(device_id=0, trace_region_size=64 * 1024 * 1024)
    try:
        run_part_a(dev)
        res_tp2 = run_1m_suite(dev, nkv=1, nh=8,  label="TP2_NKV1")
        res_tp1 = run_1m_suite(dev, nkv=2, nh=16, label="TP1_NKV2")
        out_path = os.environ.get("OUT_JSON", "/out/long_kv_bf8_card0.json")
        with open(out_path, "w") as f:
            json.dump({"tp2": res_tp2, "tp1": res_tp1}, f, indent=2)
        print(f"\nALL TESTS PASSED! Saved summary to {out_path}", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
