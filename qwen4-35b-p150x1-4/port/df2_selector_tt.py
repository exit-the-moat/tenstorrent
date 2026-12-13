"""D2: the DFlash2 candidate selector on tt-metal (p150a, card 2), parity vs the CPU reference.

Reference: df2_selector_ref.py (same directory) -> df2_selector_ref_out.npz: candidate ids,
unary values, lattice scores and the walked tokens/indices for 32 seeded cases.  The inputs
are regenerated on the host from the same seed and the same code, so only the expected
outputs travel.

On-card path per case:
  lm_head: hidden [7,2048] (BF16 values) -> FP32 GEMM with the seeded head -> BF16 logits
  top-16:  host sort of the BF16 logits (torch.sort stable = ties to lower id; parity-safe)
  gather:  ttnn.embedding from the real BF16 predecessor/successor codebooks [248320,256]
  lattice: FP32 multiply (predecessor codebook row x proj(h)), batched matmul against the
           successor rows, BF16 round on the card, then the FP32 unary added on the host
           (exactly the reference order)
  walk:    7-step argmax on the host (ties -> lowest index, same as torch.argmax)

GATE: identical candidate ids for all 7 slots and identical walked tokens on all 32 cases.

Config confirmed by the checkpoint's config.json (RadixArk HF, downloaded 6 Dec 2026):
selector_rank 256, selector_top_k 16, output_multiplier 1.0, final_logit_softcapping null,
block_size 8 (7 prediction slots), attention_value_scale null, rms_norm_eps 1e-6.

Shapes are padded to tiles: hidden rows 32 (7 real), candidate lanes 32 (16 real).  The head
GEMM is one batch over all 32 cases (224 = 32*7 rows).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import df2_selector_ref as ref

H = ref.H
RANK = ref.RANK
TOPK = ref.TOPK
SLOTS = ref.SLOTS
V = ref.V
CASES = ref.CASES
LANE = 32          # padded candidate lanes per slot
RPAD = SLOTS * LANE


def up(dev, t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
    return ttnn.as_tensor(t.contiguous(), dtype=dtype, layout=layout, device=dev,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG)


def gather(dev, table, ids_flat):
    """ids [RPAD] -> codebook rows [SLOTS, LANE, RANK] BF16 on device (uint32 numpy indices)."""
    arr = np.ascontiguousarray(ids_flat.numpy().astype(np.uint32).reshape(1, -1))
    t = ttnn.as_tensor(arr, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                       memory_config=ttnn.DRAM_MEMORY_CONFIG)
    out = ttnn.embedding(t, table, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
    return ttnn.reshape(out, (SLOTS, LANE, RANK))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models/df2/model.safetensors")
    ap.add_argument("--here", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--int-head", action="store_true")
    ap.add_argument("--exact-inputs", action="store_true")
    ap.add_argument("--use-ref-ids", action="store_true",
                    help="use the reference candidate ids/unary, i.e. gate the lattice+walk only")
    args = ap.parse_args()

    tag = "_exact" if args.exact_inputs else ("_int" if args.int_head else "")
    name = "df2_selector_ref_out%s.npz" % tag
    exp = np.load(os.path.join(args.here, name))
    exp_ids = exp["candidate_ids"]
    exp_unary = exp["unary"]
    exp_scores = exp["scores"]
    exp_tokens = exp["tokens"]
    exp_idx = exp["indices"]
    v = int(exp["V"][0])

    head, pred_table, succ_table, proj_w, hidden, anchor = ref.make_inputs(
        args.seed, args.model, int_head=args.int_head, exact=args.exact_inputs)
    hc = head.float().flatten()[:8].numpy()
    assert np.array_equal(hc, exp["head_check"]), "input regeneration mismatch (seed/int-head?)"
    assert v == V

    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False)

    t0 = time.time()
    dev = ttnn.open_device(device_id=0)
    try:
        t1 = time.time()
        head_t = up(dev, head.float().T)                        # [H,V] f32
        proj_t = up(dev, proj_w.float().T)                      # [H,R] f32
        pred_tab = up(dev, pred_table, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        succ_tab = up(dev, succ_table, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        print("weights up in %.1fs" % (time.time() - t1), flush=True)

        # one head / projection GEMM over all cases (row = case*SLOTS + slot)
        hall = torch.stack(hidden).float().reshape(CASES * SLOTS, H).contiguous()
        hd = up(dev, hall)
        t2 = time.time()
        lg = ttnn.typecast(ttnn.matmul(hd, head_t, compute_kernel_config=ckc,
                                       dtype=ttnn.float32), ttnn.bfloat16)
        logits = ttnn.to_torch(lg).float().reshape(CASES, SLOTS, V)
        hp = ttnn.typecast(ttnn.matmul(hd, proj_t, compute_kernel_config=ckc,
                                       dtype=ttnn.float32), ttnn.bfloat16)
        hproj = ttnn.to_torch(hp).float().reshape(CASES, SLOTS, RANK)
        print("head+proj GEMM %.2fs" % (time.time() - t2), flush=True)

        ids_all = np.zeros((CASES, SLOTS, TOPK), np.int64)
        unary_all = np.zeros((CASES, SLOTS, TOPK), np.float32)
        scores_all = np.zeros((CASES, SLOTS, TOPK, TOPK), np.float32)
        tokens_all = np.zeros((CASES, SLOTS), np.int64)
        idx_all = np.zeros((CASES, SLOTS), np.int64)

        t3 = time.time()
        for c in range(CASES):
            if args.use_ref_ids:
                ids = torch.from_numpy(exp_ids[c])
                unary = torch.from_numpy(exp_unary[c])
            else:
                ids, vals = ref.topk_from_logits(logits[c])
                unary = ref.transform_unary(vals)
            cand = ids.numpy()

            pred_ids = np.zeros((SLOTS, LANE), np.int64)
            pred_ids[0, :TOPK] = int(anchor[c])
            pred_ids[1:, :TOPK] = cand[:-1]
            succ_ids = np.zeros((SLOTS, LANE), np.int64)
            succ_ids[:, :TOPK] = cand

            pr = ttnn.typecast(gather(dev, pred_tab, torch.from_numpy(pred_ids.reshape(-1))),
                               ttnn.float32)
            su = ttnn.typecast(gather(dev, succ_tab, torch.from_numpy(succ_ids.reshape(-1))),
                               ttnn.float32)
            hrep = up(dev, hproj[c][:, None, :].expand(SLOTS, LANE, RANK).contiguous())
            pv = ttnn.multiply(pr, hrep)                        # [7,32,256] f32
            edges = ttnn.matmul(pv, ttnn.transpose(su, 1, 2), compute_kernel_config=ckc,
                                dtype=ttnn.float32)
            edges = ttnn.typecast(edges, ttnn.bfloat16)
            e = ttnn.to_torch(edges).float()[:, :TOPK, :TOPK]   # [7,16,16]
            scores = e + unary[:, None, :]
            tokens, idx = ref.greedy_walk(scores, ids)

            ids_all[c] = cand
            unary_all[c] = unary.numpy()
            scores_all[c] = scores.numpy()
            tokens_all[c] = np.array(tokens)
            idx_all[c] = np.array(idx)
            if c % 8 == 0:
                print("case %02d done (%.1fs)" % (c, time.time() - t3), flush=True)
    finally:
        ttnn.close_device(dev)

    ids_bad = np.argwhere(ids_all != exp_ids)
    tok_bad = np.argwhere(tokens_all != exp_tokens)
    idx_bad = np.argwhere(idx_all != exp_idx)
    unary_max = float(np.abs(unary_all - exp_unary).max())
    scores_max = float(np.abs(scores_all - exp_scores).max())

    res = {
        "cases": CASES, "int_head": bool(args.int_head), "exact_inputs": bool(args.exact_inputs),
        "use_ref_ids": bool(args.use_ref_ids),
        "id_mismatch_cells": int(ids_bad.shape[0]), "id_mismatch_cases": int(len(np.unique(ids_bad[:, 0]))) if ids_bad.size else 0,
        "token_mismatch_cells": int(tok_bad.shape[0]),
        "index_mismatch_cells": int(idx_bad.shape[0]),
        "unary_max_abs": unary_max, "scores_max_abs": scores_max,
        "ids_equal": bool(ids_bad.size == 0), "walk_equal": bool(tok_bad.size == 0 and idx_bad.size == 0),
        "time_s": time.time() - t0,
    }
    if ids_bad.size:
        res["id_mismatch_first"] = ids_bad[:8].tolist()
    if tok_bad.size:
        res["token_mismatch_first"] = tok_bad[:8].tolist()
    print(json.dumps(res, indent=1))
    ok = res["ids_equal"] and res["walk_equal"]
    print("GATE", "PASS" if ok else "FAIL",
          "(ids %s, walk %s, unary max %.3g, scores max %.3g)"
          % (res["ids_equal"], res["walk_equal"], unary_max, scores_max))
    rtag = tag + ("_refids" if args.use_ref_ids else "")
    with open(os.path.join(args.here, "df2_selector_tt_result%s.json" % rtag), "w") as f:
        json.dump(res, f, indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
