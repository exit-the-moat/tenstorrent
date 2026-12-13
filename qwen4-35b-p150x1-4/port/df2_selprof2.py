"""Selector cost, second pass: the first pass's device timings did not synchronise
(ttnn.synchronize does not exist; the try/except hid it).  Here every device number is taken with
ttnn.synchronize_device(dev).  Also measures the fixes identified in pass 1: a 7-row logits slice
instead of the padded 32 rows, and a tie-preserving topk (topk(32) then order by value desc, id
asc -- what torch.sort(descending, stable) does) instead of the full stable sort.

Writes /w/df2/df2_selprof2.json.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import ttnn
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/w/model")
sys.path.insert(0, "/w")
sys.path.insert(0, HERE)

import df2_tt as dt                     # noqa: E402
import df2_selector_ref as selref       # noqa: E402
from df2_selector_tt import LANE, RANK, gather, up  # noqa: E402
from df2_al_draft import DraftDyn, find_shard, get_taps, select  # noqa: E402

SLOTS = 7
TOPK = 16


def med(xs):
    return round(float(np.median(xs)) * 1e3, 2)


def tie_topk(logits, k=TOPK, slack=32):
    """torch.sort(descending, stable)[:, :k] semantics (value desc, id asc) via topk(slack)."""
    vals, idx = torch.topk(logits, slack, dim=-1)
    oi = torch.empty((vals.shape[0], k), dtype=torch.long)
    ov = torch.empty((vals.shape[0], k), dtype=torch.float32)
    for r in range(vals.shape[0]):
        pairs = sorted(zip(vals[r].tolist(), idx[r].tolist()), key=lambda t: (-t[0], t[1]))[:k]
        for j, (v, i) in enumerate(pairs):
            ov[r, j] = v
            oi[r, j] = i
    return oi, ov


def timeit(fn, n=10):
    ts = []
    for _ in range(n):
        ttnn.synchronize_device(dev)
        t = time.time()
        out = fn()
        ttnn.synchronize_device(dev)
        ts.append(time.time() - t)
    return med(ts), out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="/w/df2/df2_al_target_p0.npz")
    ap.add_argument("--model", default="/models/df2/model.safetensors")
    ap.add_argument("--target", default="/models/qwen4")
    ap.add_argument("--out", default="/w/df2/df2_selprof2.json")
    args = ap.parse_args()

    z = np.load(args.npz)
    toks = z["tokens"]
    P = int(z["prompt_len"])
    mask_id = int(z["mask_token_id"])
    taps = get_taps(z, "a")
    head = load_file(find_shard(args.target, "lm_head.weight"))["lm_head.weight"].float()
    emb = load_file(find_shard(args.target, "model.language_model.embed_tokens.weight"))[
        "model.language_model.embed_tokens.weight"]

    dev = ttnn.open_device(device_id=0)
    rep = {}
    try:
        dr = DraftDyn(dev, args.model)
        sd = dr.sd
        proj_t = up(dev, sd["candidate_selector.hidden_projection.weight"].float().T)
        pred_tab = up(dev, sd["candidate_selector.predecessor_codebook"],
                      dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        succ_tab = up(dev, sd["candidate_selector.successor_codebook"],
                      dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        ckc = dr.ckc

        anchor = int(toks[P])
        e = emb[torch.from_numpy(np.asarray([anchor] + [mask_id] * 7, np.int64))].float()
        hidden = dr.forward_ctx(e, taps[:P])
        hp = torch.zeros(32, dt.H)
        hp[:SLOTS] = hidden[1:].float()
        hs = up(dev, hp)

        head_f32 = up(dev, head.T)
        head_bf16 = up(dev, head.T, dtype=ttnn.bfloat16)
        head_bf8 = ttnn.as_tensor(head.T.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
                                  device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        def gemm(w):
            return ttnn.typecast(ttnn.matmul(hs, w, compute_kernel_config=ckc, dtype=ttnn.float32),
                                 ttnn.bfloat16)

        gemm(head_f32)
        rep["gemm_f32_ms"], lg = timeit(lambda: gemm(head_f32))
        rep["gemm_bf16_ms"], _ = timeit(lambda: gemm(head_bf16))
        rep["gemm_bf8_ms"], _ = timeit(lambda: gemm(head_bf8))
        rep["to_torch_bf16_full_ms"], _ = timeit(lambda: ttnn.to_torch(lg))
        lg7 = ttnn.slice(lg, [0, 0], [SLOTS, lg.shape[1]])
        rep["to_torch_bf16_slice7_ms"], _ = timeit(lambda: ttnn.to_torch(lg7))
        rep["to_torch_f32_slice7_ms"], _ = timeit(
            lambda: ttnn.to_torch(ttnn.typecast(lg7, ttnn.float32)))

        logits = ttnn.to_torch(lg).float()[:SLOTS]
        rep["host_sort_ms"], _ = timeit(lambda: selref.topk_from_logits(logits), n=5)
        rep["host_topk16_ms"], _ = timeit(lambda: torch.topk(logits, TOPK, dim=-1), n=5)
        rep["host_tie_topk_ms"], _ = timeit(lambda: tie_topk(logits), n=5)
        s_ids, s_vals = selref.topk_from_logits(logits)
        f_ids, f_vals = tie_topk(logits)
        rep["tie_topk_ids_equal"] = bool(torch.equal(s_ids, f_ids))
        rep["tie_topk_val_maxdiff"] = float((s_vals - f_vals).abs().max())
        t_vals, t_ids = torch.topk(logits, TOPK, dim=-1)
        rep["plain_topk_ids_equal"] = bool(torch.equal(s_ids, t_ids))

        hv = ttnn.to_torch(ttnn.typecast(ttnn.matmul(hs, proj_t, compute_kernel_config=ckc,
                                                     dtype=ttnn.float32), ttnn.bfloat16)).float()[:SLOTS]
        hrep = up(dev, hv[:, None, :].expand(SLOTS, LANE, RANK).contiguous())
        ids = s_ids.numpy()
        pred_ids = np.zeros((SLOTS, LANE), np.int64); pred_ids[0, :TOPK] = anchor; pred_ids[1:, :TOPK] = ids[:-1]
        succ_ids = np.zeros((SLOTS, LANE), np.int64); succ_ids[:, :TOPK] = ids
        rep["gather2_ms"], _ = timeit(
            lambda: (ttnn.typecast(gather(dev, pred_tab, torch.from_numpy(pred_ids.reshape(-1))), ttnn.float32),
                     ttnn.typecast(gather(dev, succ_tab, torch.from_numpy(succ_ids.reshape(-1))), ttnn.float32)))
        pr = ttnn.typecast(gather(dev, pred_tab, torch.from_numpy(pred_ids.reshape(-1))), ttnn.float32)
        su = ttnn.typecast(gather(dev, succ_tab, torch.from_numpy(succ_ids.reshape(-1))), ttnn.float32)
        rep["lattice_ms"], _ = timeit(
            lambda: ttnn.typecast(ttnn.matmul(ttnn.multiply(pr, hrep), ttnn.transpose(su, 1, 2),
                                              compute_kernel_config=ckc, dtype=ttnn.float32),
                                  ttnn.bfloat16))

        rep["select_current_ms"], tok_cur = timeit(
            lambda: select(dev, ckc, head_f32, proj_t, pred_tab, succ_tab, hidden[1:], anchor), n=5)

        def select_v2(head_t=head_f32):
            g = ttnn.typecast(ttnn.matmul(hs, head_t, compute_kernel_config=ckc, dtype=ttnn.float32),
                              ttnn.bfloat16)
            g7 = ttnn.to_torch(ttnn.slice(g, [0, 0], [SLOTS, g.shape[1]])).float()
            ids2, vals2 = tie_topk(g7)
            unary2 = vals2.float()
            pd = np.zeros((SLOTS, LANE), np.int64); pd[0, :TOPK] = anchor; pd[1:, :TOPK] = ids2.numpy()[:-1]
            sd2 = np.zeros((SLOTS, LANE), np.int64); sd2[:, :TOPK] = ids2.numpy()
            p2 = ttnn.typecast(gather(dev, pred_tab, torch.from_numpy(pd.reshape(-1))), ttnn.float32)
            s2 = ttnn.typecast(gather(dev, succ_tab, torch.from_numpy(sd2.reshape(-1))), ttnn.float32)
            h2 = ttnn.to_torch(ttnn.typecast(ttnn.matmul(hs, proj_t, compute_kernel_config=ckc,
                                                         dtype=ttnn.float32), ttnn.bfloat16)).float()[:SLOTS]
            hr2 = up(dev, h2[:, None, :].expand(SLOTS, LANE, RANK).contiguous())
            e2 = ttnn.to_torch(ttnn.typecast(ttnn.matmul(ttnn.multiply(p2, hr2), ttnn.transpose(s2, 1, 2),
                                                          compute_kernel_config=ckc, dtype=ttnn.float32),
                                             ttnn.bfloat16)).float()[:, :TOPK, :TOPK]
            return selref.greedy_walk(e2 + unary2[:, None, :], ids2)

        rep["select_v2_f32head_ms"], tok_v2 = timeit(lambda: select_v2(head_f32), n=5)
        rep["select_v2_bf8head_ms"], tok_v8 = timeit(lambda: select_v2(head_bf8), n=5)
        rep["v2_walk_equal"] = bool(list(tok_v2) == list(tok_cur))
        rep["v2_bf8_walk_equal"] = bool(list(tok_v8) == list(tok_cur))
    finally:
        ttnn.close_device(dev)

    print(json.dumps(rep, indent=1))
    json.dump(rep, open(args.out, "w"), indent=1)
    print("SELPROF2_DONE", flush=True)
