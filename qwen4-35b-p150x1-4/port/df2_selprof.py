"""Selector cost breakdown: why does one select() take ~63 ms at 248,320 vocab?

Stages of df2_al_draft.select(): head GEMM [32,2048]x[2048,V], device->host of the logits
(32 rows padded), host top-16 (torch.sort over [7,V]), projection GEMM, 2 codebook gathers,
lattice GEMM, host walk.  This profiles each stage on the card with real weights and a real
hidden row from the AL capture, then A/Bs the head dtype (f32 / bf16 / bf8_b), the matmul
program config (auto vs mmcfg.cfg1d at several in0_block_w) and host sort vs topk.

Writes /w/df2/df2_selprof.json.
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

import mmcfg                            # noqa: E402
import df2_tt as dt                     # noqa: E402
import df2_selector_ref as selref       # noqa: E402
from df2_selector_tt import LANE, RANK, gather, up  # noqa: E402
from df2_al_draft import DraftDyn, find_shard, get_taps, select  # noqa: E402

V_TARGET = 248320
SLOTS = 7
TOPK = 16


def med(xs):
    return round(float(np.median(xs)) * 1e3, 2)


def timeit(fn, n=10, sync=True):
    ts = []
    for _ in range(n):
        if sync:
            try:
                ttnn.synchronize(dev)
            except Exception:
                pass
        t = time.time()
        out = fn()
        if sync:
            try:
                ttnn.synchronize(dev)
            except Exception:
                pass
        ts.append(time.time() - t)
    return med(ts), out


ap = None
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="/w/df2/df2_al_target_p0.npz")
    ap.add_argument("--model", default="/models/df2/model.safetensors")
    ap.add_argument("--target", default="/models/qwen4")
    ap.add_argument("--out", default="/w/df2/df2_selprof.json")
    args = ap.parse_args()

    z = np.load(args.npz)
    toks = z["tokens"]
    P = int(z["prompt_len"])
    mask_id = int(z["mask_token_id"])
    taps = get_taps(z, "a")

    head_path = find_shard(args.target, "lm_head.weight")
    head = load_file(head_path)["lm_head.weight"].float()      # [V,H] f32 (2.03 GB host)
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

        # a real hidden [8,2048] from block 0
        anchor = int(toks[P])
        e = emb[torch.from_numpy(np.asarray([anchor] + [mask_id] * 7, np.int64))].float()
        hidden = dr.forward_ctx(e, taps[:P])
        hp = torch.zeros(32, dt.H)
        hp[:SLOTS] = hidden[1:].float()
        hs = up(dev, hp)
        ckc = dr.ckc

        t = time.time(); head_f32 = up(dev, head.T); rep["up_head_f32_s"] = round(time.time() - t, 2)
        t = time.time(); head_bf16 = up(dev, head.T, dtype=ttnn.bfloat16); rep["up_head_bf16_s"] = round(time.time() - t, 2)
        t = time.time()
        head_bf8 = ttnn.as_tensor(head.T.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
                                  device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        rep["up_head_bf8_s"] = round(time.time() - t, 2)

        def gemm(head_t, dtype, pc=None):
            kw = dict(compute_kernel_config=ckc, dtype=dtype)
            if pc is not None:
                kw["program_config"] = pc
            return ttnn.typecast(ttnn.matmul(hs, head_t, **kw), ttnn.bfloat16)

        # --- head GEMM variants (warm) ---
        lg = gemm(head_f32, ttnn.float32)
        rep["gemm_f32_auto_ms"], lg = timeit(lambda: gemm(head_f32, ttnn.float32))
        rep["gemm_bf16_auto_ms"], _ = timeit(lambda: gemm(head_bf16, ttnn.float32))
        rep["gemm_bf8_auto_ms"], _ = timeit(lambda: gemm(head_bf8, ttnn.float32))
        sweep = {}
        for bw in (1, 4, 8, 16, 32, 64):
            try:
                pc = mmcfg.cfg1d(dev, V_TARGET, dt.H, bw=bw)
                pcbs = []
                for ht, tag in ((head_f32, "f32"), (head_bf16, "bf16"), (head_bf8, "bf8")):
                    ms, _ = timeit(lambda ht=ht, pc=pc: gemm(ht, ttnn.float32, pc), n=5)
                    pcbs.append((tag, ms))
                sweep[bw] = dict((tag, ms) for tag, ms in pcbs)
            except Exception as ex:
                sweep[bw] = {"error": str(ex)[:120]}
        rep["gemm_cfg1d_bw_sweep"] = sweep

        # --- logits transfer ---
        lg_bf16 = gemm(head_f32, ttnn.float32)          # bf16 tensor [32,V]
        rep["to_torch_bf16_32rows_ms"], _ = timeit(lambda: ttnn.to_torch(lg_bf16))
        lg_f32 = ttnn.typecast(lg_bf16, ttnn.float32)
        rep["to_torch_f32_32rows_ms"], _ = timeit(lambda: ttnn.to_torch(lg_f32))
        logits = ttnn.to_torch(lg_bf16).float()[:SLOTS]

        # --- host top-16 ---
        rep["host_sort_ms"], _ = timeit(lambda: selref.topk_from_logits(logits), n=5, sync=False)
        rep["host_topk_ms"], _ = timeit(lambda: torch.topk(logits, TOPK, dim=-1), n=5, sync=False)
        s_ids, s_vals = selref.topk_from_logits(logits)
        t_vals, t_ids = torch.topk(logits, TOPK, dim=-1)
        rep["sort_vs_topk_ids_equal"] = bool(torch.equal(s_ids, t_ids))
        rep["sort_vs_topk_val_maxdiff"] = float((s_vals - t_vals).abs().max())

        # --- gather / lattice / walk ---
        ids = s_ids.numpy()
        pred_ids = np.zeros((SLOTS, LANE), np.int64); pred_ids[0, :TOPK] = anchor; pred_ids[1:, :TOPK] = ids[:-1]
        succ_ids = np.zeros((SLOTS, LANE), np.int64); succ_ids[:, :TOPK] = ids
        rep["gather2_ms"], _ = timeit(lambda: (gather(dev, pred_tab, torch.from_numpy(pred_ids.reshape(-1))),
                                               gather(dev, succ_tab, torch.from_numpy(succ_ids.reshape(-1)))))
        pr = ttnn.typecast(gather(dev, pred_tab, torch.from_numpy(pred_ids.reshape(-1))), ttnn.float32)
        su = ttnn.typecast(gather(dev, succ_tab, torch.from_numpy(succ_ids.reshape(-1))), ttnn.float32)
        hv = ttnn.to_torch(ttnn.typecast(ttnn.matmul(hs, proj_t, compute_kernel_config=ckc,
                                                     dtype=ttnn.float32), ttnn.bfloat16)).float()[:SLOTS]
        hrep = up(dev, hv[:, None, :].expand(SLOTS, LANE, RANK).contiguous())
        rep["lattice_ms"], _ = timeit(
            lambda: ttnn.typecast(ttnn.matmul(ttnn.multiply(pr, hrep), ttnn.transpose(su, 1, 2),
                                              compute_kernel_config=ckc, dtype=ttnn.float32), ttnn.bfloat16))
        ed = ttnn.to_torch(ttnn.typecast(ttnn.matmul(ttnn.multiply(pr, hrep), ttnn.transpose(su, 1, 2),
                                                     compute_kernel_config=ckc, dtype=ttnn.float32), ttnn.bfloat16)).float()[:, :TOPK, :TOPK]
        scores = ed + s_vals[:, None, :]
        rep["walk_ms"], _ = timeit(lambda: selref.greedy_walk(scores, s_ids), n=10, sync=False)

        # --- whole current select (baseline) and a fixed variant ---
        rep["select_current_ms"], _ = timeit(
            lambda: select(dev, ckc, head_f32, proj_t, pred_tab, succ_tab, hidden[1:], anchor), n=5)
        pc_best = None
        bw_best, ms_best = None, 1e9
        for bw, d in sweep.items():
            if isinstance(d, dict) and "bf8" in d and d["bf8"] < ms_best:
                bw_best, ms_best = bw, d["bf8"]
        if bw_best is not None:
            pc_best = mmcfg.cfg1d(dev, V_TARGET, dt.H, bw=bw_best)

        def select_fast():
            g = ttnn.typecast(ttnn.matmul(hs, head_bf8, compute_kernel_config=ckc, dtype=ttnn.float32,
                                          program_config=pc_best), ttnn.bfloat16)
            lg2 = ttnn.to_torch(g).float()[:SLOTS]
            ids2, vals2 = torch.topk(lg2, TOPK, dim=-1)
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

        rep["select_fast_ms"], tok_fast = timeit(select_fast, n=5)
        tok_cur = select(dev, ckc, head_f32, proj_t, pred_tab, succ_tab, hidden[1:], anchor)
        rep["fast_walk_equal"] = bool(list(tok_fast) == list(tok_cur))
        rep["bw_best"] = bw_best
    finally:
        ttnn.close_device(dev)

    print(json.dumps(rep, indent=1))
    json.dump(rep, open(args.out, "w"), indent=1)
    print("SELPROF_DONE", flush=True)
