"""D3b step 1b: cheap AL check - DFlash2 draft proposals vs the target's own continuations.

Reads /w/df2/df2_al_target_p*.npz (target greedy continuations + tap candidates).  For each block:
  context KV: taps[0..L-1] committed positions -> fc -> hidden_norm -> per-layer k/v -> k_norm ->
              RoPE(theta 1e7, neox) at positions 0..L-1 (T padded to 32, padding masked -inf)
  block: ids [tokens[L], MASK x7] at positions L..L+7 (target embed table), causal mask
  draft forward (5 layers, convs, final norm) -> hidden[8,2048]
  selector: hidden[1:] (7 slot rows; dw2.py pred_hidden = draft_hidden[:,1:]) -> the real BF16
            lm_head on card -> top-16 -> codebook gather + lattice -> greedy walk
  accept: leading prefix of the 7 walked tokens equal to tokens[L+1..L+7]; AL += accept+1; L += AL

Tap candidates (see df2_al_target.py):
  a  mixed attn input of layer tap+1 (the du.py "+1" point; primary)
  p  mixed attn input of layer tap (the D3a capture)
  c  attention output of layer tap
  m  mlp mixed input of layer tap
  b  host reduction of h4: mean over 4 streams of plain RMSNorm(stream)
  b2 host reduction of h4: plain mean of the 4 streams

Writes /w/df2/df2_al_result.json.
"""
import argparse
import glob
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

import df2_tt as dt                        # noqa: E402
import df2_selector_ref as selref          # noqa: E402
from df2_selector_tt import LANE, RANK, gather, up  # noqa: E402

BLOCK = dt.BLOCK
TOPK = selref.TOPK
SLOTS = selref.SLOTS


class DraftDyn(dt.Draft):
    """dt.Draft with a variable context length T (the D1 forward is fixed at CTX=64)."""

    def ctx_kv_dyn(self, ctx, TPAD, cos, sin):
        out = []
        for lay in self.layers:
            k = ttnn.reshape(self.mm(ctx, lay["k"]), (1, TPAD, dt.NKV, dt.HD))
            k = ttnn.reshape(self.norm(k, lay["kn"]), (1, TPAD, dt.NKV, dt.HD))
            k = self.rope(ttnn.transpose(k, 1, 2), cos, sin)
            v = ttnn.transpose(ttnn.reshape(self.mm(ctx, lay["v"]), (1, TPAD, dt.NKV, dt.HD)), 1, 2)
            out.append((k, v))
        return out

    def attn_dyn(self, h, lay, k_ctx, v_ctx, TA, mask, cos_b, sin_b):
        k = ttnn.reshape(self.mm(h, lay["k"]), (1, BLOCK, dt.NKV, dt.HD))
        k = ttnn.reshape(self.norm(k, lay["kn"]), (1, BLOCK, dt.NKV, dt.HD))
        k = self.rope(ttnn.transpose(k, 1, 2), cos_b, sin_b)
        v = ttnn.transpose(ttnn.reshape(self.mm(h, lay["v"]), (1, BLOCK, dt.NKV, dt.HD)), 1, 2)
        k_all = ttnn.concat([k_ctx, k], dim=2)                  # [1,2,TPAD+8,128]
        v_all = ttnn.concat([v_ctx, v], dim=2)
        q = ttnn.reshape(self.mm(h, lay["q"]), (1, BLOCK, dt.NH, dt.HD))
        q = self.rope(ttnn.transpose(self.norm(q, lay["qn"]), 1, 2), cos_b, sin_b)
        q2 = ttnn.reshape(self.f32(q), (dt.NKV, (dt.NH // dt.NKV) * BLOCK, dt.HD))
        k2t = ttnn.transpose(ttnn.reshape(self.f32(k_all), (dt.NKV, TA, dt.HD)), 1, 2)
        scores = ttnn.multiply(self.mm32(q2, k2t), dt.SCALE)
        scores = ttnn.add(scores, mask)
        probs = self.softmax(scores)
        o = self.mm32(probs, ttnn.reshape(self.f32(v_all), (dt.NKV, TA, dt.HD)))
        o = ttnn.reshape(o, (dt.NH, BLOCK, dt.HD))
        o = self.bf16(ttnn.transpose(o, 0, 1))
        return self.mm(ttnn.reshape(o, (1, 1, BLOCK, dt.NH * dt.HD)), lay["o"])

    def forward_ctx(self, embeds, taps):
        """embeds [8,2048] float, taps [T,5,2048] float over committed positions 0..T-1."""
        T = int(taps.shape[0])
        TPAD = (T + 31) // 32 * 32
        cat = torch.zeros(TPAD, 5 * dt.H, dtype=torch.float32)
        cat[:T] = torch.from_numpy(np.ascontiguousarray(taps, dtype=np.float32)).reshape(T, 5 * dt.H)
        ctx_cat = up(self.dev, cat.view(1, 1, TPAD, 5 * dt.H))
        ctx = self.norm(self.mm(ctx_cat, self.fc), self.hn)
        cos, sin = (up(self.dev, x.float().view(1, 1, TPAD, dt.HD))
                    for x in dt.cos_sin(torch.arange(TPAD)))
        kv = self.ctx_kv_dyn(ctx, TPAD, cos, sin)
        cos_b, sin_b = (up(self.dev, x.float().view(1, 1, BLOCK, dt.HD))
                        for x in dt.cos_sin(torch.arange(T, T + BLOCK)))
        TA = TPAD + BLOCK
        m = torch.full((2, BLOCK * dt.NH // 2, TA), float("-inf"))
        for g in range(2):
            for h in range(dt.NH // 2):
                for r in range(BLOCK):
                    row = h * BLOCK + r
                    m[g, row, :T] = 0.0                        # all committed context
                    m[g, row, TPAD:TPAD + r + 1] = 0.0         # block, causal
        mask = up(self.dev, m)                                 # padding cols stay -inf

        x = self.bf16(up(self.dev, embeds.float().view(1, 1, BLOCK, dt.H)))
        residual = x
        for i, lay in enumerate(self.layers):
            h = self.norm(x if i == 0 else residual, lay["in_norm"])
            proj = self.mm(h, lay["akp"])
            h_attn = self.grouped_conv(h, self.side(proj, 0), lay["ab"][0])
            attn = self.attn_dyn(h_attn, lay, *kv[i], TA, mask, cos_b, sin_b)
            s = self.add_res(self.grouped_conv(attn, self.side(proj, 1), lay["ab"][1]), residual)
            residual = s
            h = self.norm(s, lay["post_norm"])
            mproj = self.mm(h, lay["mkp"])
            h_mlp = self.grouped_conv(h, self.side(mproj, 0), lay["mb"][0])
            g = ttnn.silu(self.f32(self.mm(h_mlp, lay["gate"])))
            u = self.f32(self.mm(h_mlp, lay["up"]))
            act = self.bf16(ttnn.multiply(g, u))
            mlp = self.mm(act, lay["down"])
            s = self.add_res(self.grouped_conv(mlp, self.side(mproj, 1), lay["mb"][1]), residual)
            residual = s
        out = self.norm(residual, self.fn)
        return ttnn.to_torch(out).float().reshape(BLOCK, dt.H)


def find_shard(model_dir, key):
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
    return os.path.join(model_dir, idx["weight_map"][key])


def get_taps(z, name):
    if name in ("a", "p", "c", "m"):
        return z["taps_" + name]
    h4 = z["taps_h4"].astype(np.float32)                       # [T,5,4,H]
    if name == "b":                                            # per-stream RMSNorm, mean over streams
        rms = np.sqrt((h4 * h4).mean(-1, keepdims=True) + 1e-6)
        return (h4 / rms).mean(2)
    if name == "b2":
        return h4.mean(2)
    raise SystemExit("unknown tap candidate %r" % name)


def select(dev, ckc, head_t, proj_t, pred_tab, succ_tab, hidden_slots, anchor):
    """hidden [7,2048] -> walked 7 tokens (the D2 path)."""
    hp_rows = torch.zeros(32, dt.H)                             # M must be tile-aligned
    hp_rows[:SLOTS] = hidden_slots.float()
    hs = up(dev, hp_rows)
    lg = ttnn.typecast(ttnn.matmul(hs, head_t, compute_kernel_config=ckc, dtype=ttnn.float32),
                       ttnn.bfloat16)
    logits = ttnn.to_torch(lg).float()[:SLOTS]                  # [7, V]
    ids, vals = selref.topk_from_logits(logits)
    unary = selref.transform_unary(vals)
    hp = ttnn.typecast(ttnn.matmul(hs, proj_t, compute_kernel_config=ckc, dtype=ttnn.float32),
                       ttnn.bfloat16)
    hproj = ttnn.to_torch(hp).float()[:SLOTS]                   # [7,256] (BF16-rounded)

    cand = ids.numpy()
    pred_ids = np.zeros((SLOTS, LANE), np.int64)
    pred_ids[0, :TOPK] = int(anchor)
    pred_ids[1:, :TOPK] = cand[:-1]
    succ_ids = np.zeros((SLOTS, LANE), np.int64)
    succ_ids[:, :TOPK] = cand

    pr = ttnn.typecast(gather(dev, pred_tab, torch.from_numpy(pred_ids.reshape(-1))), ttnn.float32)
    su = ttnn.typecast(gather(dev, succ_tab, torch.from_numpy(succ_ids.reshape(-1))), ttnn.float32)
    hrep = up(dev, hproj[:, None, :].expand(SLOTS, LANE, RANK).contiguous())
    pv = ttnn.multiply(pr, hrep)
    edges = ttnn.typecast(ttnn.matmul(pv, ttnn.transpose(su, 1, 2), compute_kernel_config=ckc,
                                      dtype=ttnn.float32), ttnn.bfloat16)
    e = ttnn.to_torch(edges).float()[:, :TOPK, :TOPK]
    scores = e + unary[:, None, :]
    tokens, idx = selref.greedy_walk(scores, ids)
    return tokens


EOS_IDS = (248044, 248046)


def run_blocks(dr, dev, head_t, proj_t, pred_tab, succ_tab, emb, taps, toks, P, mask_id,
               max_steps, tag):
    L = P
    al_list, blocks = [], []
    step = 0
    stop = len(toks)
    for i in range(P, len(toks)):
        if int(toks[i]) in EOS_IDS:          # a real decode stops at EOS; no post-answer blocks
            stop = i
            break
    while L + 7 <= stop - 1 and step < max_steps:
        t_b = time.time()
        anchor = int(toks[L])
        ids_blk = np.asarray([anchor] + [mask_id] * (BLOCK - 1), np.int64)
        e = emb[torch.from_numpy(ids_blk)].float()            # [8,2048]
        t_f = time.time()
        hidden = dr.forward_ctx(e, taps[:L])                  # [8,2048]
        t_d = time.time()
        prop = select(dev, dr.ckc, head_t, proj_t, pred_tab, succ_tab, hidden[1:], anchor)
        t_s = time.time()
        truth = toks[L + 1:L + 8].tolist()
        acc = 0
        for j in range(SLOTS):
            if int(prop[j]) != truth[j]:
                break
            acc += 1
        al_list.append(acc + 1)
        blocks.append({"L": L, "anchor": anchor, "accept_len": acc,
                       "proposals": [int(x) for x in prop], "truth": truth,
                       "draft_ms": round((t_d - t_f) * 1e3, 1),
                       "select_ms": round((t_s - t_d) * 1e3, 1),
                       "step_ms": round((t_s - t_b) * 1e3, 1)})
        print("[%s] block %2d L=%3d anchor=%d accept=%d prop=%s truth=%s (%.2fs)"
              % (tag, step, L, anchor, acc, blocks[-1]["proposals"], truth, t_s - t_b), flush=True)
        L += acc + 1
        step += 1
    return al_list, blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="/w/df2/df2_al_target_p*.npz")
    ap.add_argument("--model", default="/models/df2/model.safetensors")
    ap.add_argument("--target", default=os.environ.get("FLASH_MODEL", "/models/qwen4"))
    ap.add_argument("--taps", default=os.environ.get("TAPSEL", "a,p,c,m,b,b2"))
    ap.add_argument("--max-steps", type=int, default=int(os.environ.get("MAXSTEPS", "40")))
    ap.add_argument("--out", default="/w/df2/df2_al_result.json")
    args = ap.parse_args()

    files = sorted(glob.glob(args.npz))
    if not files:
        raise SystemExit("no npz matching %r" % args.npz)
    zs = [(f, np.load(f)) for f in files]
    print("files:", [os.path.basename(f) for f, _ in zs], flush=True)

    t_load = time.time()
    head_path = find_shard(args.target, "lm_head.weight")
    emb_path = find_shard(args.target, "model.language_model.embed_tokens.weight")
    head = load_file(head_path)["lm_head.weight"]                 # [V,H] bf16
    emb = load_file(emb_path)["model.language_model.embed_tokens.weight"]
    V = head.shape[0]
    print("head+embed %s %.1fs" % (tuple(head.shape), time.time() - t_load), flush=True)

    dev = ttnn.open_device(device_id=0)
    try:
        t0 = time.time()
        dr = DraftDyn(dev, args.model)
        sd = dr.sd
        head_t = up(dev, head.float().T)                          # [H,V] f32
        proj_t = up(dev, sd["candidate_selector.hidden_projection.weight"].float().T)
        pred_tab = up(dev, sd["candidate_selector.predecessor_codebook"],
                      dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        succ_tab = up(dev, sd["candidate_selector.successor_codebook"],
                      dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        print("draft+head up %.1fs (V=%d)" % (time.time() - t0, V), flush=True)

        results = []
        for name in [x.strip() for x in args.taps.split(",") if x.strip()]:
            t_c = time.time()
            al_all, blocks, per_prompt = [], [], {}
            for f, z in zs:
                toks = z["tokens"]
                P = int(z["prompt_len"])
                mask_id = int(z["mask_token_id"])
                taps = get_taps(z, name)
                al, bl = run_blocks(dr, dev, head_t, proj_t, pred_tab, succ_tab, emb, taps,
                                    toks, P, mask_id, args.max_steps, "%s/p%d" % (name, int(z["prompt_index"])))
                al_all += al
                blocks += bl
                per_prompt[int(z["prompt_index"])] = {"al": float(np.mean(al)) if al else 0.0,
                                                      "al_list": al}
            cond_hit = [0] * SLOTS
            cond_seen = [0] * SLOTS
            for b in blocks:
                for j in range(SLOTS):
                    if b["accept_len"] >= j:
                        cond_seen[j] += 1
                        cond_hit[j] += int(b["proposals"][j] == b["truth"][j])
            results.append({
                "taps": name, "blocks": len(blocks),
                "al_mean": float(np.mean(al_all)) if al_all else 0.0, "al_all": al_all,
                "per_prompt": per_prompt,
                "top1_conditional": [h / s if s else 0.0 for h, s in zip(cond_hit, cond_seen)],
                "conditional_seen": cond_seen,
                "step_ms_median": float(np.median([b["step_ms"] for b in blocks])) if blocks else 0.0,
                "time_s": round(time.time() - t_c, 1), "blocks_detail": blocks,
            })
    finally:
        ttnn.close_device(dev)

    print("\n%-4s %6s %8s  %s" % ("tap", "blocks", "AL", "top-1 per reached slot"))
    for r in results:
        print("%-4s %6d %8.2f  %s" % (r["taps"], r["blocks"], r["al_mean"],
                                      " ".join("%.2f" % x for x in r["top1_conditional"])))
    res = {"files": [os.path.basename(f) for f, _ in zs], "V": V,
           "head_path": head_path, "emb_path": emb_path, "results": results}
    print(json.dumps({r["taps"]: {"al": round(r["al_mean"], 3), "blocks": r["blocks"],
                                  "al_list": [round(x, 2) for x in r["al_all"]],
                                  "per_prompt_al": {k: round(v["al"], 2) for k, v in r["per_prompt"].items()},
                                  "step_ms_median": r["step_ms_median"]} for r in results}, indent=1))
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("AL_DRAFT_DONE", flush=True)


if __name__ == "__main__":
    main()
