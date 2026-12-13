"""D2 selector CPU reference (torch) for the DFlash2 draft.

Semantics taken from the SGLang reference:
  * Selector inputs: the draft hidden rows at block positions 1..7 (position 0 is the anchor),
    `hs = hidden.view(bs, block_size, H)[:, 1:, :]` (dw2.py:441-442).  7 prediction slots.
  * Candidates: the target lm_head projected on each row, global top-16, ties to the lower id
    (dflash_candidates.py:37-48, 71-88), then `_transform_unary_logits`
    (dflash.py:1920-1927; identity for output_multiplier 1.0 / no softcap; both confirmed by
    the checkpoint's config.json, 6 Dec 2026).
  * Lattice score (dflash.py:1729-1750):
      pred_id[e,0]   = anchor token id
      pred_id[e,p]   = candidate_ids[e-1, p]            (p indexes the previous slot's candidates)
      score[e,p,c]   = unary[e,c] + sum_r predecessor[pred_id[e,p], r]
                                        * hidden_projection(h[e], r)
                                        * successor[candidate_ids[e,c], r]
  * Greedy walk (dflash.py:1823-1872, 1754-1760): i0 = argmax_c score[0,0,c];
    i_e = argmax_c score[e, i_{e-1}, c]; token[e] = candidate_ids[e, i_e].
    Ties: first index (torch.argmax / the Triton walk use the lowest index).

Precision choices for parity with the card (all BF16 where the reference tensors are BF16):
  - lm_head projection: FP32 accumulate on BF16 values, output rounded to BF16 (the real
    head returns BF16 logits; radix_topk then reads them as FP32).
  - top-k on the BF16 logits with stable descending order, i.e. equal logits -> lower id.
  - hidden_projection: BF16 output (nn.Linear with BF16 weights).
  - `predecessors * hidden` and the einsum: FP32 accumulate, result rounded to BF16 (cublas
    BF16 einsum behaviour), then the FP32 unary logits are added unscaled.
  - codebook rows kept BF16 through the product.

The test uses a fixed seeded lm_head instead of the target head (the draft has none,
dflash.py:1908-1910) and the checkpoint's real selector codebooks + hidden_projection.
V=8192 keeps 32 seeded cases cheap; the selector logic is independent of V (the real vocab is
248320, ids < 2^24).  Swap V for a full-vocab run.

--int-head turns the random head into entries in {-1,0,1}: products of BF16 values with
small integers are exact, so the card and CPU logits round to the same BF16 values and the
top-16 is bit-identical.  Use it only if the random-head run shows near-tie flips (the
device FP32 GEMM is TF32-like, rel 3.3e-4).
"""
import argparse
import os
import sys

import numpy as np
import torch

H = 2048
RANK = 256
TOPK = 16
SLOTS = 7          # block_size 8 minus the anchor row
V = 8192           # test vocabulary (see module docstring)
CASES = 32


def bf16(x):
    return x.to(torch.bfloat16).float()


def make_inputs(seed, model, int_head=False, exact=False):
    """Fixed random lm_head + the real selector codebooks; seeded hidden cases.

    exact=True forces int_head and draws the hidden rows from {0, +-0.5, +-1, +-2}: every
    product is then a dyadic with a small exponent, so the 2048-term f32 accumulation is
    exact in any order and the card and CPU logits are bit-identical (used for the strict
    ids gate; the real-hidden runs measure the actual near-tie rate instead)."""
    from safetensors.torch import load_file
    sd = load_file(model)
    pred_table = sd["candidate_selector.predecessor_codebook"]
    succ_table = sd["candidate_selector.successor_codebook"]
    proj_w = sd["candidate_selector.hidden_projection.weight"]
    g = torch.Generator().manual_seed(seed)
    if exact:
        int_head = True
    if int_head:
        head = torch.randint(-1, 2, (V, H), generator=g).to(torch.bfloat16)
    else:
        head = torch.randn(V, H, generator=g).to(torch.bfloat16)
    if exact:
        levels = torch.tensor([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=torch.float32)
        hidden = [levels[torch.randint(0, levels.numel(), (SLOTS, H), generator=g)].to(torch.bfloat16)
                  for _ in range(CASES)]
    else:
        hidden = [torch.randn(SLOTS, H, generator=g).to(torch.bfloat16) for _ in range(CASES)]
    anchor = torch.randint(0, 248320, (CASES,), generator=g)
    return head, pred_table, succ_table, proj_w, hidden, anchor


def topk_from_logits(logits, k=TOPK):
    """logits [S,V] (finite f32, already BF16-rounded) -> ids [S,k], values [S,k]."""
    values, ids = torch.sort(logits, dim=-1, descending=True, stable=True)  # ties -> lower id
    return ids[:, :k].long(), values[:, :k].float()


def topk_candidates(hidden, head, k=TOPK):
    """hidden [S,H] -> candidate ids [S,k], raw unary values [S,k] (BF16 logits as FP32)."""
    logits = bf16(hidden.float() @ head.float().T)          # lm_head output is BF16
    return topk_from_logits(logits, k)


def transform_unary(values, multiplier=1.0, softcap=None):
    v = values.float()
    if multiplier != 1.0:
        v = v * multiplier
    if softcap is not None:
        v = torch.tanh(v / softcap) * softcap
    return v


def selector_scores(cand_ids, unary, hidden, anchor, pred_table, succ_table, proj_w):
    """cand_ids [S,k], unary [S,k], hidden [S,H], anchor scalar -> scores [S,k,k]."""
    hproj = bf16(hidden.float() @ proj_w.float().T)          # BF16 hidden_projection output
    anchor_row = anchor.view(1, 1).expand(1, cand_ids.shape[1])
    pred_ids = torch.cat([anchor_row, cand_ids[:-1]], dim=0)  # [S,k]
    predecessors = pred_table[pred_ids.long()].float()        # [S,k,R]
    keys = succ_table[cand_ids.long()].float()                # [S,k,R]
    edges = torch.einsum("spr,scr->spc", predecessors * hproj[:, None, :], keys)
    return bf16(edges) + unary[:, None, :]                    # FP32 unary added after the BF16 round


def greedy_walk(scores, cand_ids):
    """Returns (tokens [S], indices [S])."""
    idx = [int(torch.argmax(scores[0, 0]))]
    for e in range(1, scores.shape[0]):
        idx.append(int(torch.argmax(scores[e, idx[-1]])))
    tokens = [int(cand_ids[e, idx[e]]) for e in range(scores.shape[0])]
    return tokens, idx


def run_case(hidden, anchor, head, pred_table, succ_table, proj_w):
    ids, vals = topk_candidates(hidden, head)
    unary = transform_unary(vals)
    scores = selector_scores(ids, unary, hidden, anchor, pred_table, succ_table, proj_w)
    tokens, idx = greedy_walk(scores, ids)
    return ids, unary, scores, tokens, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--here", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--model", default="/models/df2/model.safetensors")
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--int-head", action="store_true")
    ap.add_argument("--exact-inputs", action="store_true")
    args = ap.parse_args()

    head, pred_table, succ_table, proj_w, hidden, anchor = make_inputs(
        args.seed, args.model, int_head=args.int_head, exact=args.exact_inputs)
    all_ids, all_unary, all_scores, all_tokens, all_idx = [], [], [], [], []
    for c in range(CASES):
        ids, unary, scores, tokens, idx = run_case(hidden[c], anchor[c], head, pred_table,
                                                   succ_table, proj_w)
        all_ids.append(ids.numpy().astype(np.int64))
        all_unary.append(unary.numpy().astype(np.float32))
        all_scores.append(scores.numpy().astype(np.float32))
        all_tokens.append(np.array(tokens, dtype=np.int64))
        all_idx.append(np.array(idx, dtype=np.int64))
        print("case %02d anchor %d tokens %s" % (c, int(anchor[c]), tokens), flush=True)

    # Inputs are regenerated identically from the seed by the card script (same code, same
    # image); only the expected outputs and the seed are stored, so the npz stays small.
    tag = "_exact" if args.exact_inputs else ("_int" if args.int_head else "")
    name = "df2_selector_ref_out%s.npz" % tag
    out = os.path.join(args.here, name)
    np.savez(out,
             candidate_ids=np.stack(all_ids), unary=np.stack(all_unary),
             scores=np.stack(all_scores), tokens=np.stack(all_tokens), indices=np.stack(all_idx),
             seed=np.array([args.seed], dtype=np.int64), V=np.array([V], dtype=np.int64),
             int_head=np.array([1 if (args.int_head or args.exact_inputs) else 0], dtype=np.int64),
             exact=np.array([1 if args.exact_inputs else 0], dtype=np.int64),
             head_check=head.float().flatten()[:8].numpy())
    print("reference -> %s (V=%d, cases=%d, int_head=%d, exact=%d)"
          % (out, V, CASES, int(args.int_head or args.exact_inputs), int(args.exact_inputs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
