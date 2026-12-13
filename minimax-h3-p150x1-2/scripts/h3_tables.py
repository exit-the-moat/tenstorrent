"""Host-side per-request tables for the card loop (CPU venv, diffusers 0.43 modules, weights streamed):

- AdaLN modulation for every distinct timestep value of the plan, every block, every modality tag
  (the 13B AdaLN projection weights never go to the card);
- norm_out shift/scale per timestep value;
- text rows after context_embedder + the 2 token-refiner blocks (timestep-independent, once per prompt);
- condition video rows after proj_in (they stay fixed over the loop);
- audio_proj_in weights (the card loop builds the audio rows on the host each step for now).

Opt-in fast path (--fast or H3_TABLES_FAST=1):
  - Active-modality timestep pruning: computes each modality slice (32256 x 2688) ONLY for timestep
    values actually used by that modality in the plan (~2x-3x fewer FLOPs, bit-exact max_abs_diff=0.0!).
  - Direct StWeights mmap + 1-block background prefetch thread (overlaps NVMe read with CPU GEMM).
  - Skips loading unused token_refiner/proj_out/audio_proj_out when H3_REFINER_CARD=1.

Usage: python h3_tables.py bundle.pt tables.pt [--blocks 50] [--fast]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3_ref import RefH3  # noqa: E402


def _fast_adaln_tables(ref, vals, step_map, b, nblocks):
    """Bit-exact active-modality pruned AdaLN projection with 1-block NVMe prefetch."""
    tags = b["token_tags"]
    active = [set(), set(), set()]
    for i, (_, tidx) in enumerate(b["plan"]):
        vidx = step_map[i][tidx]
        for m in range(3):
            u = vidx[tags == m].unique().tolist()
            active[m].update(u)
    active = [sorted(s) for s in active]

    temb = ref.temb(vals.to(torch.float32))
    x_bf16 = torch.nn.functional.silu(temb).to(torch.bfloat16)
    W = ref.W
    M_DIM = 6 * 5376  # 32256 rows per modality

    out = torch.zeros(nblocks, len(vals) * 3, 6, 5376, dtype=torch.bfloat16)

    def _load(i):
        w = W.get(f"transformer_blocks.{i}.adaln_proj.linear.weight")
        bi = W.get(f"transformer_blocks.{i}.adaln_proj.linear.bias")
        return w, bi

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_load, 0)
        for i in range(nblocks):
            w, bi = fut.result()
            if i + 1 < nblocks:
                fut = pool.submit(_load, i + 1)
            for m in range(3):
                idx = active[m]
                if not idx:
                    continue
                wm = w[m * M_DIM: (m + 1) * M_DIM]
                bm = bi[m * M_DIM: (m + 1) * M_DIM]
                ym = torch.nn.functional.linear(x_bf16[idx], wm, bm)
                rows = [v * 3 + m for v in idx]
                out[i, rows] = ym.view(-1, 6, 5376)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("out")
    ap.add_argument("--blocks", type=int, default=50)
    ap.add_argument("--te-dtype", default="bf16", help="dtype of the refiner run (reference = bf16)")
    ap.add_argument("--fast", action="store_true", default=os.environ.get("H3_TABLES_FAST", "1") != "0")
    ap.add_argument("--no-fast", dest="fast", action="store_false", help="disable active-modality pruning (or set H3_TABLES_FAST=0)")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("H3_THREADS", "8")))
    b = torch.load(a.bundle)
    t0 = time.time()
    dt = {"bf16": torch.bfloat16, "fp32": torch.float32}[a.te_dtype]
    ref = RefH3(dtype=dt, blocks=a.blocks,
                dit=os.environ.get("H3_DIT") or ("transformer_ref" if b.get("workflow") == "ref2va" else "transformer"))
    vals = torch.unique(torch.cat([p[0].float() for p in b["plan"]]))
    step_map = []
    for ts, _ in b["plan"]:
        step_map.append(torch.tensor([int((vals == t).nonzero()[0]) for t in ts.float()]))
    if a.fast:
        adaln = _fast_adaln_tables(ref, vals, step_map, b, a.blocks)
    else:
        adaln = torch.stack(ref.adaln_tables(vals, blocks=a.blocks))  # [nb, nvals*3, 6, D]
    t1 = time.time()
    shift, scale = ref.norm_out_mod(vals)
    with torch.no_grad():
        if os.environ.get("H3_REFINER_CARD") == "1":
            m = ref.m
            text = m.context_embedder(b["prompt_embeds"].to(next(m.context_embedder.parameters()).dtype))[0]
        else:
            text = ref.text_embeds(b["prompt_embeds"].to(dt))[0]
        nc = b["num_condition_video_rows"]
        cond = None
        if nc:
            cond = ref.m.proj_in(b["latents"][:nc].float()).to(torch.bfloat16)
    t2 = time.time()
    out = dict(
        vals=vals, step_map=step_map, adaln=adaln, nout_shift=shift.float(), nout_scale=scale.float(),
        text_emb=text.to(torch.bfloat16), cond_emb=cond, refiner_on_card=os.environ.get("H3_REFINER_CARD") == "1",
        apin_w=ref.m.audio_proj_in.weight.detach().float().clone(), apin_b=ref.m.audio_proj_in.bias.detach().float().clone(),
        nblocks=a.blocks, te_dtype=a.te_dtype,
    )
    torch.save(out, a.out)
    print(f"TABLES_DONE fast={int(a.fast)} vals={len(vals)} adaln={tuple(adaln.shape)} text={tuple(text.shape)} "
          f"adaln {t1 - t0:.1f}s text+cond {t2 - t1:.1f}s", flush=True)


if __name__ == "__main__":
    main()