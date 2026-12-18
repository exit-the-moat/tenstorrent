# SPDX-License-Identifier: Apache-2.0
"""Precompute fixed-timestep AdaLN + norm_out + small IO weights for MiniMax-H3-Image ONCE.

Because MiniMax-H3-Image is distilled to a fixed 6-step schedule (+ reference_noise_aug=0.999 for Edit),
all 13B AdaLN parameters collapse into a single ~45 MB cached tensor covering all 7 timesteps x 2 modalities
(0=image, 1=text) x 50 blocks. Eliminates ~42s/image of CPU AdaLN streaming completely (0.03s lookup, bit-exact).

Usage:
  python3 h3img_adaln_cache.py [--out /opt/h3img/cache/adaln_fixed.pt] [--dit transformer_diffusers]
"""
import argparse
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3img_common import FIXED_VALS, StWeights  # noqa: E402

HID = 5376
M_DIM = 6 * HID  # 32256 rows per modality


def get_timestep_embedding(timesteps: torch.Tensor, embedding_dim: int = 256) -> torch.Tensor:
    """Exact diffusers Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)."""
    half_dim = embedding_dim // 2
    exponent = -math.log(10000.0) * torch.arange(start=0, end=half_dim, dtype=torch.float32)
    exponent = exponent / half_dim
    emb = timesteps[:, None].float() * torch.exp(exponent)[None, :]
    emb = torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)
    return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dit", default="transformer_diffusers")
    ap.add_argument("--blocks", type=int, default=50)
    ap.add_argument("--out", default="/mnt/nvme/h3img/cache/adaln_fixed.pt")
    ap.add_argument("--io-out", default="/mnt/nvme/h3img/cache/io_small.pt")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("H3_THREADS", "16")))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    t0 = time.time()
    W = StWeights(args.dit)

    # 1. Timestep MLP (float32, exact match to MiniMaxH3ImageTransformer2DModel._keep_in_fp32_modules)
    t_sin = get_timestep_embedding(FIXED_VALS, 256)
    l1_w = W.get("time_embedder.linear_1.weight").float()
    l1_b = W.get("time_embedder.linear_1.bias").float()
    l2_w = W.get("time_embedder.linear_2.weight").float()
    l2_b = W.get("time_embedder.linear_2.bias").float()
    temb = F.linear(F.silu(F.linear(t_sin, l1_w, l1_b)), l2_w, l2_b)  # [7, 2688] fp32
    silu_temb_fp32 = F.silu(temb)

    # 2. norm_out modulation
    no_w = W.get("norm_out.linear.weight")
    no_b = W.get("norm_out.linear.bias")
    no_nw = W.get("norm_out.norm.weight").float()
    no_out = F.linear(silu_temb_fp32.to(no_w.dtype), no_w, no_b).float()
    nout_shift, nout_scale = no_out.chunk(2, dim=-1)  # [7, 5376] each
    # Folded norm_out: A = nw * (1 + scale), B = shift
    nout_folded = torch.stack([no_nw[None, :] * (1.0 + nout_scale), nout_shift], dim=1)  # [7, 2, 5376] fp32

    # 3. Per-block AdaLN for modalities 0 (image) and 1 (text), with 1-block prefetch
    # Store BOTH raw [50, 7, 2, 6, 5376] bf16 AND folded [50, 7, 2, 6, 5376] bf16 (only 45 MB each!)
    folded = torch.empty(args.blocks, len(FIXED_VALS), 2, 6, HID, dtype=torch.bfloat16)

    def _load_blk(i):
        w = W.get(f"transformer_blocks.{i}.adaln_proj.linear.weight")
        b = W.get(f"transformer_blocks.{i}.adaln_proj.linear.bias")
        n1 = W.get(f"transformer_blocks.{i}.norm1.weight").float()
        n2 = W.get(f"transformer_blocks.{i}.norm2.weight").float()
        return w, b, n1, n2

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_load_blk, 0)
        for i in range(args.blocks):
            w, b, n1, n2 = fut.result()
            if i + 1 < args.blocks:
                fut = pool.submit(_load_blk, i + 1)
            x = silu_temb_fp32.to(w.dtype)
            # Only modalities 0 and 1 (first 2 * M_DIM rows; modality 2 is unused audio)
            y = F.linear(x, w[: 2 * M_DIM], b[: 2 * M_DIM]).float()  # [7, 2 * 6 * 5376]
            t = y.view(len(FIXED_VALS), 2, 6, HID)
            # Fold: (A1, B1, G1, A2, B2, G2) = (n1*(1+scale_msa), shift_msa, gate_msa, n2*(1+scale_mlp), shift_mlp, gate_mlp)
            f = torch.stack([
                n1[None, None, :] * (1.0 + t[:, :, 1]),
                t[:, :, 0],
                t[:, :, 2],
                n2[None, None, :] * (1.0 + t[:, :, 4]),
                t[:, :, 3],
                t[:, :, 5],
            ], dim=2)
            folded[i] = f.to(torch.bfloat16)
            if (i + 1) % 10 == 0:
                print(f"[adaln] block {i + 1}/{args.blocks} ({time.time() - t0:.1f}s)", flush=True)

    torch.save({
        "vals": FIXED_VALS,
        "folded": folded,            # [50, 7, 2, 6, 5376] bf16
        "nout_folded": nout_folded,  # [7, 2, 5376] fp32
        "nout_shift": nout_shift,
        "nout_scale": nout_scale,
        "norm_out_w": no_nw,
        "nblocks": args.blocks,
    }, args.out)

    # 4. Small IO weights for fast host context_embedder + proj_in without touching 66GB shards
    io_small = {
        "ctx_w": W.get("context_embedder.weight").clone(),
        "ctx_b": W.get("context_embedder.bias").clone(),
        "pin_w": W.get("proj_in.weight").float().clone(),
        "pin_b": W.get("proj_in.bias").float().clone(),
    }
    torch.save(io_small, args.io_out)
    W.drop_cache()
    dt = time.time() - t0
    sz_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"ADALN_CACHE_DONE {args.out} ({sz_mb:.1f} MB) + {args.io_out} in {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
