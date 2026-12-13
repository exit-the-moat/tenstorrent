"""Probe (card 2): softmax accuracy on the D1 attention score shape [2,64,72], FP32, mask -inf.

D1's remaining error sits in `ttnn.softmax` (f32): max abs 7.7e-3 on random logits vs torch.
This probe compares, on the real shapes and mask of df2_tt.layer_attention (GQA 16/2 as two
groups of 8 q heads x 8 block rows = [2,64,72], scores = q.k^T/sqrt(128) + causal mask):

  ttnn           ttnn.softmax(x, dim=-1)
  ttnn_stable    ttnn.softmax(x, dim=-1, numeric_stable=True)   (if the kwarg exists)
  exp_sum        exp(x) / sum(exp(x))                            (no max subtraction)
  exp_max_sum    exp(x - max) / sum(...)                         (if ttnn.max(dim=) exists)
  ttnn_renorm    softmax(x) / sum(softmax(x))

For sigma in {1, 2, 4} (score std: 1 is the realistic scale for normed q/k).  For each
variant: prob error vs the torch f32 reference, row-sum drift, and the attention-output error
against o = p @ v with v ~ N(0,1).  Variants that throw are reported, not fatal.
"""
import json
import os
import sys

import numpy as np
import torch
import ttnn

NKV = 2
NH = 16
BLOCK = 8
HD = 128
CTX = 64
T = CTX + BLOCK
SCALE = HD ** -0.5


def mask2():
    m = torch.full((2, BLOCK * NH // 2, CTX + BLOCK), float("-inf"))
    for g in range(2):
        for h in range(NH // 2):
            for r in range(BLOCK):
                m[g, h * BLOCK + r, : CTX + r + 1] = 0.0
    return m


def up(dev, t):
    return ttnn.as_tensor(t.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                          device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def variants(x):
    out = {}
    try:
        out["ttnn"] = ttnn.softmax(x, dim=-1)
    except Exception as e:
        out["ttnn"] = e
    try:
        out["ttnn_stable"] = ttnn.softmax(x, dim=-1, numeric_stable=True)
    except Exception as e:
        out["ttnn_stable"] = e
    try:
        e_ = ttnn.exp(x)
        out["exp_sum"] = ttnn.divide(e_, ttnn.sum(e_, dim=-1, keepdim=True))
    except Exception as e:
        out["exp_sum"] = e
    try:
        mx = ttnn.max(x, dim=-1, keepdim=True)
        e_ = ttnn.exp(ttnn.subtract(x, mx))
        out["exp_max_sum"] = ttnn.divide(e_, ttnn.sum(e_, dim=-1, keepdim=True))
    except Exception as e:
        out["exp_max_sum"] = e
    try:
        p = ttnn.softmax(x, dim=-1)
        out["ttnn_renorm"] = ttnn.divide(p, ttnn.sum(p, dim=-1, keepdim=True))
    except Exception as e:
        out["ttnn_renorm"] = e
    return out


def pcc(a, b):
    a = a.flatten() - a.mean()
    b = b.flatten() - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--here", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()

    ms = mask2()
    g = torch.Generator().manual_seed(7)
    q = torch.randn(2, 64, HD, generator=g)
    k0 = torch.randn(2, T, HD, generator=g)
    v = torch.randn(2, T, HD, generator=g)

    dev = ttnn.open_device(device_id=0)
    res = {}
    try:
        vd = up(dev, v)
        for sigma in (1.0, 2.0, 4.0):
            scores = (q @ k0.transpose(1, 2)) * SCALE * sigma + ms
            p_ref = torch.softmax(scores, dim=-1)
            o_ref = p_ref @ v
            x = up(dev, scores)
            row = {}
            for name, pt in variants(x).items():
                if isinstance(pt, Exception):
                    row[name] = {"error": str(pt)[:160]}
                    continue
                p = ttnn.to_torch(pt).float()
                o = ttnn.to_torch(ttnn.matmul(pt, vd, compute_kernel_config=ttnn.WormholeComputeKernelConfig(
                    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False),
                    dtype=ttnn.float32)).float()
                row[name] = {
                    "p_max_abs": float((p - p_ref).abs().max()),
                    "p_mean_abs": float((p - p_ref).abs().mean()),
                    "rowsum_max_dev": float((p.sum(-1) - 1.0).abs().max()),
                    "o_max_abs": float((o - o_ref).abs().max()),
                    "o_pcc": pcc(o, o_ref),
                }
            res["sigma_%g" % sigma] = row
            print("sigma %g" % sigma, json.dumps(row, indent=1), flush=True)
    finally:
        ttnn.close_device(dev)

    out = os.path.join(args.here, "t_softmax2_result.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print("->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
