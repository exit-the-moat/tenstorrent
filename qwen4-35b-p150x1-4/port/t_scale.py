"""Diagnostic: does the tt-vs-ref gap shrink when the random inputs are scaled down?"""
import sys
sys.path.insert(0, "/w/df2")
import numpy as np
import torch
import ttnn
import safetensors.torch as st

import df2_ref as R
import df2_tt as T


def pcc_rows(a, b):
    a = a.float() - a.float().mean(dim=-1, keepdim=True)
    b = b.float() - b.float().mean(dim=-1, keepdim=True)
    return ((a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))).tolist()


def main():
    inp = np.load("/w/df2/df2_inputs.npz")
    sd = R.load(st.load_file("/models/df2/model.safetensors"))
    dev = ttnn.open_device(device_id=0)
    try:
        d = T.Draft(dev, "/models/df2/model.safetensors", None)
        for s in (1.0, 0.3, 0.1, 0.03):
            embeds = (torch.from_numpy(inp["embeds"]) * s).to(torch.bfloat16)
            taps = [(torch.from_numpy(inp[f"tap{i}"]) * s).to(torch.bfloat16) for i in range(5)]
            ref = R.forward(sd, embeds, taps).float()
            out = d.forward(embeds, taps)
            rows = pcc_rows(out, ref)
            print("scale %.2f  minrow %.6f  meanrow %.6f  ref_std %.4g  maxabs %.4g" % (
                s, min(rows), sum(rows) / len(rows), ref.std().item(),
                (out - ref).abs().max().item()), flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
