"""Stage-by-stage diff: df2_ref vs df2_tt on the same inputs/weights."""
import sys
sys.path.insert(0, "/w/df2")
import numpy as np
import torch
import ttnn
import safetensors.torch as st

import df2_ref as R
import df2_tt as T


def cmp(name, a, b):
    a = torch.as_tensor(a).float().flatten()
    b = torch.as_tensor(b).float().flatten()
    n = min(a.numel(), b.numel())
    a, b = a[:n], b[:n]
    am = a - a.mean()
    bm = b - b.mean()
    pcc = float((am @ bm) / (am.norm() * bm.norm() + 1e-12))
    d = (a - b).abs()
    print("%-16s pcc %.6f maxabs %.4f meanabs %.4f |std %.3f/%.3f" % (
        name, pcc, d.max().item(), d.mean().item(), a.std().item(), b.std().item()), flush=True)


def main():
    here = "/w/df2"
    inp = np.load(here + "/df2_inputs.npz")
    embeds = torch.from_numpy(inp["embeds"]).to(torch.bfloat16)
    taps = [torch.from_numpy(inp[f"tap{i}"]).to(torch.bfloat16) for i in range(5)]

    sd = R.load(st.load_file("/models/df2/model.safetensors"))
    dr = {}
    R.forward(sd, embeds, taps, dr)

    dev = ttnn.open_device(device_id=0)
    try:
        d = T.Draft(dev, "/models/df2/model.safetensors", None)
        dt = {}
        out = d.forward(embeds, taps, dt)
    finally:
        ttnn.close_device(dev)

    for k in ["ctx"] + [f"L{i}.{f}" for i in range(5)
                        for f in ("h_pre", "k_ctx", "v_ctx", "k_blk", "q", "h_attn", "attn_pre", "attn", "s_attn", "h_mlp", "mlp", "s_mlp")]:
        if k in dr and k in dt:
            cmp(k, dr[k], dt[k])
        else:
            print(k, "MISSING", k in dr, k in dt)


if __name__ == "__main__":
    main()
