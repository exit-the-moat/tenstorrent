"""Probe: ttnn.rms_norm weight/layout variants vs a manual fp32 RMSNorm."""
import sys
sys.path.insert(0, "/w/df2")
import numpy as np
import torch
import ttnn
import safetensors.torch as st

import df2_ref as R


def stats(name, a, b):
    a = a.float(); b = b.float(); d = a - b
    bb = b.to(torch.bfloat16)
    same = (a.to(torch.bfloat16) == bb).float().mean().item()
    print("%-22s rel %.3e maxabs %.4g bitmatch %.3f" % (name, (d.norm() / b.norm()).item(),
                                                        d.abs().max().item(), same), flush=True)


def main():
    inp = np.load("/w/df2/df2_inputs.npz")
    sd = R.load(st.load_file("/models/df2/model.safetensors"))
    taps = [torch.from_numpy(inp[f"tap{i}"]).to(torch.bfloat16) for i in range(5)]
    x32 = (torch.cat(taps, dim=-1).float() @ sd["fc.weight"].float().T)  # f32 gemm result
    xb = x32.to(torch.bfloat16)
    w = sd["hidden_norm.weight"]
    ref = R.rmsnorm(xb, w).float()          # torch fp32 norm of bf16 x, bf16 out

    dev = ttnn.open_device(device_id=0)
    try:
        for wd, wname in ((ttnn.bfloat16, "w_bf16"), (ttnn.float32, "w_f32")):
            for xs, xname in ((xb, "x_bf16"), (x32, "x_f32")):
                for wshape, wsname in (((w.numel(),), "w1d"), ((1, 1, 1, w.numel()), "w4d")):
                    try:
                        tx = ttnn.from_torch(xs.float().reshape(64, 2048), dtype=xs.dtype if hasattr(xs, "dtype") else ttnn.bfloat16,
                                             layout=ttnn.TILE_LAYOUT, device=dev)
                        tw = ttnn.from_torch(w.float().reshape(-1).view(wshape), dtype=wd,
                                             layout=ttnn.TILE_LAYOUT, device=dev)
                        o = ttnn.to_torch(ttnn.rms_norm(tx, weight=tw, epsilon=1e-6)).float()
                        stats(f"{xname}_{wsname}_{wname}", o, ref)
                    except Exception as e:
                        print("FAIL", xname, wsname, wname, str(e)[:120])

        # manual fp32 on device
        tx = ttnn.from_torch(xb.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        tw = ttnn.from_torch(w.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        sq = ttnn.multiply(tx, tx)
        var = ttnn.mean(sq, dim=-1, keepdim=True)
        r = ttnn.rsqrt(ttnn.add(var, 1e-6))
        y = ttnn.multiply(ttnn.multiply(tx, r), tw)
        stats("manual_f32", ttnn.to_torch(y).float(), ref)
        yb = ttnn.to_torch(ttnn.typecast(y, ttnn.bfloat16)).float()
        stats("manual_f32_bf16out", yb, ref)

        # manual bf16
        txb = ttnn.from_torch(xb.float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        twb = ttnn.from_torch(w.float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        sq = ttnn.multiply(txb, txb)
        var = ttnn.mean(sq, dim=-1, keepdim=True)
        r = ttnn.rsqrt(ttnn.add(var, 1e-6))
        y = ttnn.multiply(ttnn.multiply(txb, r), twb)
        stats("manual_bf16", ttnn.to_torch(y).float(), ref)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
