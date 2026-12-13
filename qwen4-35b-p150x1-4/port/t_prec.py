"""Isolate device GEMM and RMSNorm precision vs the fp32 reference."""
import sys
sys.path.insert(0, "/w/df2")
import numpy as np
import torch
import ttnn
import safetensors.torch as st

import df2_ref as R


def stats(name, a, b):
    a = a.float()
    b = b.float()
    d = a - b
    rel = (d.norm() / b.norm()).item()
    same = (a.to(torch.bfloat16) == b.to(torch.bfloat16)).float().mean().item() if b.dtype != torch.float32 or True else 0
    print("%-18s rel %.3e maxabs %.4g meanabs %.4g bitmatch %.3f" % (
        name, rel, d.abs().max().item(), d.abs().mean().item(), same), flush=True)


def main():
    inp = np.load("/w/df2/df2_inputs.npz")
    sd = R.load(st.load_file("/models/df2/model.safetensors"))
    taps = [torch.from_numpy(inp[f"tap{i}"]).to(torch.bfloat16) for i in range(5)]
    ctx_cat = torch.cat(taps, dim=-1)

    fcw = sd["fc.weight"]
    ref_gemm = R.linear(ctx_cat, fcw).float()                 # bf16 result -> f32
    ref_f32 = ctx_cat.float() @ fcw.float().T                 # exact f32 (no round)

    xr = torch.randn(8, 2048).to(torch.bfloat16)
    wr = torch.randn(2048, 2048).to(torch.bfloat16)
    ref_r = (xr.float() @ wr.float().T)

    dev = ttnn.open_device(device_id=0)
    try:
        ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
                                               fp32_dest_acc_en=True, packer_l1_acc=False)

        def mm(a, w, adt, wdt, odt):
            ta = ttnn.from_torch(a.float(), dtype=adt, layout=ttnn.TILE_LAYOUT, device=dev)
            tw = ttnn.from_torch(w.float().T.contiguous(), dtype=wdt, layout=ttnn.TILE_LAYOUT, device=dev)
            return ttnn.to_torch(ttnn.matmul(ta, tw, compute_kernel_config=ckc, dtype=odt)).float()

        stats("gemm_bf16_bf16out", mm(ctx_cat, fcw, ttnn.bfloat16, ttnn.bfloat16, ttnn.bfloat16), ref_gemm)
        stats("gemm_f32in_f32out", mm(ctx_cat, fcw, ttnn.float32, ttnn.float32, ttnn.float32), ref_f32)
        stats("small_bf16", mm(xr, wr, ttnn.bfloat16, ttnn.bfloat16, ttnn.bfloat16), ref_r.to(torch.bfloat16))
        stats("small_f32", mm(xr, wr, ttnn.float32, ttnn.float32, ttnn.float32), ref_r)

        # rms norm on the reference GEMM output
        xb = ref_gemm.to(torch.bfloat16)
        wn = sd["hidden_norm.weight"]
        ref_n = R.rmsnorm(xb, wn).float()
        tx = ttnn.from_torch(xb.float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        tw = ttnn.from_torch(wn.float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        out = ttnn.to_torch(ttnn.rms_norm(tx, weight=tw, epsilon=1e-6)).float()
        stats("rmsnorm_bf16", out, ref_n)
        tx32 = ttnn.from_torch(xb.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        tw32 = ttnn.from_torch(wn.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        try:
            out32 = ttnn.to_torch(ttnn.rms_norm(tx32, weight=tw32, epsilon=1e-6)).float()
            stats("rmsnorm_f32", out32, ref_n)
        except Exception as e:
            print("rmsnorm_f32 FAIL", str(e)[:150], flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
