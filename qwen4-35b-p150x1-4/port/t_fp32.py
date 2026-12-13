"""Probe: does tt SDPA accept FP32 q/k/v (bf16 mask) and match the f32 reference?"""
import torch
import ttnn

D, SQ, SK = 128, 8, 72
SCALE = D ** -0.5


def main():
    dev = ttnn.open_device(device_id=0)
    try:
        grid = dev.compute_with_storage_grid_size()
        torch.manual_seed(3)
        q = torch.randn(1, 16, SQ, D)
        k = torch.randn(1, 2, SK, D)
        v = torch.randn(1, 2, SK, D)
        kk = k.repeat_interleave(8, dim=1)
        vv = v.repeat_interleave(8, dim=1)
        qpos = torch.arange(64, 64 + SQ).view(-1, 1)
        kpos = torch.arange(SK).view(1, -1)
        ref = torch.nn.functional.scaled_dot_product_attention(
            q, kk, vv, attn_mask=(kpos > qpos).view(1, 1, SQ, SK), scale=SCALE, is_causal=False)
        m = torch.where(kpos <= qpos, 0.0, float("-inf")).to(torch.bfloat16).view(1, 1, SQ, SK)

        pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid,
                                    q_chunk_size=32, k_chunk_size=32, exp_approx_mode=False)
        ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
                                               fp32_dest_acc_en=True, packer_l1_acc=False)
        for dt, name in ((ttnn.float32, "f32"), (ttnn.bfloat16, "bf16")):
            try:
                tq = ttnn.from_torch(q.to(torch.float32), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
                tk = ttnn.from_torch(k.to(torch.float32), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
                tv = ttnn.from_torch(v.to(torch.float32), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
                tm = ttnn.from_torch(m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                o = ttnn.to_torch(ttnn.transformer.scaled_dot_product_attention(
                    tq, tk, tv, attn_mask=tm, is_causal=False, scale=SCALE,
                    program_config=pc, compute_kernel_config=ckc)).float()
                d = (o - ref).abs()
                print("OK", name, "maxabs %.6f meanabs %.7f" % (d.max().item(), d.mean().item()), flush=True)
            except Exception as e:
                print("FAIL", name, type(e).__name__, str(e)[:200], flush=True)
        # matmul precision
        x = torch.randn(8, 2048).to(torch.bfloat16)
        w = torch.randn(2048, 2048).to(torch.bfloat16)
        ref2 = (x.float() @ w.float())
        for dt, name in ((ttnn.bfloat16, "mm_bf16"), (ttnn.float32, "mm_f32")):
            tx = ttnn.from_torch(x.float(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
            tw = ttnn.from_torch(w.float(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
            o = ttnn.to_torch(ttnn.matmul(tx, tw, compute_kernel_config=ckc)).float()
            d = (o - ref2).abs()
            print("OK", name, "maxabs %.6f meanabs %.7f reldiff %.2e" % (
                d.max().item(), d.mean().item(), (d / ref2.abs().clamp_min(1e-3)).mean().item()), flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
