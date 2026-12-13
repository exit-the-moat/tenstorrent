"""Probe 5: GQA (16 q / 2 kv) with additive mask; does repeating KV fix it?"""
import torch
import ttnn

D = 128
SCALE = D ** -0.5


def pcc(a, b):
    a = a.flatten().float() - a.float().mean()
    b = b.flatten().float() - b.float().mean()
    return float((a @ b) / (a.norm() * b.norm()))


def main():
    dev = ttnn.open_device(device_id=0)
    try:
        grid = dev.compute_with_storage_grid_size()
        torch.manual_seed(7)
        b, nh, nkv, sq, sk = 1, 16, 2, 64, 128
        q = torch.randn(b, nh, sq, D).to(torch.bfloat16)
        k = torch.randn(b, nkv, sk, D).to(torch.bfloat16)
        v = torch.randn(b, nkv, sk, D).to(torch.bfloat16)
        kk = k.float().repeat_interleave(nh // nkv, dim=1)
        vv = v.float().repeat_interleave(nh // nkv, dim=1)
        qpos = torch.arange(64, 64 + sq).view(-1, 1)
        kpos = torch.arange(sk).view(1, -1)
        add = torch.where(kpos <= qpos, 0.0, float("-inf"))
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.float(), kk, vv, attn_mask=add.view(1, 1, sq, sk), is_causal=False, scale=SCALE)

        pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid,
                                    q_chunk_size=64, k_chunk_size=64, exp_approx_mode=False)
        ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
                                               fp32_dest_acc_en=True, packer_l1_acc=False)
        tq = ttnn.from_torch(q, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

        def run(name, kx, vx):
            tk = ttnn.from_torch(kx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            tv = ttnn.from_torch(vx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            tm = ttnn.from_torch(add.view(1, 1, sq, sk), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            try:
                o = ttnn.to_torch(ttnn.transformer.scaled_dot_product_attention(
                    tq, tk, tv, attn_mask=tm, is_causal=False, scale=SCALE,
                    program_config=pc, compute_kernel_config=ckc)).float()
                print("OK", name, "PCC %.5f maxabs %.4f" % (pcc(o, ref), (o - ref).abs().max().item()), flush=True)
            except Exception as e:
                print("FAIL", name, type(e).__name__, str(e)[:250], flush=True)

        run("gqa_2kv", k, v)
        run("kv_repeated", kk.to(torch.bfloat16), vv.to(torch.bfloat16))
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
