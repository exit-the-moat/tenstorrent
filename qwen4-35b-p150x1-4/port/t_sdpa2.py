"""Probe 2: which mask form gives the windowed-causal result at q offset 64."""
import torch
import ttnn


def torch_ref(q, k, v, q_start=64):
    nq, nkv = q.shape[1], k.shape[1]
    kk = k.float().repeat_interleave(nq // nkv, dim=1)
    vv = v.float().repeat_interleave(nq // nkv, dim=1)
    sq, sk = q.shape[-2], k.shape[-2]
    qpos = torch.arange(q_start, q_start + sq).view(1, 1, -1, 1)
    kpos = torch.arange(sk).view(1, 1, 1, -1)
    mask = kpos <= qpos
    return torch.nn.functional.scaled_dot_product_attention(
        q.float(), kk, vv, attn_mask=~mask, scale=128 ** -0.5, is_causal=False), mask


def pcc(a, b):
    a = a.flatten().float() - a.float().mean()
    b = b.flatten().float() - b.float().mean()
    return float((a @ b) / (a.norm() * b.norm()))


def main():
    dev = ttnn.open_device(device_id=0)
    try:
        grid = dev.compute_with_storage_grid_size()
        torch.manual_seed(7)
        q = torch.randn(1, 16, 64, 128).to(torch.bfloat16)
        k = torch.randn(1, 2, 128, 128).to(torch.bfloat16)
        v = torch.randn(1, 2, 128, 128).to(torch.bfloat16)
        ref, mask = torch_ref(q, k, v)
        pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid,
                                    q_chunk_size=64, k_chunk_size=64, exp_approx_mode=False)
        ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
                                               fp32_dest_acc_en=True, packer_l1_acc=False)
        tq = ttnn.from_torch(q, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        tk = ttnn.from_torch(k, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        tv = ttnn.from_torch(v, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        add = torch.where(mask, 0.0, float("-inf")).to(torch.bfloat16)
        variants = {
            "causal_only": dict(is_causal=True),
            "add_bf16": dict(attn_mask=ttnn.from_torch(add, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev), is_causal=False),
            "add_f32": dict(attn_mask=ttnn.from_torch(add.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev), is_causal=False),
            "bool": dict(attn_mask=ttnn.from_torch(mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev), is_causal=False),
            "add_bcast": dict(attn_mask=ttnn.from_torch(add[:, :1], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev), is_causal=False),
        }
        for name, kw in variants.items():
            try:
                out = ttnn.transformer.scaled_dot_product_attention(
                    tq, tk, tv, scale=128 ** -0.5, program_config=pc,
                    compute_kernel_config=ckc, **kw)
                o = ttnn.to_torch(out).float()
                print("OK", name, "PCC all %.5f rows0-8 %.5f maxabs %.4f" % (
                    pcc(o, ref), pcc(o[..., :8, :], ref[..., :8, :]),
                    (o[..., :8, :] - ref[..., :8, :]).abs().max().item()), flush=True)
            except Exception as e:
                print("FAIL", name, type(e).__name__, str(e)[:300], flush=True)
        d = (ttnn.transformer.scaled_dot_product_attention.__doc__ or "")
        i = d.find("attn_mask")
        print("DOC:", d[i:i + 700].replace("\n", " "), flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
