"""Probe: windowed SDPA (q chunk at offset 64 over a 72-position KV, padded to 64/128)."""
import torch
import ttnn


def torch_ref(q, k, v, q_start):
    # q [1,16,Sq,128], k/v [1,2,Sk,128]; GQA repeat; windowed causal at q_start
    nq = q.shape[1]
    nkv = k.shape[1]
    kk = k.float().repeat_interleave(nq // nkv, dim=1)
    vv = v.float().repeat_interleave(nq // nkv, dim=1)
    sq, sk = q.shape[-2], k.shape[-2]
    qpos = torch.arange(q_start, q_start + sq).view(1, 1, -1, 1)
    kpos = torch.arange(sk).view(1, 1, 1, -1)
    mask = kpos <= qpos
    out = torch.nn.functional.scaled_dot_product_attention(
        q.float(), kk, vv, attn_mask=~mask, scale=128 ** -0.5, is_causal=False)
    return out


def pcc(a, b):
    a = a.flatten().float()
    b = b.flatten().float()
    a = a - a.mean()
    b = b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def main():
    dev = ttnn.open_device(device_id=0)
    try:
        grid = dev.compute_with_storage_grid_size()
        print("grid", grid, flush=True)
        torch.manual_seed(7)
        q = torch.randn(1, 16, 64, 128).to(torch.bfloat16)
        k = torch.randn(1, 2, 128, 128).to(torch.bfloat16)
        v = torch.randn(1, 2, 128, 128).to(torch.bfloat16)
        ref = torch_ref(q, k, v, 64)

        pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid,
                                    q_chunk_size=64, k_chunk_size=64, exp_approx_mode=False)
        ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
                                               fp32_dest_acc_en=True, packer_l1_acc=False)
        tq = ttnn.from_torch(q, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        tk = ttnn.from_torch(k, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        tv = ttnn.from_torch(v, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        for kw in ({"windowed_q_token_offset": 64, "is_causal": True},
                   {"attn_mask": None, "is_causal": False}):
            try:
                out = ttnn.transformer.scaled_dot_product_attention(
                    tq, tk, tv, scale=128 ** -0.5, program_config=pc,
                    compute_kernel_config=ckc, **kw)
                o = ttnn.to_torch(out).float()
                print("OK", kw.keys(), "shape", tuple(o.shape),
                      "PCC all %.5f rows0-8 %.5f" % (pcc(o, ref), pcc(o[..., :8, :], ref[..., :8, :])),
                      "maxabs rows %.4f" % (o[..., :8, :] - ref[..., :8, :]).abs().max().item(),
                      flush=True)
            except Exception as e:
                print("FAIL", kw.keys(), type(e).__name__, str(e)[:400], flush=True)
        print("SILU", hasattr(ttnn, "silu"), "NEG", hasattr(ttnn, "neg"), "CONCAT", hasattr(ttnn, "concat"))
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
