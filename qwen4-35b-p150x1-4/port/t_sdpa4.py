"""Probe 4: non-square SDPA (Sq=64, Sk=128) mask behaviour."""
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
        b, nh, nkv, sq, sk = 1, 4, 1, 64, 128
        q = torch.randn(b, nh, sq, D).to(torch.bfloat16)
        k = torch.randn(b, nkv, sk, D).to(torch.bfloat16)
        v = torch.randn(b, nkv, sk, D).to(torch.bfloat16)
        kk = k.float().repeat_interleave(nh // nkv, dim=1)
        vv = v.float().repeat_interleave(nh // nkv, dim=1)
        full = torch.nn.functional.scaled_dot_product_attention(q.float(), kk, vv, is_causal=False, scale=SCALE)

        pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid,
                                    q_chunk_size=64, k_chunk_size=64, exp_approx_mode=False)
        ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
                                               fp32_dest_acc_en=True, packer_l1_acc=False)
        tq = ttnn.from_torch(q, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        tk = ttnn.from_torch(k, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        tv = ttnn.from_torch(v, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

        def run(name, mask=None, **kw):
            try:
                a = dict(is_causal=False)
                if mask is not None:
                    a["attn_mask"] = ttnn.from_torch(mask.view(1, 1, *mask.shape[-2:]), dtype=ttnn.bfloat16,
                                                     layout=ttnn.TILE_LAYOUT, device=dev)
                a.update(kw)
                o = ttnn.to_torch(ttnn.transformer.scaled_dot_product_attention(
                    tq, tk, tv, scale=SCALE, program_config=pc, compute_kernel_config=ckc, **a)).float()
                print("OK %-22s PCC_full %.5f" % (name, pcc(o, full)), flush=True)
                return o
            except Exception as e:
                print("FAIL", name, type(e).__name__, str(e)[:250], flush=True)

        run("no_mask")
        run("mask_zeros", torch.zeros(sq, sk))

        m0 = torch.full((sq, sk), float("-inf")); m0[:, 0] = 0.0
        o = run("mask_key0", m0)
        if o is not None:
            print("  row0 out[:4]", o[0, 0, 0, :4].tolist(), " v_key0[:4]", vv[0, 0, 0, :4].tolist(),
                  " v_key64[:4]", vv[0, 0, 64, :4].tolist(), flush=True)
        # which key does "no mask" attention most resemble for row 0 of a causal-style mask?
        qpos = torch.arange(64, 64 + sq).view(-1, 1)
        kpos = torch.arange(sk).view(1, -1)
        add = torch.where(kpos <= qpos, 0.0, float("-inf"))
        o = run("mask_window_causal", add)
        if o is not None:
            print("  window-causal vs full %.5f" % pcc(o, full), flush=True)
            # compare against torch masked reference
            refm = torch.nn.functional.scaled_dot_product_attention(
                q.float(), kk, vv, attn_mask=add.view(1, 1, sq, sk), is_causal=False, scale=SCALE)
            print("  vs torch same mask %.5f maxabs %.4f" % (pcc(o, refm), (o - refm).abs().max().item()), flush=True)
        addT = add.T.contiguous()
        o = run("mask_window_causal_T", addT)
        if o is not None:
            print("  transposed vs torch add %.5f" % pcc(o, torch.nn.functional.scaled_dot_product_attention(
                q.float(), kk, vv, attn_mask=addT.view(1, 1, sq, sk), is_causal=False, scale=SCALE)), flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
