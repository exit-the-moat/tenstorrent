"""Probe 3: basic SDPA correctness and mask orientation/semantics."""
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
        # square case
        b, nh, nkv, s = 1, 4, 1, 64
        q = torch.randn(b, nh, s, D).to(torch.bfloat16)
        k = torch.randn(b, nkv, s, D).to(torch.bfloat16)
        v = torch.randn(b, nkv, s, D).to(torch.bfloat16)
        kk = k.float().repeat_interleave(nh // nkv, dim=1)
        vv = v.float().repeat_interleave(nh // nkv, dim=1)

        full = torch.nn.functional.scaled_dot_product_attention(q.float(), kk, vv, is_causal=False, scale=SCALE)
        causal = torch.nn.functional.scaled_dot_product_attention(q.float(), kk, vv, is_causal=True, scale=SCALE)

        pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid,
                                    q_chunk_size=64, k_chunk_size=64, exp_approx_mode=False)
        ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
                                               fp32_dest_acc_en=True, packer_l1_acc=False)
        tq = ttnn.from_torch(q, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        tk = ttnn.from_torch(k, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        tv = ttnn.from_torch(v, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

        def run(name, **kw):
            try:
                o = ttnn.to_torch(ttnn.transformer.scaled_dot_product_attention(
                    tq, tk, tv, scale=SCALE, program_config=pc, compute_kernel_config=ckc, **kw)).float()
                print("OK", name, "PCC_full %.5f PCC_causal %.5f" % (pcc(o, full), pcc(o, causal)), flush=True)
                return o
            except Exception as e:
                print("FAIL", name, type(e).__name__, str(e)[:250], flush=True)
                return None

        run("no_mask_notcausal", is_causal=False)
        run("no_mask_causal", is_causal=True)

        # masks: allow only key 0 (0 allowed, -inf blocked)
        m_key0 = torch.full((s, s), float("-inf"), dtype=torch.bfloat16)
        m_key0[:, 0] = 0.0
        o = run("mask_key0_add", attn_mask=ttnn.from_torch(m_key0.view(1, 1, s, s), dtype=ttnn.bfloat16,
                                                           layout=ttnn.TILE_LAYOUT, device=dev), is_causal=False)
        if o is not None:
            print("  op row0 first/mean", o[0, 0, 0, :4].tolist(), " v_key0", vv[0, 0, 0, :4].tolist(), flush=True)

        # causal additive mask
        qpos = torch.arange(s).view(-1, 1)
        kpos = torch.arange(s).view(1, -1)
        add = torch.where(kpos <= qpos, 0.0, float("-inf")).to(torch.bfloat16)
        o = run("mask_causal_add", attn_mask=ttnn.from_torch(add.view(1, 1, s, s), dtype=ttnn.bfloat16,
                                                             layout=ttnn.TILE_LAYOUT, device=dev), is_causal=False)
        if o is not None:
            print("  causal-add vs full %.5f vs causal %.5f" % (pcc(o, full), pcc(o, causal)), flush=True)
        # transposed causal mask
        addT = add.T.contiguous()
        o = run("mask_causal_T", attn_mask=ttnn.from_torch(addT.view(1, 1, s, s), dtype=ttnn.bfloat16,
                                                           layout=ttnn.TILE_LAYOUT, device=dev), is_causal=False)
        # sliding window causal
        run("sliding_window", is_causal=True, sliding_window_size=16)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
