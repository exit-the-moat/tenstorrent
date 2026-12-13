import time, torch, ttnn
torch.manual_seed(0)
dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=32768)
try:
    H, D = 4, 128
    for N, L in [(1000, 300), (784, 290), (1024, 256)]:
        q = torch.randn(1, H, N, D); k = torch.randn(1, H, N, D); v = torch.randn(1, H, N, D)
        qj = torch.randn(1, H, L, D); kj = torch.randn(1, H, L, D); vj = torch.randn(1, H, L, D)
        Q = torch.cat([q, qj], 2); K = torch.cat([k, kj], 2); V = torch.cat([v, vj], 2)
        ref = torch.nn.functional.scaled_dot_product_attention(Q, K, V)
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        cfg = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=dev.compute_with_storage_grid_size(), q_chunk_size=256, k_chunk_size=256, exp_approx_mode=False)
        ck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False)
        try:
            o, oj = ttnn.transformer.joint_scaled_dot_product_attention(up(q), up(k), up(v), up(qj), up(kj), up(vj), joint_strategy="rear", program_config=cfg, compute_kernel_config=ck)
            to = torch.cat([ttnn.to_torch(o)[:, :, :N], ttnn.to_torch(oj)[:, :, :L]], 2).float()
            print("JOINT", N, L, "shape", tuple(o.shape), tuple(oj.shape), "pcc", float(torch.corrcoef(torch.stack([to.flatten(), ref.flatten()]))[0, 1]), "maxerr", float((to - ref).abs().max()), flush=True)
        except Exception as e:
            print("JOINT_FAIL", N, L, repr(e)[:400], flush=True)
        # cu_window_seqlens on a single padded sequence: [0, N+L, pad]
        S = N + L; Sp = (S + 31) // 32 * 32
        Qp = torch.zeros(1, H, Sp, D); Kp = torch.zeros(1, H, Sp, D); Vp = torch.zeros(1, H, Sp, D)
        Qp[:, :, :S] = Q; Kp[:, :, :S] = K; Vp[:, :, :S] = V
        try:
            cu = ttnn.from_torch(torch.tensor([0, S, Sp], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            o = ttnn.transformer.scaled_dot_product_attention(up(Qp), up(Kp), up(Vp), is_causal=False, cu_window_seqlens=cu, program_config=cfg, compute_kernel_config=ck)
            to = ttnn.to_torch(o)[:, :, :S].float()
            print("CUWIN", N, L, "pcc", float(torch.corrcoef(torch.stack([to.flatten(), ref.flatten()]))[0, 1]), "maxerr", float((to - ref).abs().max()), flush=True)
        except Exception as e:
            print("CUWIN_FAIL", N, L, repr(e)[:400], flush=True)
finally:
    ttnn.close_mesh_device(dev)
print("TEST_DONE")
