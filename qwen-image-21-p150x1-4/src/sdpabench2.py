#!/usr/bin/env python3
"""img21 edit: SDPA with a long cached prefix (q 8160, K/V 8160 + 41152), BF8: fidelity / chunk / approx sweep,
with the error vs an fp32 torch reference on 2 heads (rel. RMSE)."""
import sys, time, torch, ttnn
sys.path.insert(0, "/opt/ep3/qi21/edit")
from qi21_tt import open_dev, to_t
dev = open_dev(); g = dev.compute_with_storage_grid_size()
N, P = 8160, 41152
torch.manual_seed(0)
Q = torch.randn(1, 32, N, 128); K = torch.randn(1, 32, N + P, 128); V = torch.randn(1, 32, N + P, 128)
up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
q, k, v = up(Q), up(K), up(V)
qb, kb, vb = (ttnn.to_torch(ttnn.from_torch(t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).float() for t in (Q[:, :2], K[:, :2], V[:, :2]))
ref = torch.nn.functional.scaled_dot_product_attention(qb, kb, vb)
fl = 4 * N * (N + P) * 4096
def tm(fn, n=6):
    y = fn(); ttnn.synchronize_device(dev); out = to_t(y)[:, :2].float(); ttnn.deallocate(y); t0 = time.time()
    for _ in range(n): y = fn(); ttnn.deallocate(y)
    ttnn.synchronize_device(dev); return (time.time() - t0) / n, out
for fid in ("HiFi2", "LoFi", "HiFi3"):
    for qc, kc, ex in ((256, 1024, False), (256, 1024, True), (256, 2048, False), (128, 2048, False), (512, 1024, False)):
        cc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=getattr(ttnn.MathFidelity, fid), math_approx_mode=ex, fp32_dest_acc_en=False, packer_l1_acc=False)
        pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(g.x, g.y), q_chunk_size=qc, k_chunk_size=kc, exp_approx_mode=ex)
        try:
            t, out = tm(lambda: ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=False, program_config=pc, compute_kernel_config=cc))
            rel = float((out - ref).norm() / ref.norm())
            print(f"{fid} {qc}x{kc} approx={ex}: {t*1e3:.2f} ms {fl/t/1e12:.1f} TFLOPS rel {rel:.4f}", flush=True)
        except Exception as e:
            print(f"{fid} {qc}x{kc} approx={ex}: fail {str(e)[:70]}", flush=True)
ttnn.close_mesh_device(dev)
