#!/usr/bin/env python3
"""img21 edit: SDPA (q = 8160 image rows, K/V = 8160 + P prefix rows, 32 x 128, BF8, HiFi2) and the per-step K/V concat
of the cached prefix, for P = 0 / 4209 / 12477 / 41149; chunk sweep. 10 calls per timing."""
import sys, time, torch, ttnn
sys.path.insert(0, "/opt/ep3/qi21/edit")
from qi21_tt import open_dev
dev = open_dev(); g = dev.compute_with_storage_grid_size()
cc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=False)
N = 8160
mk = lambda s: ttnn.from_torch(torch.randn(*s), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
def tm(fn, n=10):
    y = fn(); ttnn.synchronize_device(dev); ttnn.deallocate(y); t0 = time.time()
    for _ in range(n): y = fn(); ttnn.deallocate(y)
    ttnn.synchronize_device(dev); return (time.time() - t0) / n
q = mk((1, 32, N, 128)); k = mk((1, 32, N, 128))
for P in (128, 4224, 12480, 41152):
    kp = mk((1, 32, P, 128))
    tc = tm(lambda: ttnn.concat([k, kp], dim=2))
    K = ttnn.concat([k, kp], dim=2); V = ttnn.concat([k, kp], dim=2)
    fl = 4 * N * (N + P) * 4096
    for qc, kc in ((256, 512), (256, 256), (128, 512), (512, 256), (256, 1024), (128, 1024), (512, 512)):
        pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(g.x, g.y), q_chunk_size=qc, k_chunk_size=kc, exp_approx_mode=False)
        try:
            t = tm(lambda: ttnn.transformer.scaled_dot_product_attention(q, K, V, is_causal=False, program_config=pc, compute_kernel_config=cc))
            print(f"P {P} sdpa {qc}x{kc}: {t*1e3:.2f} ms {fl/t/1e12:.1f} TFLOPS | concat k {tc*1e3:.2f} ms", flush=True)
        except Exception as e:
            print(f"P {P} sdpa {qc}x{kc}: fail {str(e)[:60]}", flush=True)
    for t_ in (kp, K, V): ttnn.deallocate(t_)
ttnn.close_mesh_device(dev)
