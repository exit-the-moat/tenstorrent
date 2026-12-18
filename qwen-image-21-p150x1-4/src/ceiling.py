#!/usr/bin/env python3
"""img21: sustained ceiling: the DiT step reduced to its useful work only (per block: qkv, SDPA, out, SwiGLU ff1, ff2 on
BF8 operands with the tuned blockings; no norms, rope, residual, casts), traced, replayed for ~40 s. Reports wall time per
32-block step, TFLOPS and the efficiency vs the spec peak; the job log adds the mean clock / power.
Usage: ceiling.py <LoFi|HiFi2> [seconds]"""
import sys, time, torch, ttnn
sys.path.insert(0, "/opt/ep3/qi21/model")
from qi21_tt import open_dev, MM_TUNED, MM_TUNED_LOFI
fidn = sys.argv[1]; dur = float(sys.argv[2]) if len(sys.argv) > 2 else 40
tab = MM_TUNED_LOFI if fidn == "LoFi" else MM_TUNED
dev = open_dev(); g = dev.compute_with_storage_grid_size()
cc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=getattr(ttnn.MathFidelity, fidn), math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
ccs = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=False)
pcs = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(g.x, g.y), q_chunk_size=256, k_chunk_size=512, exp_approx_mode=False)
N, D, F, P = 8160, 4096, 12288, 135
bf8 = ttnn.bfloat8_b
mk = lambda *s: ttnn.from_torch(torch.randn(*s) * 0.05, dtype=bf8, layout=ttnn.TILE_LAYOUT, device=dev)
x = mk(1, 1, N, D); Wqkv = mk(D, 3 * D); Wo = mk(D, D); W1 = mk(D, 2 * F); W2 = mk(F, D)
q = mk(1, 32, N, 128); K = mk(1, 32, N + 160, 128); V = mk(1, 32, N + 160, 128)
def cfg(M, Kd, Nn):
    b = tab[(M, Kd, Nn)]
    return ttnn.MinimalMatmulConfig(M_block_size=b[0], K_block_size=b[1], N_block_size=b[2], subblock_h=b[3], subblock_w=b[4], compute_with_storage_grid_size=g)
def block():
    a = ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=Wqkv, config=cfg(N, D, 3 * D), compute_kernel_config=cc, dtype=bf8); ttnn.deallocate(a)
    o = ttnn.transformer.scaled_dot_product_attention(q, K, V, is_causal=False, program_config=pcs, compute_kernel_config=ccs); ttnn.deallocate(o)
    a = ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=Wo, config=cfg(N, D, D), compute_kernel_config=cc, dtype=bf8); ttnn.deallocate(a)
    f = ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=W1, config=cfg(N, D, 2 * F), compute_kernel_config=cc, dtype=bf8, fuse_swiglu=True)
    a = ttnn.experimental.minimal_matmul(input_tensor=f, weight_tensor=W2, config=cfg(N, F, D), compute_kernel_config=cc, dtype=bf8); ttnn.deallocate(a); ttnn.deallocate(f)
for _ in range(2): block()
ttnn.synchronize_device(dev)
tid = ttnn.begin_trace_capture(dev, cq_id=0)
for _ in range(32): block()
ttnn.end_trace_capture(dev, tid, cq_id=0); ttnn.synchronize_device(dev)
t0 = time.time(); n = 0
while time.time() - t0 < dur:
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False); n += 1
    if n % 5 == 0: ttnn.synchronize_device(dev)
ttnn.synchronize_device(dev); dt = (time.time() - t0) / n
mm = 2 * N * 32 * (3 * D * D + D * D + 2 * D * F + F * D); att = 32 * 4 * N * (N + P) * D
peak_mm = 120 * 1.35e9 * 4096 / (1 if fidn == "LoFi" else 2); peak_att = 120 * 1.35e9 * 4096 / 2
ideal = mm / peak_mm + att / peak_att
print(f"RESULT {fidn}: {n} steps, {dt:.4f} s per 32-block useful-work step, {(mm+att)/dt/1e12:.1f} TFLOPS, efficiency vs spec {ideal/dt:.3f}", flush=True)
ttnn.release_trace(dev, tid); ttnn.close_mesh_device(dev)
