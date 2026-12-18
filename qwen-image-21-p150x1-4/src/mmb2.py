#!/usr/bin/env python3
"""img21: ttnn.matmul (2D mcast, auto / explicit program configs) vs minimal_matmul on the DiT shapes."""
import math, sys, time, torch, ttnn
sys.path.insert(0, "/opt/ep3/qi21/model")
from qi21_tt import open_dev
fidn = sys.argv[1] if len(sys.argv) > 1 else "HiFi2"
dev = open_dev(); g = dev.compute_with_storage_grid_size()
cc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=getattr(ttnn.MathFidelity, fidn), math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
def tm(fn):
    y = fn(); ttnn.synchronize_device(dev); ttnn.deallocate(y)
    t0 = time.time()
    for _ in range(10):
        y = fn(); ttnn.deallocate(y)
    ttnn.synchronize_device(dev); return (time.time() - t0) / 10
for M, K, N in [(8160, 4096, 12288), (8160, 12288, 4096), (8160, 4096, 4096)]:
    x = ttnn.from_torch(torch.randn(1, 1, M, K), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    w = ttnn.from_torch(torch.randn(K, N) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    for gy, gx in ((10, 11), (8, 11), (10, 10), (8, 8)):
        try:
            dt = tm(lambda: ttnn.matmul(x, w, core_grid=ttnn.CoreGrid(y=gy, x=gx), compute_kernel_config=cc, dtype=ttnn.bfloat16))
            print(f"auto grid {gy}x{gx} {(M,K,N)}: {dt*1e3:.3f} ms {2*M*K*N/dt/1e12:.1f} TFLOPS", flush=True)
        except Exception as e:
            print("fail auto", gy, gx, str(e)[:100], flush=True)
    Mt, Kt, Nt = M // 32, K // 32, N // 32
    for gy, gx in ((10, 11), (8, 11)):
        pm, pn = math.ceil(Mt / gy), math.ceil(Nt / gx)
        for ibw in (2, 4, 8):
            for sh, sw in ((1, 4), (2, 2), (4, 1), (1, 8), (2, 4)):
                if pm % sh or pn % sw: continue
                pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(compute_with_storage_grid_size=(gx, gy), in0_block_w=ibw, out_subblock_h=sh, out_subblock_w=sw,
                                                                     per_core_M=pm, per_core_N=pn, transpose_mcast=False, fused_activation=None, fuse_batch=True)
                try:
                    dt = tm(lambda: ttnn.matmul(x, w, program_config=pc, compute_kernel_config=cc, dtype=ttnn.bfloat16))
                    print(f"2d {gy}x{gx} ibw{ibw} sub{sh}x{sw} pm{pm} pn{pn} {(M,K,N)}: {dt*1e3:.3f} ms {2*M*K*N/dt/1e12:.1f} TFLOPS", flush=True)
                except Exception as e:
                    print("fail 2d", gy, gx, ibw, sh, sw, str(e)[:80], flush=True)
    ttnn.deallocate(x); ttnn.deallocate(w)
ttnn.close_mesh_device(dev)
