# flash1: expert-pool sparse_matmul sweep (in0_block_w x math fidelity), traced device time + PCC vs the HiFi4 baseline.
import os, sys, time, itertools
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_stage as fs
from flash_card import HostExperts, H, I, K
from models.demos.blackhole.qwen36.tt.moe.decode import _build_sparse_matmul_config

dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=64 << 20)
he = HostExperts("4/4")
upl = fs.Uploader(dev)
S = int(os.environ.get("S", "320"))
pool = fs.ExpertPool(dev, 0, list(range(S)), upl, he.maps[0])
x = ttnn.from_torch(torch.randn(1, 1, 1, H, dtype=torch.bfloat16) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
pool.set_routing([3, 17, 40, 99, 150, 200, 250, 280, 300, 310][:K], [0.1] * K)

def run(bw_gu, bw_dn, fid):
    c = ttnn.WormholeComputeKernelConfig(math_fidelity=fid, fp32_dest_acc_en=True, packer_l1_acc=False)
    cg = _build_sparse_matmul_config(1, 2 * I, in0_block_w=bw_gu)
    cd = _build_sparse_matmul_config(1, H, in0_block_w=bw_dn)
    def f():
        ug = ttnn.sparse_matmul(x, pool.gu, sparsity=pool.sparsity, indices=pool.idx, memory_config=ttnn.L1_MEMORY_CONFIG,
                                output_tile=ttnn.Tile([32, 32]), program_config=cg, compute_kernel_config=c, dtype=ttnn.bfloat16)
        ug = ttnn.reshape(ug, (1, K, 1, 2 * I))
        g = ttnn.slice(ug, [0, 0, 0, 0], [1, K, 1, I]); u = ttnn.slice(ug, [0, 0, 0, I], [1, K, 1, 2 * I])
        a = ttnn.multiply(ttnn.multiply(ttnn.silu(g), u), pool.w)
        dn = ttnn.sparse_matmul(a, pool.dn, sparsity=pool.sparsity, indices=pool.idx, memory_config=ttnn.L1_MEMORY_CONFIG,
                                output_tile=ttnn.Tile([32, 32]), program_config=cd, compute_kernel_config=c,
                                is_input_a_sparse=True, dtype=ttnn.bfloat16)
        if dn.shape[-2] != 1:
            dn = ttnn.slice(dn, [0, 0, 0, 0], [1, K, 1, H])
        return ttnn.sum(ttnn.reshape(dn, (1, K, 1, H)), dim=1, keepdim=True)
    out = ttnn.to_torch(f()).float().reshape(-1)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(10):
        f()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t = time.time()
    for _ in range(5):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    dt = (time.time() - t) / 50
    ttnn.release_trace(dev, tid)
    return dt, out

base = None
for fid, bg, bd in itertools.product([ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi], [1, 2, 4, 8, 10], [1, 2, 4, 5, 10]):
    try:
        dt, out = run(bg, bd, fid)
    except Exception as e:
        print(f"[pool] {fid} bw {bg}/{bd} failed: {str(e)[:120]}", flush=True); continue
    if base is None:
        base = out
    pcc = torch.corrcoef(torch.stack([out, base]))[0, 1].item()
    print(f"[pool] {str(fid):22s} in0_block_w gu {bg:2d} dn {bd:2d}: {dt*1e6:7.1f} us  pcc vs base {pcc:.6f}  "
          f"({K * 2.765e6 / dt / 1e9:.0f} GB/s)", flush=True)
ttnn.close_device(dev)
print("POOL_DONE")
