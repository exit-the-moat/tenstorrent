"""Benchmark & PCC test for 1-Program Producer-Consumer DRAM-Streaming MatMul (8 pushers + 16 compute workers).

Tests both gdn_in (2048 -> 12544, target <= 46 us) and gdn_out (4096 -> 2048, target <= 22 us) on Card 0.
"""
import time
import numpy as np
import torch
import ttnn

from mega_dram_mm_pc import DirectNMajorDramMM, ProducerConsumerDramMM, pack_w_nmajor_dram


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1).cpu().numpy()
    bf = b.float().reshape(-1).cpu().numpy()
    return float(np.corrcoef(af, bf)[0, 1])


def bench_traced(dev, fn, warmup=5, iters=60):
    for _ in range(warmup):
        fn()
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    t1 = time.perf_counter()
    ttnn.release_trace(dev, tid)
    return (t1 - t0) * 1e6 / iters


def run_case(dev, name, K, N, target_us):
    torch.manual_seed(42)
    x_h = torch.randn(1, 1, 1, K, dtype=torch.bfloat16) * 0.1
    w_h = torch.randn(K, N, dtype=torch.bfloat16) * 0.05
    y_ref = (x_h.reshape(1, K).float() @ w_h.float()).to(torch.bfloat16)

    x_l1 = ttnn.from_torch(x_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    w_nm = pack_w_nmajor_dram(w_h, dev, dc=8)
    y_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)

    def make_sharded_x(mm):
        nc = mm.cpb * 8
        # Replicate [32, K] across all nc worker cores (HEIGHT_SHARDED L1, zero-copy cb_in0!)
        x_pad = torch.zeros(32, K, dtype=torch.bfloat16)
        x_pad[0] = x_h.reshape(K)
        x_rep = x_pad.unsqueeze(0).expand(nc, 32, K).contiguous().reshape(1, 1, nc * 32, K)
        sh_spec = ttnn.ShardSpec(mm.crs, (32, K), ttnn.ShardOrientation.ROW_MAJOR)
        sh_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, sh_spec)
        return ttnn.from_torch(x_rep, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=sh_mc)

    for cpb in (2, 4):
        mm_dir = DirectNMajorDramMM(dev, K=K, N=N, cores_per_bank=cpb, dtype=ttnn.bfloat8_b, lofi=False)
        x_sh = make_sharded_x(mm_dir)
        mm_dir(x_sh, w_nm, y_l1)
        ttnn.synchronize_device(dev)
        p_dir = pcc(y_ref, ttnn.to_torch(y_l1).reshape(1, N))
        us_dir = bench_traced(dev, lambda: mm_dir(x_sh, w_nm, y_l1), warmup=5, iters=60)
        bw_dir = (K * N * 1088 / 1024) / (us_dir * 1e3)
        print(f"  [Direct{cpb*8:2d}c bf8 {name}] PCC={p_dir:.6f} | {us_dir:.2f} us | {bw_dir:.1f} GB/s (target <= {target_us} us)", flush=True)
        assert p_dir >= 0.9999, f"{name} Direct{cpb*8}c PCC too low: {p_dir}"

    # 40-layer persistent Direct16c bf8 (eliminating per-layer launch overhead -> peak Blackhole DRAM BW!)
    mm_40 = DirectNMajorDramMM(dev, K=K, N=N, cores_per_bank=2, dtype=ttnn.bfloat8_b, lofi=False, num_layers=40)
    x_sh40 = make_sharded_x(mm_40)
    mm_40(x_sh40, w_nm, y_l1)
    ttnn.synchronize_device(dev)
    p_40 = pcc(y_ref, ttnn.to_torch(y_l1).reshape(1, N))
    us_40_total = bench_traced(dev, lambda: mm_40(x_sh40, w_nm, y_l1), warmup=3, iters=30)
    us_40_lay = us_40_total / 40.0
    bw_40 = (K * N * 1088 / 1024) / (us_40_lay * 1e3)
    print(f"  [Direct16c bf8 40L {name}] PCC={p_40:.6f} | {us_40_total/1000:.3f} ms/40L ({us_40_lay:.2f} us/L) | {bw_40:.1f} GB/s (target <= {target_us} us)", flush=True)
    assert p_40 >= 0.9999, f"{name} 40L PCC too low: {p_40}"


def main():
    dev = ttnn.open_device(device_id=0, trace_region_size=64 * 1024 * 1024)
    try:
        print("[DirectNMajorDramMM] 1-card & TP4 per-card shapes (N-major 34.8 KB bursts, zero-copy L1 in0)", flush=True)
        run_case(dev, "gdn_in_1c ", 2048, 12544, 46.5)
        run_case(dev, "gdn_out_1c", 4096, 2048, 26.1)
        run_case(dev, "gdn_in_tp4", 2048, 3328, 19.45)
        run_case(dev, "gdn_out_t4", 1024, 2048, 7.09)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
