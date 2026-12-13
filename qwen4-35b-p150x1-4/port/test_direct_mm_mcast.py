"""Verification & 40L persistent benchmark for drop-in DirectNMajorDramMM with 2-level 4-way in0 fanout.

Tests BOTH M=1 (Plain) and M=8 (DFlash2 verify) on L1-interleaved in0 (zero HEIGHT_SHARDED prep!),
verifying PCC >= 0.9999 and measuring 40L persistent latency on Card 0.
"""
import time
import numpy as np
import torch
import ttnn

from mega_dram_mm_pc import DirectNMajorDramMM, pack_w_nmajor_dram


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1).cpu().numpy()
    bf = b.float().reshape(-1).cpu().numpy()
    return float(np.corrcoef(af, bf)[0, 1])


def bench_traced(dev, fn, warmup=3, iters=30):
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


def run_mcast_case(dev, name, M, K, N):
    torch.manual_seed(42)
    x_h = torch.randn(1, 1, M, K, dtype=torch.bfloat16) * 0.1
    w_h = torch.randn(K, N, dtype=torch.bfloat16) * 0.05
    y_ref = (x_h.reshape(M, K).float() @ w_h.float()).to(torch.bfloat16)

    x_l1 = ttnn.from_torch(x_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    w_nm = pack_w_nmajor_dram(w_h, dev, dc=8, dtype=ttnn.bfloat8_b)
    y_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)

    mm = DirectNMajorDramMM(dev, K=K, N=N, cores_per_bank=2, dtype=ttnn.bfloat8_b, num_layers=1, use_mcast_in0=True)
    mm(x_l1, w_nm, y_l1)
    ttnn.synchronize_device(dev)
    p = pcc(y_ref, ttnn.to_torch(y_l1).reshape(M, N))
    us_1 = bench_traced(dev, lambda: mm(x_l1, w_nm, y_l1), warmup=5, iters=60)

    mm40 = DirectNMajorDramMM(dev, K=K, N=N, cores_per_bank=2, dtype=ttnn.bfloat8_b, num_layers=40, use_mcast_in0=True)
    mm40(x_l1, w_nm, y_l1)
    ttnn.synchronize_device(dev)
    us_40 = bench_traced(dev, lambda: mm40(x_l1, w_nm, y_l1), warmup=3, iters=30) / 40.0
    bw = (K * N * 1088 / 1024) / (us_40 * 1e3)
    print(f"  [M={M} {name}] PCC={p:.6f} | 1L={us_1:.2f} us | 40L={us_40:.2f} us/L ({bw:.1f} GB/s)", flush=True)
    assert p >= 0.9999, f"{name} M={M} PCC too low: {p}"


def main():
    dev = ttnn.open_device(device_id=0, trace_region_size=64 * 1024 * 1024)
    try:
        print("[DirectNMajorDramMM + 2-level 4-way in0 fanout] Drop-in L1 interleaved M=1 & M=8", flush=True)
        for M in (1, 8):
            run_mcast_case(dev, "gdn_in_1c ", M, 2048, 12544)
            run_mcast_case(dev, "gdn_out_1c", M, 4096, 2048)
            run_mcast_case(dev, "gdn_in_tp4", M, 2048, 3328)
            run_mcast_case(dev, "gdn_out_t4", M, 1024, 2048)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
