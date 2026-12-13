"""Standalone Card 0 micro-test for 1-Op 64-Core FastRMSNorm64 vs 1-core ttnn.rms_norm (22.56 us)."""
import time
import numpy as np
import torch
import ttnn

from mega_fast_rmsn import FastRMSNorm64


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1).cpu().numpy()
    bf = b.float().reshape(-1).cpu().numpy()
    return float(np.corrcoef(af, bf)[0, 1])


def bench_traced(dev, fn, warmup=5, iters=100):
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


def main():
    dev = ttnn.open_device(device_id=0, trace_region_size=32 * 1024 * 1024)
    try:
        torch.manual_seed(42)
        x_h = torch.randn(1, 1, 8, 2048, dtype=torch.bfloat16)
        w_h = torch.randn(1, 1, 1, 2048, dtype=torch.bfloat16)
        x_l1 = ttnn.from_torch(x_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        w_dram = ttnn.from_torch(w_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out_l1 = ttnn.allocate_tensor_on_device(x_l1.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)

        rmsn64 = FastRMSNorm64(dev)
        y_ref = ttnn.rms_norm(x_l1, epsilon=1e-5, weight=w_dram, memory_config=ttnn.L1_MEMORY_CONFIG)
        y_64 = rmsn64(x_l1, w_dram, out_l1, m_rows=8)
        ttnn.synchronize_device(dev)

        us_ref = bench_traced(dev, lambda: ttnn.rms_norm(x_l1, epsilon=1e-5, weight=w_dram, memory_config=ttnn.L1_MEMORY_CONFIG))
        us_64 = bench_traced(dev, lambda: rmsn64(x_l1, w_dram, out_l1, m_rows=8))
        print(f"  [FastRMSNorm64 M=8 H=2048] 1-core={us_ref:.2f} us | 64c 1-op={us_64:.2f} us (speedup={us_ref/us_64:.2f}x)", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
