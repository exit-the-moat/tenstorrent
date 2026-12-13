"""Standalone 1-card unit test & traced benchmark for Q4_DF2_FAST_RMSN=1 (_fast_rmsn vs 1-core ttnn.rms_norm)."""
import os
import time
import numpy as np
import torch
import ttnn

os.environ["Q4_DF2_FAST_RMSN"] = "1"
from df2_fast_opt import _fast_rmsn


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
        w_l1 = ttnn.from_torch(w_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        y_ref = ttnn.rms_norm(x_l1, epsilon=1e-5, weight=w_l1, memory_config=ttnn.L1_MEMORY_CONFIG)
        y_fast = _fast_rmsn(x_l1, weight=w_l1, epsilon=1e-5, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.synchronize_device(dev)

        p = pcc(ttnn.to_torch(y_ref), ttnn.to_torch(y_fast))
        us_ref = bench_traced(dev, lambda: ttnn.rms_norm(x_l1, epsilon=1e-5, weight=w_l1, memory_config=ttnn.L1_MEMORY_CONFIG))
        us_fast = bench_traced(dev, lambda: _fast_rmsn(x_l1, weight=w_l1, epsilon=1e-5, memory_config=ttnn.L1_MEMORY_CONFIG))
        print(f"  [test_fast_rmsn M=8 H=2048] PCC={p:.6f} | 1-core={us_ref:.2f} us | 32c sharded={us_fast:.2f} us (speedup={us_ref/us_fast:.2f}x)", flush=True)
        assert p >= 0.99999, f"PCC too low: {p}"
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
