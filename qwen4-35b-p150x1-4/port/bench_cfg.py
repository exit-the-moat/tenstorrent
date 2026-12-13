# flash1: matmul program-config sweep for the one-row decode matmuls (Gated Residual, shared expert, router).
import os, sys, time, itertools
import torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")

dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=64 << 20)
CKC = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False)
CKC2 = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, packer_l1_acc=True)
grid = dev.compute_with_storage_grid_size()


def cfg1d(n, k, bw, max_cores=None):
    nt = n // 32
    best = 1
    lim = max_cores or grid.x * grid.y
    for c in range(1, min(lim, nt) + 1):
        if nt % c == 0:
            best = c
    pcn = nt // best
    cx = min(best, grid.x); cy = -(-best // grid.x)
    while cx * cy != best:      # need an exact rectangle
        cx -= 1; cy = -(-best // cx)
        if cx * cy == best:
            break
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(cx, cy), in0_block_w=bw, out_subblock_h=1, out_subblock_w=1,
        out_block_h=1, out_block_w=pcn, per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=True)


def timeit(f, n=10):
    f(); ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(n):
        f()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t = time.time()
    for _ in range(5):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    ttnn.release_trace(dev, tid)
    return (time.time() - t) / (5 * n) * 1e6


def W(k, n, dt=ttnn.bfloat8_b):
    return ttnn.from_torch(torch.randn(k, n) * 0.02, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)


def X(k):
    return ttnn.from_torch(torch.randn(1, 1, 1, k), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)


shapes = {"gr_down_flat 10240x320": (10240, 320), "gr_down_stream 2560x320": (2560, 320), "gr_up_flat 320x10240": (320, 10240),
          "gr_up_stream 320x2560": (320, 2560), "shared_gu 2560x640": (2560, 640), "shared_d 640x2560": (640, 2560),
          "router 2560x512 bf16": (2560, 512), "gdn_qkv 2560x10240": (2560, 10240), "gdn_out 6144x2560": (6144, 2560),
          "attn_q 2560x12288": (2560, 12288), "attn_o 6144x2560": (6144, 2560), "lm_head 2560x248320": (2560, 248320)}
for name, (k, n) in shapes.items():
    w = W(k, n, ttnn.bfloat16 if "bf16" in name else ttnn.bfloat8_b); x = X(k)
    res = [("default", timeit(lambda: ttnn.matmul(x, w, compute_kernel_config=CKC)))]
    kt = k // 32
    for bw in [b for b in (1, 2, 4, 5, 8, 10, 16, 20, 32, 40) if kt % b == 0]:
        for fid, ck in (("HiFi4", CKC), ("HiFi2", CKC2)):
            try:
                c = cfg1d(n, k, bw)
                t = timeit(lambda: ttnn.matmul(x, w, program_config=c, compute_kernel_config=ck))
                res.append((f"1d bw{bw} {fid}", t))
            except Exception as e:
                res.append((f"1d bw{bw} {fid} FAIL {str(e)[:60]}", 1e9))
    res.sort(key=lambda r: r[1])
    gbs = k * n * (2 if "bf16" in name else 1.0625) / (res[0][1] * 1e-6) / 1e9
    print(f"[cfg] {name:26s} default {res[[r[0] for r in res].index('default')][1]:8.1f} us | best {res[0][0]:18s} {res[0][1]:8.1f} us ({gbs:.0f} GB/s) | 2nd {res[1][0]} {res[1][1]:.1f}", flush=True)
    ttnn.deallocate(w)
# batched form of the Gated Residual matmul
hb = ttnn.from_torch(torch.randn(1, 4, 1, 2560), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
wb = ttnn.from_torch(torch.randn(1, 4, 2560, 320) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
print(f"[cfg] gr bmm [1,4,1,2560]x[1,4,2560,320] default {timeit(lambda: ttnn.matmul(hb, wb, compute_kernel_config=CKC)):.1f} us", flush=True)
hs = [ttnn.from_torch(torch.randn(1, 1, 1, 2560), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) for _ in range(4)]
ws = [W(2560, 320) for _ in range(4)]
c = cfg1d(320, 2560, 10)
def four():
    y = ttnn.matmul(hs[0], ws[0], program_config=c, compute_kernel_config=CKC)
    for j in range(1, 4):
        y = ttnn.add(y, ttnn.matmul(hs[j], ws[j], program_config=c, compute_kernel_config=CKC))
    return y
print(f"[cfg] gr 4 x stream matmul bw10 + adds {timeit(four):.1f} us", flush=True)
print(f"[cfg] slice dim1 {timeit(lambda: ttnn.slice(hb, [0, 1, 0, 0], [1, 2, 1, 2560])):.1f} us", flush=True)
print(f"[cfg] reshape [1,4,1,2560]->[1,1,1,10240] {timeit(lambda: ttnn.reshape(hb, (1, 1, 1, 10240))):.1f} us", flush=True)
ttnn.close_device(dev)
print("CFG_DONE")
