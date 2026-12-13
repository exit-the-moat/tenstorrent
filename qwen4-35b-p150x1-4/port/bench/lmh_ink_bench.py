# mk6 standalone bench: Inkling LMHead (ink_lmh.LMHead, lmh_dm/lmh_compute kernels) on the Qwen4 lm_head shape
# [K 2048 x V 248320] bf4 N-major. Traced, 50 replays x 3 blocks, median (as mk5 lmh_bench3). PCC and argmax vs torch
# on the dequantized bf4 weight (32 random inputs). Ideal = V x K x 0.5625 B / 496 GB/s = 576.7 us.
import os, sys, time, statistics, torch, ttnn
os.environ.setdefault("INK_KDIR", "/w/mk6/ink_lmh/kernels")
sys.path.insert(0, "/w/mk6/ink_lmh")
from ink_lmh import LMHead
K = 2048; V = 248320; KT = K // 32; NT = V // 32
IDEAL = V * K * 0.5625 / 496e9 * 1e6
dev = ttnn.open_device(device_id=0, l1_small_size=32768)
torch.manual_seed(0)
head = torch.randn(K, V) * 0.02
hn = ttnn.from_torch(LMHead.nmajor(head), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
wq = ttnn.to_torch(hn).float().reshape(NT, KT, 32, 32).permute(1, 2, 0, 3).reshape(K, V)
up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, V]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
xs = [torch.randn(1, 1, 1, K).bfloat16() for _ in range(32)]
def trace_time(f, n=50):
    f(); ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    f()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ts = []
    for _ in range(3):
        t0 = time.time()
        for _ in range(n):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        ts.append((time.time() - t0) / n * 1e6)
    ttnn.release_trace(dev, tid)
    return statistics.median(ts), ts
def check(lm):
    pccs, am_ok = [], 0
    for x in xs:
        lm(up(x), out=out)
        lg = ttnn.to_torch(out).float().reshape(-1)[:V]
        ref = x.float().reshape(-1) @ wq
        pccs.append(torch.corrcoef(torch.stack([lg, ref]))[0, 1].item())
        am_ok += int(int(lg.argmax()) == int(ref.argmax()))
    return min(pccs), sum(pccs) / len(pccs), am_ok
x0 = up(xs[0])
cfgs = [(b, af, bk) for b in ("0", "1") for af in ("50", "56") for bk in (4, 8)]
for bank, af, bk in cfgs:
    tag = f"bank{bank}_af{af}_bk{bk}"
    try:
        os.environ["INK_LMH_BANK"] = bank; os.environ["INK_LMH_AF"] = af
        lm = LMHead(dev, hn, K, V, bk=bk)
        pmin, pmean, am = check(lm)
        med, ts = trace_time(lambda: lm(x0, out=out))
        print(f"LMHK {tag} median {med:.1f} us ({[round(t,1) for t in ts]}) {IDEAL/med*100:.1f} % of 496 GB/s"
              f" pcc min {pmin:.5f} mean {pmean:.5f} argmax {am}/32", flush=True)
    except Exception as e:
        print(f"LMHK {tag} FAILED {str(e)[:300]}", flush=True)
print(f"ideal {IDEAL:.1f} us", flush=True)
print("LMHK_DONE", flush=True)
ttnn.close_device(dev)
