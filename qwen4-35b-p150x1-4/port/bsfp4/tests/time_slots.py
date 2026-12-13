"""bsfp4: traced time of ONE card's share ExpertMM4.fused(slots=(0, S)) for S = 2 / 4 / 8 (EP=4 / EP=2 / 1 card) on 1 card,
plus its bitwise check vs the full call's rows (split calls first, on fresh L1)."""
import os, sys, time, torch, ttnn
sys.path.insert(0, "/w/model-bsfp4")
import ink_w as W
import ink_bsfp4 as B
torch.manual_seed(0)
dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=64 * 1024 * 1024)
gu, dn = B.load(dev, 7, "gu"), B.load(dev, 7, "dn")
emm = B.ExpertMM4(dev)
up = lambda t, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT, m=ttnn.L1_MEMORY_CONFIG: ttnn.from_torch(t, dtype=dt, layout=lay, device=dev, memory_config=m)  # noqa: E731
ids = torch.randperm(W.E)[:W.K]
idt = up(ids.to(torch.int32).reshape(1, 1, 1, W.K), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
x = up(torch.randn(1, 1, 1, W.H).bfloat16())
mid = ttnn.allocate_tensor_on_device(ttnn.Shape([1, W.K, 1, gu.NT * 16]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, W.K, 1, dn.NT * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
SL = [int(s) for s in os.environ.get("SL", "2,4,8").split(",")]
got = {}
for S in SL:   # split calls first: stale L1 like a fresh card
    emm.fused(x, gu, dn, idt, W.K, slots=(0, S), mid=mid, out=out)
    got[S] = ttnn.to_torch(out).float().reshape(W.K, -1)[:S].clone()
ref = ttnn.to_torch(emm.fused(x, gu, dn, idt, W.K)).float().reshape(W.K, -1)
if os.environ.get("PROF"):
    for _ in range(5):
        emm.fused(x, gu, dn, idt, W.K, slots=(0, SL[0]), mid=mid, out=out)
    ttnn.synchronize_device(dev); ttnn.ReadDeviceProfiler(dev); ttnn.close_device(dev); print("TSL_PROF_DONE"); raise SystemExit(0)


def timed(fn, n=50):
    fn(); ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(4):
        fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t = time.perf_counter()
    for _ in range(n):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    dt = (time.perf_counter() - t) / (4 * n); ttnn.release_trace(dev, tid); return dt


for S in SL:
    dt = timed(lambda: emm.fused(x, gu, dn, idt, W.K, slots=(0, S), mid=mid, out=out))
    mb = S / 8 * 36.4
    print(f"TSL slots 0..{S}: {dt * 1e6:.1f} us ({mb / dt / 1e3:.0f} GB/s), equal to full {bool(torch.equal(got[S], ref[:S]))} rel {((got[S] - ref[:S]).norm() / ref[:S].norm()).item():.2e} finite {bool(torch.isfinite(got[S]).all())}", flush=True)
ttnn.close_device(dev); print("TSL_DONE")
