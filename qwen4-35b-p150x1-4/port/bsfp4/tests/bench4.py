"""bsfp4 tuning bench: ExpertMM4 on layer 0 (A in L1), rel err vs exact + traced time for gate_up and down."""
import os, sys, time, torch, ttnn
sys.path.insert(0, "/w/model-bsfp4")
import ink_w as W
from ink_bsfp4 import ExpertMM4, load
torch.manual_seed(0)
dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=64 * 1024 * 1024)
def timed(fn, n=25):
    fn(); ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(4): fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t = time.perf_counter()
    for _ in range(n): ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    dt = (time.perf_counter() - t) / (4 * n); ttnn.release_trace(dev, tid); return dt
mc = ttnn.DRAM_MEMORY_CONFIG if os.environ.get("AMEM") == "DRAM" else ttnn.L1_MEMORY_CONFIG
up = lambda x, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT, m=mc: ttnn.from_torch(x, dtype=dt, layout=lay, device=dev, memory_config=m)
l = 0
gu4, dn4 = load(dev, l, "gu"), load(dev, l, "dn")
ids = torch.randperm(W.E)[:W.K]
idt = up(ids.to(torch.int32).reshape(1, 1, 1, W.K), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
x = torch.randn(1, 1, 1, W.H).bfloat16(); a = (torch.randn(1, W.K, 1, W.I) * 0.5).bfloat16()
xt, at = up(x), up(a)
gr, dr = W.experts(l, ids.tolist())
yr = torch.einsum("h,knh->kn", x.float().flatten(), gr); orf = torch.einsum("ki,khi->kh", a.float().reshape(W.K, W.I), dr)
cfgs = [c.split(":") for c in os.environ.get("CFGS", "default:").split(";")]
for name, env in cfgs:
    for kv in filter(None, env.split(",")):
        k, v = kv.split("="); os.environ[k] = v
    e = ExpertMM4(dev)
    y = ttnn.to_torch(e(xt, gu4, idt, W.K, True)).float().reshape(W.K, -1)
    o = ttnn.to_torch(e(at, dn4, idt, W.K, False)).float().reshape(W.K, -1)
    ey = ((y - yr).norm() / yr.norm()).item(); eo = ((o - orf).norm() / orf.norm()).item()
    tg = timed(lambda: e(xt, gu4, idt, W.K, True)); td = timed(lambda: e(at, dn4, idt, W.K, False))
    print(f"B4 {name:14s} gate_up {tg*1e6:6.1f} us err {ey:.2e} | down {td*1e6:6.1f} us err {eo:.2e} | sum {(tg+td)*1e6:6.1f}", flush=True)
    for kv in filter(None, env.split(",")):
        os.environ.pop(kv.split("=")[0], None)
ttnn.close_device(dev); print("B4_DONE")
