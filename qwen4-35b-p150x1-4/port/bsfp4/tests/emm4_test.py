"""bsfp4 ExpertMM4 unit test on real Inkling-2-Mini layers: PCC / rel. error per routed slot vs the exact fp32 dequant
(ink_w.experts) and vs today's BF8 ExpertMM, then traced timing of both (gate_up and down)."""
import os, sys, time
import numpy as np, torch, ttnn

sys.path.insert(0, "/w/model-bsfp4")
import ink_w as W
from ink_moe import ExpertMM
from ink_bsfp4 import ExpertMM4, load

torch.manual_seed(0)
dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=64 * 1024 * 1024)
G = dev.compute_with_storage_grid_size()
CACHE8 = "/out/cache"


def bf8_cached(name):
    fn = f"{CACHE8}/{name}.bf8"
    if not os.path.exists(f"{fn}_dtype_BFLOAT8_B_layout_TILE.tensorbin"):
        return None
    return ttnn.as_tensor(torch.zeros(1), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                          cache_file_name=fn)


def pcc(a, b):
    a = a.flatten().double(); b = b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def timed(fn, n=20):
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
    dt = (time.perf_counter() - t) / (4 * n)
    ttnn.release_trace(dev, tid)
    return dt


emm4 = ExpertMM4(dev)
emm8 = ExpertMM(dev)
emm8r = ExpertMM(dev)  # same kernel, cores as one 8x8 rectangle (launch fix)
emm8r.cores = [ttnn.CoreCoord(i % 8, i // 8) for i in range(64)]
emm8r.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
up = lambda x, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT, mc=(ttnn.L1_MEMORY_CONFIG if os.environ.get("AMEM") == "L1" else ttnn.DRAM_MEMORY_CONFIG): ttnn.from_torch(x, dtype=dt, layout=lay, device=dev, memory_config=mc)  # noqa: E731
layers = [int(v) for v in os.environ.get("LAYERS", "0,7").split(",")]
for l in layers:
    t0 = time.time()
    gu4, dn4 = load(dev, l, "gu"), load(dev, l, "dn")
    print(f"L{l} bsfp4 load {time.time()-t0:.1f}s", flush=True)
    gu8, dn8 = bf8_cached(f"l{l}.gu_all"), bf8_cached(f"l{l}.dn_all")
    for trial in range(2):
        ids = torch.randperm(W.E)[:W.K]
        idt = up(ids.to(torch.int32).reshape(1, 1, 1, W.K), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
        x = torch.randn(1, 1, 1, W.H).bfloat16()
        a = (torch.randn(1, W.K, 1, W.I) * 0.5).bfloat16()
        xt, at = up(x), up(a)
        gu_ref, dn_ref = W.experts(l, ids.tolist())                    # fp32 [k, 2I, H], [k, H, I]
        y_ref = torch.einsum("h,knh->kn", x.float().flatten(), gu_ref)
        o_ref = torch.einsum("ki,khi->kh", a.float().reshape(W.K, W.I), dn_ref)
        y4 = ttnn.to_torch(emm4(xt, gu4, idt, W.K, True)).float().reshape(W.K, -1)
        o4 = ttnn.to_torch(emm4(at, dn4, idt, W.K, False)).float().reshape(W.K, -1)
        rows = [("bsfp4", y4, o4)]
        if gu8 is not None:
            y8 = ttnn.to_torch(emm8(xt, gu8, idt, W.K, True)).float().reshape(W.K, -1)
            o8 = ttnn.to_torch(emm8(at, dn8, idt, W.K, False)).float().reshape(W.K, -1)
            rows.append(("bf8", y8, o8))
        for name, y, o in rows:
            ey = [(y[j] - y_ref[j]).norm().item() / y_ref[j].norm().item() for j in range(W.K)]
            eo = [(o[j] - o_ref[j]).norm().item() / o_ref[j].norm().item() for j in range(W.K)]
            py = min(pcc(y[j], y_ref[j]) for j in range(W.K)); po = min(pcc(o[j], o_ref[j]) for j in range(W.K))
            print(f"L{l} t{trial} {name:5s} gate_up rel err mean {np.mean(ey):.2e} max {np.max(ey):.2e} min PCC {py:.6f} | "
                  f"down rel err mean {np.mean(eo):.2e} max {np.max(eo):.2e} min PCC {po:.6f}", flush=True)
        if len(rows) > 1:
            print(f"L{l} t{trial} bsfp4 vs bf8: gate_up PCC {pcc(y4, y8):.6f} down PCC {pcc(o4, o8):.6f}", flush=True)
    if os.environ.get("TIME", "1") == "1":
        res = {}
        res["bsfp4 gate_up"] = timed(lambda: emm4(xt, gu4, idt, W.K, True))
        res["bsfp4 down"] = timed(lambda: emm4(at, dn4, idt, W.K, False))
        if gu8 is not None:
            res["bf8 gate_up (64 cells)"] = timed(lambda: emm8(xt, gu8, idt, W.K, True))
            res["bf8 down (64 cells)"] = timed(lambda: emm8(at, dn8, idt, W.K, False))
            res["bf8 gate_up (8x8 rect)"] = timed(lambda: emm8r(xt, gu8, idt, W.K, True))
            res["bf8 down (8x8 rect)"] = timed(lambda: emm8r(at, dn8, idt, W.K, False))
        for k, v in res.items():
            print(f"L{l} TIME {k:24s} {v*1e6:7.1f} us", flush=True)
    del gu4, dn4, gu8, dn8
ttnn.close_device(dev)
print("EMM4_TEST_DONE")
