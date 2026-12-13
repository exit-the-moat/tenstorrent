"""bsfp4 S44: ExpertMMV (M-row verify experts) vs M single-token emm4x.fused calls: mid + out per slot bitwise, and
unit timing at M = 1 / 2 / 4 / 8 (device 2 = TT_VISIBLE_DEVICES)."""
import os, sys, time, torch, ttnn
sys.path.insert(0, "/w/model-bsfp4")
import ink_w as W
import ink_bsfp4 as B
from ink_emmv import ExpertMMV
torch.manual_seed(0)
dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=64 << 20)
L = int(os.environ.get("LAYER", "7"))
gu, dn = B.load(dev, L, "gu"), B.load(dev, L, "dn")
emm, emv = B.ExpertMM4(dev), ExpertMMV(dev)
up = lambda t, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT, m=ttnn.L1_MEMORY_CONFIG: ttnn.from_torch(t, dtype=dt, layout=lay, device=dev, memory_config=m)  # noqa: E731
I = gu.NT * 16
def ids_for(M, pool):
    ps = torch.randperm(W.E)[:pool]
    return torch.stack([ps[torch.randperm(pool)[:W.K]] for _ in range(M)])
def tm(f, n=50):
    f(); ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0); f(); ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t = time.perf_counter()
    for _ in range(n): ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    r = (time.perf_counter() - t) / n * 1e6
    ttnn.release_trace(dev, tid)
    return r
allok = True
CASES = [(1, 8), (2, 12), (4, 19), (8, 28), (8, 128), (4, 128)]
if os.environ.get("MMAX"): CASES = [c for c in CASES if c[0] <= int(os.environ["MMAX"])]
for M, pool in CASES:
    ids = ids_for(M, pool) if pool < 128 else torch.randperm(W.E)[:W.K * M].reshape(M, W.K) if W.K * M <= W.E else ids_for(M, W.E)
    U = len(set(ids.flatten().tolist()))
    xs = torch.randn(M, W.H).bfloat16()
    x = up(xs.reshape(1, 1, M, W.H))
    idt = up(ids.to(torch.int32).reshape(1, 1, 1, W.K * M), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
    mid, out = emv(x, gu, dn, idt, M)
    gm = ttnn.to_torch(mid).float().reshape(M * W.K, -1)
    go = ttnn.to_torch(out).float().reshape(M * W.K, -1)
    xt, it, mt = [], [], []
    for t in range(M):
        xt.append(up(xs[t].reshape(1, 1, 1, W.H)))
        it.append(up(ids[t].to(torch.int32).reshape(1, 1, 1, W.K), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG))
        mt.append(ttnn.allocate_tensor_on_device(ttnn.Shape([1, W.K, 1, I]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG))
    rm, ro = [], []
    for t in range(M):
        o = emm.fused(xt[t], gu, dn, it[t], W.K, mid=mt[t])
        rm.append(ttnn.to_torch(mt[t]).float().reshape(W.K, -1)); ro.append(ttnn.to_torch(o).float().reshape(W.K, -1))
    rm, ro = torch.cat(rm), torch.cat(ro)
    em, eo = torch.equal(gm, rm), torch.equal(go, ro)
    allok &= em and eo
    rows = [int(torch.equal(go[s], ro[s])) for s in range(M * W.K)]
    tv = tm(lambda: emv(x, gu, dn, idt, M))
    ts = tm(lambda: [emm.fused(xt[t], gu, dn, it[t], W.K, mid=mt[t]) for t in range(M)])
    print(f"EMMV M={M} U={U}: mid equal {em} out equal {eo} (rows ok {sum(rows)}/{len(rows)}, max abs mid {(gm - rm).abs().max().item():.3e} "
          f"out {(go - ro).abs().max().item():.3e}) | traced: emmv {tv:.1f} us vs {M} x emm4x {ts:.1f} us", flush=True)
# S48 EP slot shares: kr splits into shared mid / out == the full call (1 card emulation of 2 / 4 cards)
for M, pool in [(4, 19), (8, 28)]:
    ids = ids_for(M, pool)
    x = up(torch.randn(1, 1, M, W.H).bfloat16())
    idt = up(ids.to(torch.int32).reshape(1, 1, 1, W.K * M), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
    rm_, ro_ = [ttnn.to_torch(t_).float() for t_ in emv(x, gu, dn, idt, M)]
    for nc_ in (2, 4):
        mid = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 8 * M, 1, I]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 8 * M, 1, W.H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        for c in range(nc_):
            emv(x, gu, dn, idt, M, mid=mid, out=out, kr=(c * 8 // nc_, (c + 1) * 8 // nc_))
        ok = torch.equal(ttnn.to_torch(mid).float(), rm_) and torch.equal(ttnn.to_torch(out).float(), ro_)
        allok &= ok
        print(f"EMMV_EP M={M} cards {nc_}: k shares == full {ok}", flush=True)
        mid = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 8 * M, 1, I]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 8 * M, 1, W.H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        tc = []
        for c in range(nc_):
            emv(x, gu, dn, idt, M, mid=mid, out=out, em=(nc_, c))
            tc.append(tm(lambda: emv(x, gu, dn, idt, M, mid=mid, out=out, em=(nc_, c))))
        ok = torch.equal(ttnn.to_torch(mid).float(), rm_) and torch.equal(ttnn.to_torch(out).float(), ro_)
        allok &= ok
        print(f"EMMV_EP M={M} cards {nc_}: expert shares == full {ok}; per-card traced us {[round(v, 1) for v in tc]}", flush=True)
        mid = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 8 * M, 1, I]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 8 * M, 1, W.H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        tc = []
        for c in range(nc_):
            emv(x, gu, dn, idt, M, mid=mid, out=out, em=(nc_, c, 1))
            tc.append(tm(lambda: emv(x, gu, dn, idt, M, mid=mid, out=out, em=(nc_, c, 1))))
        ok = torch.equal(ttnn.to_torch(mid).float(), rm_) and torch.equal(ttnn.to_torch(out).float(), ro_)
        allok &= ok
        print(f"EMMV_EP M={M} cards {nc_}: balanced owners == full {ok}; per-card traced us {[round(v, 1) for v in tc]}", flush=True)
ttnn.close_device(dev); print("EMMV_DONE", "ALL_OK" if allok else "MISMATCH")
