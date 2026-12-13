"""bsfp4 S51: ExpertMMV combine y [1, 1, M, H] vs the decode tail's combine (ExpertMM4.fused(tail=("partial", w)), per
token): bitwise per row, rows >= M zero; EP: kr shares vs fused(slots=..., partial); traced timing with / without."""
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
for M, pool in [(1, 8), (2, 12), (4, 19), (8, 28)]:
    ps = torch.randperm(W.E)[:pool]
    ids = torch.stack([ps[torch.randperm(pool)[:W.K]] for _ in range(M)])
    wt = torch.rand(M, W.K) + 0.05
    wt = (wt / wt.sum(-1, keepdim=True) * 2.5).float()
    xs = torch.randn(M, W.H).bfloat16()
    x = up(xs.reshape(1, 1, M, W.H))
    idt = up(ids.to(torch.int32).reshape(1, 1, 1, W.K * M), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
    wd = up(wt.reshape(1, 1, W.K * M, 1), ttnn.float32)
    mid, out, y = emv(x, gu, dn, idt, M, w=wd)
    yh = ttnn.to_torch(y).float().reshape(-1, W.H)
    rows = []
    for t in range(M):
        xt = up(xs[t].reshape(1, 1, 1, W.H))
        it = up(ids[t].to(torch.int32).reshape(1, 1, 1, W.K), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
        w1 = up(wt[t].reshape(1, 1, W.K, 1), ttnn.float32)
        ref = ttnn.to_torch(emm.fused(xt, gu, dn, it, W.K, tail=("partial", w1))).float().reshape(-1, W.H)[0]
        rows.append(bool(torch.equal(yh[t], ref)))
        if t == 0:
            r0 = ref
    pad0 = bool((yh[M:] == 0).all()) if yh.shape[0] > M else True
    ok = all(rows) and pad0 and bool(torch.isfinite(yh).all())
    allok &= ok
    # EP: slot positions 0..3 only, vs fused(slots=(0, 4)) partial for token 0
    _, _, yp = emv(x, gu, dn, idt, M, w=wd, kr=(0, 4))
    xt = up(xs[0].reshape(1, 1, 1, W.H))
    it = up(ids[0].to(torch.int32).reshape(1, 1, 1, W.K), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
    w1 = up(wt[0].reshape(1, 1, W.K, 1), ttnn.float32)
    refp = ttnn.to_torch(emm.fused(xt, gu, dn, it, W.K, tail=("partial", w1), slots=(0, 4))).float().reshape(-1, W.H)[0]
    okp = bool(torch.equal(ttnn.to_torch(yp).float().reshape(-1, W.H)[0], refp))
    allok &= okp
    t0 = tm(lambda: emv(x, gu, dn, idt, M))
    t1 = tm(lambda: emv(x, gu, dn, idt, M, w=wd, y=y))
    print(f"COMB M={M}: rows bitwise {sum(rows)}/{M}, pad rows zero {pad0}, EP k<4 partial bitwise {okp} | traced "
          f"{t0:.1f} us -> {t1:.1f} us with the combine", flush=True)
ttnn.close_device(dev); print("COMB_DONE", "ALL_OK" if allok else "MISMATCH")
