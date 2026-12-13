"""ink2-small: ExpertMM4.fused (gate_up + act + down in one program) vs the two separate calls (act=True, then down):
same inputs, layer L, a few random routings; bitwise / relative comparison and traced timing."""
import os, sys, time, torch, ttnn
sys.path.insert(0, "/w/model-bsfp4")
import ink_w as W
import ink_bsfp4 as B

torch.manual_seed(0)
dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=64 * 1024 * 1024)
L = int(os.environ.get("LAYER", "7"))
gu, dn = B.load(dev, L, "gu"), B.load(dev, L, "dn")
emm = B.ExpertMM4(dev)
up = lambda t, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT, m=ttnn.L1_MEMORY_CONFIG: ttnn.from_torch(t, dtype=dt, layout=lay, device=dev, memory_config=m)  # noqa: E731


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


keep = []
SAVE = []   # E4XSAVE: fused outputs per trial, compared between runs (MODE=old / new)
for trial in range(4):
    ids = torch.randperm(W.E)[:W.K]
    idt = up(ids.to(torch.int32).reshape(1, 1, 1, W.K), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
    x = up(torch.randn(1, 1, 1, W.H).bfloat16())
    keep += [idt, x]
    a = emm(x, gu, idt, W.K, True, act=True)
    ref = ttnn.to_torch(emm(a, dn, idt, W.K, False)).float().reshape(W.K, -1)
    got = ttnn.to_torch(emm.fused(x, gu, dn, idt, W.K)).float().reshape(W.K, -1)
    SAVE.append(got.clone())
    err = ((got - ref).norm() / ref.norm()).item()
    print(f"EMM4X trial {trial}: rel err vs separate {err:.3e}  bitwise {bool(torch.equal(got, ref))}  max abs {(got - ref).abs().max().item():.3e}", flush=True)
sep = timed(lambda: emm(emm(x, gu, idt, W.K, True, act=True), dn, idt, W.K, False))
fus = timed(lambda: emm.fused(x, gu, dn, idt, W.K))
_m = os.environ.get("MODE", "")
if _m:
    torch.save(SAVE, f"/out/e4x_{_m}.pt")
    if _m == "new" and os.path.exists("/out/e4x_old.pt"):
        print("EMM4X new vs old bitwise:", all(torch.equal(a, b) for a, b in zip(torch.load("/out/e4x_old.pt"), SAVE)), flush=True)
print(f"EMM4X time: separate {sep*1e6:.1f} us, fused {fus*1e6:.1f} us", flush=True)
ttnn.close_device(dev)
print("EMM4X_DONE")
