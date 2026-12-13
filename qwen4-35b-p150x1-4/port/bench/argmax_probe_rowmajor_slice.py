# mk5 probe 5 (= probe 4 with slice to the real vocab instead of a mask add) (card 3): ttnn.argmax on the ROW-MAJOR lm_head output (tt-kernels mm3_music RECIPES sec. 4 recipe),
# padding masked with a row-major add; ties vs torch.argmax (first index); traced cost.
import time, statistics, torch, ttnn
dev = ttnn.open_device(device_id=0)
V = 248320; REAL = 248077; Wv = 249920
def T(t, dt=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
mask = torch.zeros(1, 1, 1, Wv, dtype=torch.bfloat16); mask[..., REAL:] = -1e9
maskT = T(mask)
def am(lg):
    x = ttnn.slice(lg, [0, 0, 0, 0], [1, 1, 1, REAL])
    return ttnn.argmax(x, dim=-1, keepdim=True)
def tok(o):
    return int(ttnn.to_torch(o).reshape(-1)[0].item())
ok = 0; n = 0
for trial in range(20):
    torch.manual_seed(trial)
    x = (torch.randn(1, 1, 1, Wv) * 3).to(torch.bfloat16)
    x[..., REAL:] = 0.0
    if trial % 2 == 1:
        x[..., 5000] = 40.0; x[..., 1000] = 40.0
    else:
        x[..., 200000] = 40.0
    ref = int(torch.argmax(x[..., :REAL].float().reshape(-1)))
    a = tok(am(T(x))); ok += (a == ref); n += 1
    if trial < 3: print(f"trial {trial} ref {ref} got {a}", flush=True)
print(f"MATCH {ok}/{n}", flush=True)
lg = T(torch.randn(1, 1, 1, Wv).to(torch.bfloat16))
def tr(f, name, n_=50):
    f(); ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0); out = f(); ttnn.end_trace_capture(dev, tid, cq_id=0)
    ts = []
    for _ in range(3):
        t0 = time.time()
        for _ in range(n_):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev); ts.append((time.time() - t0) / n_ * 1e6)
    print(f"TRACE {name} {statistics.median(ts):.1f} us {[round(t) for t in ts]}", flush=True)
    ttnn.release_trace(dev, tid)
tr(lambda: am(lg), "slice_argmax_rowmajor")
tr(lambda: ttnn.slice(lg, [0, 0, 0, 0], [1, 1, 1, REAL]), "slice_only")
print("PROBE5_DONE", flush=True)
ttnn.close_device(dev)
