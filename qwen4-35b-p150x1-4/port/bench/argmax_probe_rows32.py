# mk5 probe 3 (card 3): on-card argmax in a 32-row layout [1,1,32,Wv/32] (32x fewer tiles than [1,1,1,Wv]),
# first-index tie-break (score = BIG - index, max -> smallest index). Correctness on 20 random/tie cases, traced cost.
import time, statistics, torch, ttnn
dev = ttnn.open_device(device_id=0)
V = 248320; REAL = 248077; Wv = 249920; C = Wv // 32; BIG = 262144.0
def T(t, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t, dtype=dt, layout=lay, device=dev)
mask2 = torch.zeros(1, 1, 32, C).reshape(-1); mask2[REAL:] = -1e9; mask2 = mask2.reshape(1, 1, 32, C)
first = (BIG - torch.arange(Wv, dtype=torch.float32)).reshape(1, 1, 32, C)
maskT = T(mask2); firstT = T(first, ttnn.float32)
def argmax_seq(lg_rm):
    X = ttnn.to_layout(ttnn.reshape(lg_rm, (1, 1, 32, C)), ttnn.TILE_LAYOUT)
    X = ttnn.add(X, maskT)
    M = ttnn.max(ttnn.max(X, dim=3, keepdim=True), dim=2, keepdim=True)
    hit = ttnn.typecast(ttnn.eq(X, M), ttnn.float32)
    sc = ttnn.multiply(hit, firstT)
    S = ttnn.max(ttnn.max(sc, dim=3, keepdim=True), dim=2, keepdim=True)
    return ttnn.to_layout(S, ttnn.ROW_MAJOR_LAYOUT)
def tok(out):
    return int(round(BIG - ttnn.to_torch(out).float().reshape(-1)[0].item()))
ok = 0; n = 0
for trial in range(20):
    torch.manual_seed(trial)
    x = torch.randn(1, 1, 1, Wv) * 3
    x[..., REAL:] = 0.0
    if trial % 2 == 1:
        x[..., 5000] = 40.0; x[..., 1000] = 40.0
    else:
        x[..., 200000] = 40.0
    ref = int(torch.argmax(x[..., :V].reshape(-1)))
    lg = T(x, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    a = tok(argmax_seq(lg)); ok += (a == ref); n += 1
    if trial < 3: print(f"trial {trial} ref {ref} got {a}", flush=True)
print(f"MATCH {ok}/{n}", flush=True)
lg = T(torch.randn(1, 1, 1, Wv), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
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
tr(lambda: argmax_seq(lg), "argmax_rows32_first")
print("PROBE3_DONE", flush=True)
ttnn.close_device(dev)
