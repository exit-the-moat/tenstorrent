# mk5 probe 2 (card 3): traced cost of the on-card argmax (mask mode vs first-index tie-break), ties, and token check.
import time, statistics, sys, torch, ttnn
sys.path.insert(0, "/w/mk5")
dev = ttnn.open_device(device_id=0)
V = 248320; REAL = 248077; Wv = 249920          # head padded like the model (zero rows above V)
BIG = 262144.0
def T(t, dt=ttnn.float32):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
mask_t = torch.zeros(1, 1, 1, Wv); mask_t[..., REAL:] = -1e9
iota_t = (torch.arange(Wv, dtype=torch.float32) + 1).reshape(1, Wv // 32, 1, 32)
first_t = (BIG - torch.arange(Wv, dtype=torch.float32)).reshape(1, Wv // 32, 1, 32)
mask = T(mask_t); iota = T(iota_t); first = T(first_t)
def seq_mask(lg):
    X = ttnn.reshape(ttnn.add(lg, mask), (1, Wv // 32, 1, 32))
    M = ttnn.max(ttnn.max(X, dim=1, keepdim=True), dim=-1, keepdim=True)
    hit = ttnn.typecast(ttnn.eq(X, M), ttnn.float32)
    return ttnn.to_layout(ttnn.max(ttnn.multiply(hit, iota), dim=1, keepdim=True), ttnn.ROW_MAJOR_LAYOUT)
def seq_first(lg):
    X = ttnn.reshape(ttnn.add(lg, mask), (1, Wv // 32, 1, 32))
    M = ttnn.max(ttnn.max(X, dim=1, keepdim=True), dim=-1, keepdim=True)
    hit = ttnn.typecast(ttnn.eq(X, M), ttnn.float32)
    return ttnn.to_layout(ttnn.max(ttnn.multiply(hit, first), dim=1, keepdim=True), ttnn.ROW_MAJOR_LAYOUT)
def read_tok(sc, kind):
    v = ttnn.to_torch(sc).float().reshape(-1).max().item()
    return int(v) - 1 if kind == "mask" else int(round(BIG - v))
def mk(x_t):
    return T(x_t)
# correctness: random logits, plus a tie (1000 and 5000 equal max); torch.argmax = first index
ok = {"mask": 0, "first": 0}; n = 0
for trial in range(20):
    torch.manual_seed(trial)
    x = torch.randn(1, 1, 1, Wv) * 3
    x[..., REAL:] = 0.0
    if trial % 2 == 1:
        x[..., 5000] = 40.0; x[..., 1000] = 40.0      # exact tie at the top
    else:
        x[..., 200000] = 40.0
    ref = int(torch.argmax(x[..., :V].reshape(-1)))
    lg = mk(x)
    a = read_tok(seq_mask(lg), "mask"); b = read_tok(seq_first(lg), "first")
    ok["mask"] += (a == ref); ok["first"] += (b == ref); n += 1
    if trial < 4: print(f"trial {trial} ref {ref} mask {a} first {b}", flush=True)
print(f"MATCH mask {ok['mask']}/{n}  first {ok['first']}/{n}", flush=True)
# trace timing of the two sequences (persistent input)
lg = mk(torch.randn(1, 1, 1, Wv))
def tr(f, name, n_=50):
    f(lg); ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0); out = f(lg); ttnn.end_trace_capture(dev, tid, cq_id=0)
    ts = []
    for _ in range(3):
        t0 = time.time()
        for _ in range(n_):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev); ts.append((time.time() - t0) / n_ * 1e6)
    print(f"TRACE {name} {statistics.median(ts):.1f} us  {[round(t) for t in ts]}", flush=True)
    t1 = time.time(); ttnn.to_torch(out); print(f"READ {name} {(time.time()-t1)*1e6:.1f} us (to_torch of out)", flush=True)
    ttnn.release_trace(dev, tid)
tr(seq_mask, "argmax_mask_mode")
tr(seq_first, "argmax_first_index")
print("PROBE2_DONE", flush=True)
ttnn.close_device(dev)
