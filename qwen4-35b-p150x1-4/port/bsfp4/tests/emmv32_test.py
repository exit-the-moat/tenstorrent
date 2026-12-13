"""bsfp4 S90 check (24 Nov 2026): ExpertMMV for M <= 32 rows over the union.

1. Bitwise per slot: mid (gate_up + act), out (down) and the combined y of one M = 16 / 32 call equal the same tokens run as
   8-row calls (chunks of 8 tokens). Cases: round-robin pools (U = 48 / 70) and a hot expert routed by every token (one
   expert with M slots -> several runs).
2. Traced us per call at M = 32, U = 30 / 50 / 70 / 90 (+ M = 8 / 16 references): full card and the EP=2 / EP=4 card-0
   shares (balanced owners), real layer-LAYER weights. Harness as ink2's mk_emmv_bench.py.
"""
import os
import sys
import time

import torch
import ttnn

sys.path.insert(0, "/w/mk-bsfp4")
import ink_w as W  # noqa: E402
import ink_bsfp4 as B  # noqa: E402
from ink_emmv import ExpertMMV  # noqa: E402

torch.manual_seed(0)
dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=96 * 1024 * 1024)
L = int(os.environ.get("LAYER", "7"))
gu, dn = B.load(dev, L, "gu"), B.load(dev, L, "dn")
ev = ExpertMMV(dev)
print(f"U2 RMAX {ev.RMAX} PK {ev.PK} RB {ev.RB} FUSED<= {ev.FUSED}", flush=True)
up = lambda t, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT, m=ttnn.L1_MEMORY_CONFIG: ttnn.from_torch(t, dtype=dt, layout=lay, device=dev, memory_config=m)  # noqa: E731
host = lambda t: ttnn.to_torch(t).float()  # noqa: E731


def tm(f, n=30):
    f(); ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0); f(); ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    ts = []
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(n):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        ts.append((time.perf_counter() - t) / n * 1e6)
    ttnn.release_trace(dev, tid)
    return sorted(ts)[1]


def ids_for(M, U, hot=None):
    pool = torch.randperm(W.E)[:U]
    rows, k = [], 0
    for t in range(M):
        r = [pool[(k + i) % U].item() for i in range(W.K)]
        k = (k + W.K) % U
        if hot is not None and hot not in r:
            r[t % W.K] = hot
        rows.append(r)
    return torch.tensor(rows)


def run(ids, xh, wh):
    M = ids.shape[0]
    x = up(xh.reshape(1, 1, M, W.H))
    idt = up(ids.to(torch.int32).reshape(1, 1, 1, W.K * M), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
    wt = up(wh.reshape(1, 1, 8 * M, 1), ttnn.float32, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
    mid, out, y = ev(x, gu, dn, idt, M, w=wt)
    return host(mid).reshape(8 * M, -1), host(out).reshape(8 * M, -1), host(y).reshape(-1, W.H)[:M]


ok = True
for name, M, U, hot in (("rr48", 16, 48, None), ("rr70", 32, 70, None), ("hot", 32, 70, 7), ("hot16", 16, 24, 3)):
    ids = ids_for(M, U, hot)
    xh = torch.randn(M, W.H).bfloat16()
    wh = torch.rand(M, W.K) / W.K
    m32, o32, y32 = run(ids, xh, wh)
    eqm = eqo = eqy = True
    for c in range(0, M, 8):
        m8, o8, y8 = run(ids[c:c + 8], xh[c:c + 8], wh[c:c + 8])
        eqm &= torch.equal(m32[8 * c:8 * c + 64], m8)
        eqo &= torch.equal(o32[8 * c:8 * c + 64], o8)
        eqy &= torch.equal(y32[c:c + 8], y8)
    runs = max(int((ids == e).sum()) for e in ids.unique())
    print(f"U2 bitwise {name} M={M} U={len(ids.unique())} max slots per expert {runs}: mid {eqm} out {eqo} y {eqy}", flush=True)
    ok &= eqm and eqo and eqy
print(f"U2 BITWISE {'OK' if ok else 'FAIL'}", flush=True)

for M, U in ((8, 30), (16, 50), (32, 30), (32, 50), (32, 70), (32, 90)):
    ids = ids_for(M, U)
    x = up(torch.randn(1, 1, M, W.H).bfloat16())
    idt = up(ids.to(torch.int32).reshape(1, 1, 1, W.K * M), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
    wt = up(torch.rand(1, 1, 8 * M, 1), ttnn.float32, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
    r = {"full": tm(lambda: ev(x, gu, dn, idt, M, w=wt))}
    for N in (2, 4):
        r[f"ep{N}"] = tm(lambda: ev(x, gu, dn, idt, M, em=(N, 0, 1), w=wt))
    mx = max(int((ids == e).sum()) for e in ids.unique())
    print(f"U2 time M={M} U={U} slots={8*M} max slots/expert {mx}: full {r['full']:.1f} us ({r['full']/U:.2f} us per unique expert), "
          f"EP=2 card-0 share {r['ep2']:.1f}, EP=4 card-0 share {r['ep4']:.1f} us", flush=True)
ttnn.close_device(dev)
print("U2_DONE", flush=True)
