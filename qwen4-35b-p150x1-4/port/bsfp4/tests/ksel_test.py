"""bsfp4 TP shard check on ONE card: pack card c's shard (ink_tp layout, n cards) of layer 0, run ExpertMM4 on device 0,
compare with the exact fp32 dequant restricted to that shard (gate_up columns; down = partial sum over the shard's rows)."""
import os, sys, time, numpy as np, torch, ttnn
sys.path.insert(0, "/w/model-bsfp4")
import ink_w as W
import ink_bsfp4 as B
torch.manual_seed(0)
dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=64 * 1024 * 1024)
up = lambda x, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT, m=ttnn.L1_MEMORY_CONFIG: ttnn.from_torch(x, dtype=dt, layout=lay, device=dev, memory_config=m)  # noqa: E731
l = 0
emm = B.ExpertMM4(dev)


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
    dt = (time.perf_counter() - t) / (4 * n); ttnn.release_trace(dev, tid); return dt


ids = torch.randperm(W.E)[:W.K]
idt = up(ids.to(torch.int32).reshape(1, 1, 1, W.K), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
gr, dr = W.experts(l, ids.tolist())
x = torch.randn(1, 1, 1, W.H).bfloat16()
for KP in [int(v) for v in os.environ.get("KPS", "384").split(",")]:
    REAL = int(os.environ.get("REAL", KP)); AW = int(os.environ.get("AW", KP))
    ksel = np.concatenate([np.arange(REAL), -np.ones(KP - REAL, np.int64)])
    cs, ss = [], []
    for e0 in range(0, W.E, 16):
        cc, sc, K, N = B.pack(l, "dn", e0, e0 + 16, None, ksel)
        cs.append(cc); ss.append(sc)
    KT = K // 32
    ext, goff, spg = B.s_layout(KT)
    ct = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(np.concatenate(cs)).view(np.int32).reshape(1, 1, -1, B.BT * 128)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    st = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(np.concatenate(ss)).view(np.int32).reshape(1, 1, -1, spg // 4)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    w = B.BsW(ct, st, K, N, spg, goff)
    a = torch.zeros(1, W.K, 1, AW); a[..., :REAL] = torch.randn(1, W.K, 1, REAL) * 0.5; a = a.bfloat16()
    at = up(a)
    o = ttnn.to_torch(emm(at, w, idt, W.K, False)).float().reshape(W.K, -1)
    ref = torch.einsum("ki,khi->kh", a.float().reshape(W.K, AW)[:, :REAL], dr[:, :, :REAL])
    ej = ((o - ref).reshape(W.K, -1, 32).norm(dim=-1) / ref.reshape(W.K, -1, 32).norm(dim=-1))  # [slot, ntile]
    bad = (ej > 1e-2).nonzero().tolist()
    print("BADJOBS", len(bad), [s_ * 72 + n_ for s_, n_ in bad][:40], flush=True)
    for s_, n_ in bad[:2]:
        g_ = o[s_, 32 * n_:32 * n_ + 32]; r_ = ref[s_, 32 * n_:32 * n_ + 32]
        print("  job", s_ * 72 + n_, "fit", ((g_ * r_).sum() / (r_ * r_).sum()).item(), "resid", ((g_ - ((g_ * r_).sum() / (r_ * r_).sum()) * r_).norm() / r_.norm()).item(), "got", g_[:4].tolist(), "ref", r_[:4].tolist(), flush=True)
    print(f"KSEL K{KP} KT{KT} err {((o-ref).norm()/ref.norm()).item():.2e} ext {ext} goff {goff}", flush=True)
ttnn.close_device(dev)
print("TPSHARD_DONE")
