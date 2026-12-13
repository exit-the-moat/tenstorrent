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
for n in [int(v) for v in os.environ.get("NS", "2,4").split(",")]:
    IL = W.I // n
    ILP = -(-IL // 64) * 64          # ink_tp's il
    KP = -(-IL // 128) * 128         # bsfp4 down K: multiple of 4 tiles
    for c in (0, n - 1):
        pad = lambda v, m: np.concatenate([v, -np.ones(m - len(v), np.int64)])  # noqa: E731
        res = []
        for which in os.environ.get("ORDER", "gu,dn").split(","):
            if which == "add":
                _t = up(torch.randn(1, 1, 32, 1024)); _u = ttnn.add(_t, _t); ttnn.synchronize_device(dev); res.append("add"); continue
            if which == "gu":
                nsel = np.concatenate([pad(np.arange(c * IL, (c + 1) * IL), ILP), pad(W.I + np.arange(c * IL, (c + 1) * IL), ILP)]); ksel = None
            else:
                nsel, ksel = None, pad(np.arange(c * IL, (c + 1) * IL), KP)
            cs, ss = [], []
            for e0 in range(0, W.E, 16):
                cc, sc, K, N = B.pack(l, which, e0, e0 + 16, nsel, ksel)
                cs.append(cc); ss.append(sc)
            KT, NT = K // 32, N // 32
            ext, goff, spg = B.s_layout(KT)
            ct = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(np.concatenate(cs)).view(np.int32).reshape(1, 1, -1, B.BT * 128)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            st = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(np.concatenate(ss)).view(np.int32).reshape(1, 1, -1, spg // 4)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            w = B.BsW(ct, st, K, N, spg, goff)
            if which == "gu":
                xt = up(x)
                y = ttnn.to_torch(emm(xt, w, idt, W.K, True)).float().reshape(W.K, -1)
                sel = torch.cat([torch.arange(c * IL, (c + 1) * IL), W.I + torch.arange(c * IL, (c + 1) * IL)])
                ref = torch.einsum("h,knh->kn", x.float().flatten(), gr[:, sel])
                got = torch.cat([y[:, :IL], y[:, ILP:ILP + IL]], 1)
                pz = max(y[:, IL:ILP].abs().max().item() if ILP > IL else 0, y[:, ILP + IL:].abs().max().item() if ILP > IL else 0)
                t = timed(lambda: emm(xt, w, idt, W.K, True))
            else:
                a = torch.zeros(1, W.K, 1, ILP); a[..., :IL] = torch.randn(1, W.K, 1, IL) * 0.5; a = a.bfloat16()
                at = up(a)
                if os.environ.get("SYNC"): ttnn.synchronize_device(dev)
                o = ttnn.to_torch(emm(at, w, idt, W.K, False)).float().reshape(W.K, -1)
                ref = torch.einsum("ki,khi->kh", a.float().reshape(W.K, ILP)[:, :IL], dr[:, :, c * IL:(c + 1) * IL])
                got, pz = o, 0.0
                ej = ((o - ref).reshape(W.K, -1, 32).norm(dim=-1) / ref.reshape(W.K, -1, 32).norm(dim=-1))
                bad = (ej > 1e-2).nonzero().tolist()
                print("BADJOBS", len(bad), [a_ * 72 + b_ for a_, b_ in bad][:20], flush=True)
                for a_, b_ in bad[:3]:
                    g_ = o[a_, 32 * b_:32 * b_ + 32]; r_ = ref[a_, 32 * b_:32 * b_ + 32]
                    fit = ((g_ * r_).sum() / (r_ * r_).sum()).item()
                    print("  job", a_ * 72 + b_, "fit %.4f resid %.3f" % (fit, ((g_ - fit * r_).norm() / r_.norm()).item()), "got", [round(v, 3) for v in g_[:6].tolist()], "ref", [round(v, 3) for v in r_[:6].tolist()], flush=True)
                at = up(a)
                if os.environ.get("SYNC"): ttnn.synchronize_device(dev)
                t = timed(lambda: emm(at, w, idt, W.K, False))
            err = ((got - ref).norm() / ref.norm()).item()
            res.append(f"{which} K{K} N{N} err {err:.2e} pad|max| {pz:.1e} {t*1e6:6.1f} us")
        print(f"TPSHARD n{n} card{c}: " + " | ".join(res), flush=True)
ttnn.close_device(dev)
print("TPSHARD_DONE")
