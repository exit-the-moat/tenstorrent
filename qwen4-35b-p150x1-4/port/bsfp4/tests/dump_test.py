"""bsfp4 TP4-down first-call bug: run the down shard (K 384) after a gate_up call, dump the activation / g / scale CBs of
every core at the end of the kernel, and inspect the cores whose first job came out wrong."""
import os, sys, numpy as np, torch, ttnn
sys.path.insert(0, "/w/model-bsfp4")
import ink_w as W
import ink_bsfp4 as B
torch.manual_seed(0)
dev = ttnn.open_device(device_id=0, l1_small_size=32768)
up = lambda x, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT, m=ttnn.L1_MEMORY_CONFIG: ttnn.from_torch(x, dtype=dt, layout=lay, device=dev, memory_config=m)  # noqa: E731
l, n, c = 0, 4, 0
IL = W.I // n; ILP = -(-IL // 64) * 64; KP = -(-IL // 128) * 128
emm = B.ExpertMM4(dev)
ids = torch.randperm(W.E)[:W.K]
idt = up(ids.to(torch.int32).reshape(1, 1, 1, W.K), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
gr, dr = W.experts(l, ids.tolist())
pad = lambda v, m: np.concatenate([v, -np.ones(m - len(v), np.int64)])  # noqa: E731


def mk(which):
    if which == "gu":
        nsel = np.concatenate([pad(np.arange(c * IL, (c + 1) * IL), ILP), pad(W.I + np.arange(c * IL, (c + 1) * IL), ILP)]); ksel = None
    else:
        nsel, ksel = None, pad(np.arange(c * IL, (c + 1) * IL), KP)
    cs, ss = [], []
    for e0 in range(0, W.E, 16):
        cc, sc, K, N = B.pack(l, which, e0, e0 + 16, nsel, ksel)
        cs.append(cc); ss.append(sc)
    KT = K // 32
    ext, goff, spg = B.s_layout(KT)
    ct = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(np.concatenate(cs)).view(np.int32).reshape(1, 1, -1, B.BT * 128)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    st = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(np.concatenate(ss)).view(np.int32).reshape(1, 1, -1, spg // 4)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    return B.BsW(ct, st, K, N, spg, goff), np.concatenate(ss)


wg, _ = mk("gu")
wd, sdn = mk("dn")
x = torch.randn(1, 1, 1, W.H).bfloat16(); xt = up(x)
a = torch.zeros(1, W.K, 1, ILP); a[..., :IL] = torch.randn(1, W.K, 1, IL) * 0.5; a = a.bfloat16(); at = up(a)
KT = KP // 32; NSO = (KT + 15) // 16
DB = (2 * KT + 2) * 2048 + 3 * NSO * 1024
ncore = len(emm.cores)
dbg = ttnn.from_torch(torch.zeros(1, 1, ncore, DB // 4, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
ref = torch.einsum("ki,khi->kh", a.float().reshape(W.K, ILP)[:, :IL], dr[:, :, c * IL:(c + 1) * IL])
per, extra = divmod(W.K * 72, ncore)
starts = np.cumsum([0] + [per + (1 if i < extra else 0) for i in range(ncore)])
for rnd in range(int(os.environ.get("ROUNDS", "3"))):
    emm.dbg = None
    _ = ttnn.to_torch(emm(xt, wg, idt, W.K, True))          # a different program first
    emm.dbg = dbg
    o = ttnn.to_torch(emm(at, wd, idt, W.K, False)).float().reshape(W.K, -1)
    ej = ((o - ref).reshape(W.K, -1, 32).norm(dim=-1) / ref.reshape(W.K, -1, 32).norm(dim=-1)).flatten()
    bad = (ej > 1e-2).nonzero().flatten().tolist()
    print(f"ROUND {rnd}: bad jobs {bad}", flush=True)
    if not bad:
        continue
    R = ref.reshape(W.K, -1, 32).reshape(-1, 32); O = o.reshape(W.K, -1, 32).reshape(-1, 32)
    for job in bad[:4]:
        er = ((R - O[job]).norm(dim=1) / R.norm(dim=1))
        k = int(er.argmin())
        print(f"  job {job}: best matching ref job {k} err {er[k]:.3e}  (own err {er[job]:.3e}); ratio own {(O[job].norm()/R[job].norm()).item():.3f}", flush=True)
    D = ttnn.to_torch(dbg).numpy().view(np.uint8).reshape(ncore, DB)
    for job in bad[:3]:
        core = int(np.searchsorted(starts, job, side="right") - 1)
        slot = job // 72
        cba = torch.from_numpy(D[core, :2 * KT * 2048].copy()).view(torch.bfloat16).float().reshape(2 * KT, 4, 16, 16)
        # expected in0 tile t: face-major [face, row, col]
        exp = torch.zeros(KT, 4, 16, 16)
        av = a.float().reshape(W.K, ILP)[slot]
        for t in range(KT):
            if t * 32 >= ILP:
                continue
            u = t % 16; ra, rb = 2 * u, 2 * u + 1
            exp[t, (ra >> 4) * 2 + 0, ra & 15] = av[32 * t:32 * t + 16]
            exp[t, (rb >> 4) * 2 + 1, rb & 15] = av[32 * t + 16:32 * t + 32]
        h0 = (cba[:KT] - exp).abs().max().item(); h1 = (cba[KT:] - exp).abs().max().item()
        nonfin = (~torch.isfinite(cba)).sum().item()
        g = torch.from_numpy(D[core, 2 * KT * 2048:2 * KT * 2048 + 128].copy()).view(torch.bfloat16).float()[:4]
        sp = D[core, (2 * KT + 2) * 2048:]
        e = int(ids[slot]); nt = job % 72
        srow = sdn[e, nt][:wd.goff]
        smatch = [bool(np.array_equal(sp[k * NSO * 1024:k * NSO * 1024 + wd.goff], srow)) for k in range(3)]
        print(f"  job {job} core {core} (first job {starts[core]}) slot {slot}: in0 half0 maxdiff {h0:.3g} half1 {h1:.3g} "
              f"nonfinite {nonfin}  g {g.tolist()}  S page match per ring slot {smatch}  out {o[slot, 32 * nt:32 * nt + 3].tolist()}", flush=True)
ttnn.close_device(dev)
print("DUMP_DONE")
