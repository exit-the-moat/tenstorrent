# flash1: BlockMoE on ONE real layer (layer L, C rows), synchronised before and after; the summed card partials vs
# the CPU expert lane (bfp.experts on the same BF4 bytes) for 32 rows. Then the timing of 3 repeats.
import os, sys, time, json
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_tp as ft
from flash_tp_moe2 import TPPrefillB
import bfp
from flash_card import H, I, K

C = int(os.environ.get("C", "8192")); L = int(os.environ.get("L", "0"))
counts = np.load("/out/ref_c1/counts.npy")
mc = ft.MeshCtx(trace_mb=256)
rep = dict(C=C, L=L)
try:
    m = ft.TPModel(mc, sessions=1, max_ctx=max(16384, 2 * C), kv_fmt="fp8", chunk=C, counts=counts)
    pf = TPPrefillB(m)
    torch.manual_seed(0)
    x = (torch.randn(C, H) * 0.6).to(torch.bfloat16)
    xm = mc.rep(x.view(1, 1, C, H))
    pf.ring.write(L)
    ttnn.synchronize_device(mc.mesh)
    print("[bm] ring written", flush=True)
    ts = []
    for it in range(3):
        if it:
            pf.ring.write(L)
        ttnn.synchronize_device(mc.mesh)
        t0 = time.time()
        out = pf.dm(L, xm, C, C)
        ttnn.synchronize_device(mc.mesh)
        ts.append(time.time() - t0)
        print(f"[bm] iter {it}: {ts[-1]:.3f}s tm={ {k: round(v, 3) for k, v in pf.dm.tm.items()} } stats={pf.dm.stats}", flush=True)
    got = sum(ttnn.to_torch(d).float().reshape(C, H) for d in ttnn.get_device_tensors(out))
    rows = list(range(0, C, C // 32))
    xf = x.float().numpy()
    lg = torch.from_numpy(m.experts.router[L] @ xf[rows].T).T                        # host fp32 router on bf16 x
    errs = []
    gu, dn = m.experts.maps[L]
    for i, t in enumerate(rows):
        idx, w = m.experts.route_logits(lg[i].numpy())
        y = bfp.experts([gu[e] for e in idx], 4, [dn[e] for e in idx], 4, w, H, I, np.ascontiguousarray(xf[t]))
        y = torch.from_numpy(np.asarray(y)).float()
        errs.append(float((got[t] - y).norm() / y.norm()))
    rep.update(times_s=[round(v, 3) for v in ts], rel_l2_mean=float(np.mean(errs)), rel_l2_max=float(np.max(errs)), tm=pf.dm.tm,
               stats=pf.dm.stats, slots=m.slots, ring_R=pf.ring.R)
    print("[bm] rel L2 vs CPU lane: mean %.4f max %.4f" % (rep["rel_l2_mean"], rep["rel_l2_max"]), flush=True)
    json.dump(rep, open(f"/out/blockmoe_L{L}_C{C}.json", "w"), indent=1, default=str)
finally:
    mc.close()
print("BM_DONE", flush=True)
