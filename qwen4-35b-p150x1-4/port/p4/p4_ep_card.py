# P4 synthetic EP, one card: ExpertMMB gate/up and down for this card's unique-slot job range [JLO, JHI).
# Same weights and activations on every card (fixed seeds). Writes partial outputs for the host combine (p4_combine.py).
import os, sys, json, time
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model"); sys.path.insert(0, "/w/p2")
from p2_mesh import MC
import fl_moe
JLO, JHI = int(os.environ["JLO"]), int(os.environ["JHI"])
TAG, CARD, ROUTE = os.environ["TAG"], os.environ["CARD"], os.environ.get("ROUTE", "distinct")
K, NS, H, I = 8, 16, 2048, 512
torch.manual_seed(0)
if ROUTE == "distinct":
    ids_t = torch.randperm(NS)[:K].to(torch.int32)
else:
    ids_t = torch.full((K,), 3, dtype=torch.int32)        # all 8 routed slots on one expert: U = 1
uids = torch.unique(ids_t)                                # slot u = u-th smallest unique id (EMM_SORTED)
U = len(uids)
mc = MC(trace_mb=64)
m = mc.mesh
sync = lambda: ttnn.synchronize_device(m)
rep = lambda t, dt, lay: ttnn.from_torch(t, dtype=dt, layout=lay, device=m, mesh_mapper=ttnn.ReplicateTensorToMesh(m))
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
ids = rep(ids_t.view(1, 1, 1, K), ttnn.uint16, RM)
msk = rep(torch.ones(1, 32, dtype=torch.int32), ttnn.uint16, RM)
import time as _t
def ttime(fn, n=50):
    fn(); sync()
    tid = ttnn.begin_trace_capture(m, cq_id=0)
    for _ in range(n):
        fn()
    ttnn.end_trace_capture(m, tid, cq_id=0)
    ts = []
    for _ in range(9):
        t0 = _t.time(); ttnn.execute_trace(m, tid, cq_id=0, blocking=False); sync(); ts.append(_t.time() - t0)
    ttnn.release_trace(m, tid)
    return round(float(np.median(ts)) / n * 1e6, 1)
def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 6)
res = dict(TAG=TAG, CARD=CARD, ROUTE=ROUTE, U=U, JLO=JLO, JHI=JHI, uids=uids.tolist())
out = {"ids": ids_t}
try:
    emm_gu = fl_moe.ExpertMMB(m, 8)
    emm_dn = fl_moe.ExpertMMB(m, 4)
    for name, KK, N, shared in (("gu", H, 2 * I, True), ("dn", I, H, False)):
        torch.manual_seed(1 if name == "gu" else 2)
        w_t = (torch.randn(1, NS, KK, N) * (1.0 / KK ** 0.5)).to(torch.bfloat16)
        w = rep(w_t, ttnn.bfloat4_b, TILE)
        wd = ttnn.to_torch(ttnn.get_device_tensors(w)[0]).float()[0]          # dequantised experts [NS, KK, N]
        if shared:
            a_t = torch.randn(1, 1, 32, KK).to(torch.bfloat16)
            ref = torch.stack([a_t.float()[0, 0, 0] @ wd[int(i)] for i in uids])
        else:
            a_t = torch.randn(1, K, 32, KK).to(torch.bfloat16)
            ref = torch.stack([a_t.float()[0, s, 0] @ wd[int(i)] for s, i in enumerate(uids)])
        a = rep(a_t, ttnn.bfloat16, TILE)
        emm = emm_gu if name == "gu" else emm_dn
        call = lambda: emm(a, w, ids, K, shared, msk, K, JLO, JHI)
        y = call()
        y_d = ttnn.to_torch(ttnn.get_device_tensors(y)[0]).float()[0]         # [S, 32, N]
        rows = [u for u in range(U) if JLO <= u < JHI]
        if rows:
            r = dict(pcc=pcc(torch.stack([y_d[u, 0] for u in rows]), ref[rows]), rows=rows)
        else:
            r = dict(pcc=None, rows=[])
        r["us"] = ttime(call)
        res[name] = r
        out[name] = {"rows": rows, "y": {u: y_d[u, 0].clone() for u in rows}, "ref": ref}
        print("[p4-ep]", name, json.dumps({k: v for k, v in r.items() if k != "uids"}), flush=True)
        del w, wd, w_t, a
    res["expert_us"] = round(res["gu"]["us"] + res["dn"]["us"], 1)
finally:
    os.makedirs("/out/p4", exist_ok=True)
    torch.save(out, f"/out/p4/part_{TAG}_c{CARD}.pt")
    json.dump(res, open(f"/out/p4/res_{TAG}_c{CARD}.json", "w"), indent=1)
    mc.close()
    print("[p4-ep] DONE", json.dumps(res), flush=True)
