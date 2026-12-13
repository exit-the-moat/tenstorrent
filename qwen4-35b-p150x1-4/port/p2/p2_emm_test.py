# P2-prep: fl_moe.ExpertMMB at Qwen4 sizes (gate/up K=2048 N=1024 shared_a; down K=512 N=2048 per-slot a), synthetic
# expert pool, vs torch. Single card. Output /out/p2/emm_<TAG>.json
import os, sys, json, time
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model"); sys.path.insert(0, "/w/p2")
from p2_mesh import MC
import fl_moe

TAG = os.environ.get("TAG", "v")
WDT = {"bfp4": ttnn.bfloat4_b, "bfp8": ttnn.bfloat8_b}[os.environ.get("DT", "bfp4")]
os.makedirs("/out/p2", exist_ok=True)
torch.manual_seed(0)
mc = MC(trace_mb=64)
m = mc.mesh
sync = lambda: ttnn.synchronize_device(m)
K_TOP, NS = 8, 16          # top-8 slots per row, a 16-slot synthetic pool
H, I = 2048, 512
out = dict(DT=os.environ.get("DT", "bfp4"), H=H, I=I, K_TOP=K_TOP, NS=NS, GU_NG=int(os.environ.get("FLASH_EMM_NG_GU", "8")),
           DN_NG=int(os.environ.get("FLASH_EMM_NG_DN", "4")))


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 6)


def ttime(fn, n=10):
    fn(); sync()
    tid = ttnn.begin_trace_capture(m, cq_id=0)
    for _ in range(n):
        fn()
    ttnn.end_trace_capture(m, tid, cq_id=0)
    ts = []
    for _ in range(9):
        t0 = time.time(); ttnn.execute_trace(m, tid, cq_id=0, blocking=False); sync(); ts.append(time.time() - t0)
    ttnn.release_trace(m, tid)
    return round(float(np.median(ts)) / n * 1e6, 1)


rep = lambda t, dt, lay: ttnn.from_torch(t, dtype=dt, layout=lay, device=m, mesh_mapper=ttnn.ReplicateTensorToMesh(m))
ids_t = torch.randperm(NS)[:K_TOP].to(torch.int32)            # distinct slots for the row
# kernel contract (EMM_SORTED, verified by p2_emm_diag): output slot u = u-th smallest unique routed id
uids_t = torch.sort(ids_t).values
ids = rep(ids_t.view(1, 1, 1, K_TOP), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
msk = rep(torch.ones(1, 32, dtype=torch.int32), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
TILE = ttnn.TILE_LAYOUT
try:
    emm_gu = fl_moe.ExpertMMB(m, int(os.environ.get("FLASH_EMM_NG_GU", "8")))
    emm_dn = fl_moe.ExpertMMB(m, int(os.environ.get("FLASH_EMM_NG_DN", "4")))
    for name, K, N, dt, shared in (("gu", H, 2 * I, WDT, True), ("dn", I, H, WDT, False)):
        emm = emm_gu if name == "gu" else emm_dn
        w_t = (torch.randn(1, NS, K, N) * (1.0 / K ** 0.5)).to(torch.bfloat16)
        w = rep(w_t, dt, TILE)
        wd = torch.stack([ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(w)][:1])[0, 0]  # [NS, K, N] quantised
        if shared:
            a_t = torch.randn(1, 1, 32, K).to(torch.bfloat16)
            a = rep(a_t, ttnn.bfloat16, TILE)
            ref = torch.stack([a_t.float()[0, 0, 0] @ wd[int(i)] for i in uids_t])            # [S, N], row 0
        else:
            a_t = torch.randn(1, K_TOP, 32, K).to(torch.bfloat16)
            a = rep(a_t, ttnn.bfloat16, TILE)
            ref = torch.stack([a_t.float()[0, s, 0] @ wd[int(i)] for s, i in enumerate(uids_t)])
        y = emm(a, w, ids, K_TOP, shared, msk, K_TOP)
        y_d = ttnn.to_torch(ttnn.get_device_tensors(y)[0]).float()[0]          # [S, 32, N]
        r = dict(pcc_row0=pcc(y_d[:, 0, :], ref), maxabs=round(float((y_d[:, 0, :] - ref).abs().max()), 4),
                 ref_absmax=round(float(ref.abs().max()), 4))
        r["us"] = ttime(lambda: emm(a, w, ids, K_TOP, shared, msk, K_TOP))
        out[name] = r
        print("[p2-emm]", name, json.dumps(r), flush=True)
finally:
    json.dump(out, open(f"/out/p2/emm_{TAG}.json", "w"), indent=1)
    mc.close()
    print("[p2-emm] DONE", flush=True)
