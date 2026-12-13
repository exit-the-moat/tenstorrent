# P2-prep diag: ExpertMMB output vs torch, all (row, expert) pairs, to find the real slot / row / expert mapping.
import os, sys, json
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model"); sys.path.insert(0, "/w/p2")
from p2_mesh import MC
import fl_moe

MODE = os.environ.get("MODE", "gu")          # gu: shared A [32,H] -> [32,2I]; dn: per-slot A [32,I] -> [32,H]
K_TOP = int(os.environ.get("KTOP", "8"))
NS, H, I = 16, 2048, 512
torch.manual_seed(int(os.environ.get("SEED", "0")))
mc = MC(trace_mb=8)
m = mc.mesh
sync = lambda: ttnn.synchronize_device(m)
rep = lambda t, dt, lay: ttnn.from_torch(t, dtype=dt, layout=lay, device=m, mesh_mapper=ttnn.ReplicateTensorToMesh(m))
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
out = dict(mode=MODE, K_TOP=K_TOP)


def corr_matrix(Y, R):  # Y [A, n], R [B, n] -> [A, B] pearson
    Y = Y - Y.mean(1, keepdim=True); R = R - R.mean(1, keepdim=True)
    Y = Y / Y.norm(dim=1, keepdim=True); R = R / R.norm(dim=1, keepdim=True)
    return Y @ R.T


try:
    ng = int(os.environ.get("NG", "8" if MODE == "gu" else "4"))
    emm = fl_moe.ExpertMMB(m, ng)
    K, N = (H, 2 * I) if MODE == "gu" else (I, H)
    w_t = (torch.randn(1, NS, K, N) * (1.0 / K ** 0.5)).to(torch.bfloat16)
    w = rep(w_t, ttnn.bfloat8_b, TILE)
    wd = torch.stack([ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(w)][:1])[0, 0]  # [NS, K, N]
    ids_t = torch.randperm(NS)[:K_TOP].to(torch.int32)
    ids = rep(ids_t.view(1, 1, 1, K_TOP), ttnn.uint16, RM)
    msk = rep(torch.ones(1, 32, dtype=torch.int32), ttnn.uint16, RM)
    if MODE == "gu":
        a_t = torch.randn(1, 1, 32, K).to(torch.bfloat16)
        a = rep(a_t, ttnn.bfloat16, TILE)
        y = emm(a, w, ids, K_TOP, True, msk, K_TOP)
    else:
        a_t = torch.randn(1, K_TOP, 32, K).to(torch.bfloat16)
        a = rep(a_t, ttnn.bfloat16, TILE)
        y = emm(a, w, ids, K_TOP, False, msk, K_TOP)
    sync()
    y_d = ttnn.to_torch(ttnn.get_device_tensors(y)[0]).float()[0]  # [S, 32, N]
    # reference per (slot-source, expert): gu: A row r @ W[e] for all rows; dn: slot s's A rows @ W[e]
    if MODE == "gu":
        R = torch.stack([a_t.float()[0, 0] @ wd[e] for e in range(NS)])        # [NS, 32, N]
    else:
        R = torch.stack([torch.stack([a_t.float()[0, s] @ wd[e] for e in range(NS)]) for s in range(K_TOP)])  # [S, NS, 32, N]
    res = []
    for u in range(K_TOP):
        Y = y_d[u]                                                          # [32, N]
        if MODE == "gu":
            C = corr_matrix(Y, R.reshape(NS * 32, N)).reshape(32, NS, 32)  # Y row r vs (e, r2)
            pos = np.unravel_index(int(C.abs().argmax()), C.shape)
            r_best, e_best, r2 = pos[0], pos[1], pos[2]
            exp = float(C[0, int(ids_t[u]), 0]) if True else 0
            res.append(dict(u=u, id=int(ids_t[u]), best_e=int(e_best), best_row=int(r_best), best_ref_row=int(r2),
                            best_pcc=round(float(C[r_best, e_best, r2]), 4), pcc_row0_expected=round(exp, 4)))
        else:
            Cm = corr_matrix(Y.reshape(-1, N)[:32 * 1], R[u].reshape(NS * 32, N)).reshape(32, NS, 32)
            r_best, e_best, r2 = np.unravel_index(int(Cm.abs().argmax()), Cm.shape)
            exp = float(corr_matrix(Y[0:1], R[u, int(ids_t[u])][0:1])[0, 0])
            res.append(dict(u=u, id=int(ids_t[u]), best_e=int(e_best), best_row=int(r_best), best_ref_row=int(r2),
                            best_pcc=round(float(Cm[r_best, e_best, r2]), 4), pcc_row0_expected=round(exp, 4)))
    out["res"] = res
    out["y_absmax"] = round(float(y_d.abs().max()), 4)
    out["ref_absmax"] = round(float(R.abs().max()), 4)
    out["pool_ids_order"] = ids_t.tolist()
    print("[diag]", json.dumps(out), flush=True)
finally:
    mc.close()
    print("[diag] DONE", flush=True)
