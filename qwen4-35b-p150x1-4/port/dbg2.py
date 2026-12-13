import os, sys, numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_stage as fs
from flash_long import LongRunner
NP, C = 16, 128
g = torch.load("/out/ref_c1/golden.pt")[0]; ids = g["ids"].tolist()
counts = np.load("/out/ref_c1/counts.npy")
order = {L: [int(e) for e in np.argsort(-counts[L], kind="stable")] for L in range(48)}
dev = ttnn.open_device(device_id=0, l1_small_size=32768)
st = fs.Stage(dev, 0, 1, placement=order, qsa=dict(sessions=2, max_ctx=4096, kv_fmt="bf16", chunk=C), auto_slots=True, counts_warm=counts)
run = LongRunner(st)
run.reset(1); run.collect = []; run.collect_parts = True; run.parts = []
run.prefill(1, 0, ids[:NP] + [0] * (C - NP), NP)
run.collect = None; run.collect_parts = False
run.reset(0); run.dparts = []
for t in range(NP):
    run.decode(0, ids[t])
pc = lambda a, b: torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()
P = run.parts[0]
print("[dbg2] shapes", {k: tuple(v.shape) for k, v in P.items()}, {k: tuple(v.shape) for k, v in run.dparts[0].items()}, flush=True)
for r in [0, 1, 2, 8, 15]:
    D = run.dparts[r]
    msg = []
    for k in ("x", "o", "xm", "sh", "moe"):
        a = P[k].reshape(C, -1)[r]
        msg.append(f"{k} {pc(a, D[k].reshape(-1)[:a.numel()]):.4f}")
    hp = P["h"][0, :, r, :].reshape(-1); hd = D["h"][0, :, 0, :].reshape(-1)
    msg.append(f"h {pc(hp, hd):.4f}")
    print(f"[dbg2] row {r}: " + "  ".join(msg), flush=True)
ttnn.close_device(dev)
