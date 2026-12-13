import os, sys, numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_stage as fs
from flash_long import LongRunner
NP, C, NL = 64, 128, int(os.environ.get("NL", "8"))
g = torch.load("/out/ref_c1/golden.pt")[0]; ids = g["ids"].tolist()
counts = np.load("/out/ref_c1/counts.npy")
order = {L: [int(e) for e in np.argsort(-counts[L], kind="stable")] for L in range(48)}
dev = ttnn.open_device(device_id=0, l1_small_size=32768)
st = fs.Stage(dev, 0, NL, placement=order if os.environ.get("POOLS", "1") == "1" else None, qsa=dict(sessions=2, max_ctx=4096, kv_fmt="bf16", chunk=C), auto_slots=True, counts_warm=counts)
run = LongRunner(st); run.reset(1); run.collect = []
run.prefill(1, 0, ids[:NP] + [0] * (C - NP), NP)
pc = lambda a, b: torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()
for L, hh in enumerate(run.collect):
    ref = g["hidden"][L, :NP].float()
    print(f"[dbg] layer {L} ({st.layers[L]['type'][:6]}) pcc all rows {pc(hh, ref):.5f}  row0 {pc(hh[0], ref[0]):.5f}  row63 {pc(hh[63], ref[63]):.5f}", flush=True)
ttnn.close_device(dev)
