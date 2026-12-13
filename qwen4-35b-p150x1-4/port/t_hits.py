# flash1: how many distinct non-resident experts a 500-token tail (and a full 8k chunk) routes to, per layer and card,
# next to the ring size that gets streamed. Host counter only (FLASH_RING_HITS=1). -> /out/ring_hits.json
import os, sys, json
import numpy as np, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
os.environ["FLASH_RING_HITS"] = "1"
import flash_tp as ft
from flash_tp_moe2 import TPPrefillB
from tokenizers import Tokenizer
import niah

C, TC = 8192, 2048
tok = Tokenizer.from_file("/models/qwen38-flash-next/tokenizer.json")
counts = np.load("/out/ref_c1/counts.npy")
mc = ft.MeshCtx(trace_mb=256)
rep = {}
try:
    m = ft.TPModel(mc, sessions=1, max_ctx=3 * C, kv_fmt="fp8", chunk=C, counts=counts)
    pf = TPPrefillB(m)
    base = niah.build(tok, C + 64, 11)[0][:C]
    tail = niah.build(tok, 564, 31)[0][-500:]
    m.reset(0)
    pf.prefill(0, 0, base, C)
    full = list(pf.dm.ring_hits); pf.dm.ring_hits.clear()
    pf.prefill(0, C, tail + [0] * (TC - len(tail)), len(tail))
    tl = list(pf.dm.ring_hits)
    def summ(rows):
        h = np.array([r["hits"] for r in rows])
        return dict(layers=len(rows), mean=round(float(h.mean()), 1), min=int(h.min()), max=int(h.max()))
    rep = dict(ring_R=pf.ring.R, streamed_per_layer_card=pf.ring.Rb, full_8k_chunk=summ(full), tail_500=summ(tl), tail_rows=tl)
    print("[hits]", json.dumps({k: v for k, v in rep.items() if k != "tail_rows"}), flush=True)
    json.dump(rep, open("/out/ring_hits.json", "w"), indent=1)
finally:
    mc.close()
print("HITS_DONE", flush=True)
