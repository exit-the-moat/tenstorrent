# flash1: does the chunk headroom (FLASH_RESERVE_PER_K) fit the 2 x 256k configuration? Start with that KV/state
# allocation, prefill one 8k chunk in each session, decode a few tokens (decode traces alive), then one more 8k chunk.
import os, sys, time, json
import numpy as np, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_tp as ft
from flash_tp_moe2 import TPPrefillB
from flash_tp_dec import TPDecoder
from tokenizers import Tokenizer
import niah

C = 8192
tok = Tokenizer.from_file("/models/qwen38-flash-next/tokenizer.json")
counts = np.load("/out/ref_c1/counts.npy")
mc = ft.MeshCtx(trace_mb=768)
rep = dict(reserve_per_k=os.environ.get("FLASH_RESERVE_PER_K"))
ok = False
try:
    m = ft.TPModel(mc, sessions=2, max_ctx=262144, kv_fmt="fp8", chunk=C, counts=counts)
    rep.update(slots=m.slots, dense_plus_kv_gb=m.dense_gb, total_gb=m.total_gb, reserve_gb=getattr(m, "reserve_gb", None))
    pf, dec = TPPrefillB(m), TPDecoder(m)
    toks = niah.build(tok, 2 * C + 64, 5)[0]
    for s in range(2):
        m.reset(s); t0 = time.time(); lg = pf.prefill(s, 0, toks[:C], C); ttnn.synchronize_device(mc.mesh)
        rep[f"prefill_s{s}_s"] = round(time.time() - t0, 2)
    o = [int(lg.argmax())]
    for _ in range(8):
        o.append(int(dec.step(1, o[-1]).argmax()))
    t0 = time.time(); pf.prefill(0, C, toks[C:2 * C], C); ttnn.synchronize_device(mc.mesh)
    rep["prefill_after_decode_s"] = round(time.time() - t0, 2)
    ok = True
    print("[256k]", json.dumps(rep), flush=True)
finally:
    mc.close()
print("FIT_OK" if ok else "FIT_FAIL", flush=True)
