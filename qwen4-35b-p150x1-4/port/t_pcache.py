# flash1: prefix cache on the TP/EP prefill. For a 32k and a 64k prefix: cold prefill of prefix + turn A, then
# prefix + turn B with the cache (TTFT warm), then prefix + turn B cold without cache (reference logits).
# Gate: KL(warm || cold) ~ 0 at the last token, same top-1. -> /out/pcache_<TAG>.json
import os, sys, time, json
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_tp as ft
from flash_tp_prefill import TPPrefill
from flash_tp_moe2 import TPPrefillB
from flash_tp_pcache import PrefixCache
from tokenizers import Tokenizer
import niah

C = int(os.environ.get("C", "8192"))
PREF = [int(x) for x in os.environ.get("PREFIXES", "32768,65536").split(",")]
TURN = int(os.environ.get("TURN", "500"))
tok = Tokenizer.from_file("/models/qwen38-flash-next/tokenizer.json")
counts = np.load("/out/ref_c1/counts.npy")
mc = ft.MeshCtx(trace_mb=256)
rep = dict(C=C, turn=TURN, runs=[])
try:
    m = ft.TPModel(mc, sessions=1, max_ctx=max(PREF) + 2 * C, kv_fmt="fp8", chunk=C, counts=counts)
    pf = TPPrefillB(m) if os.environ.get("MOE2", "1") == "1" else TPPrefill(m)
    if hasattr(pf, "ring"):
        [f.result() for f in pf.ring.prebuild(threads=1)]
    pc = PrefixCache(m, pf)
    base = niah.build(tok, max(PREF) + 64, 11)[0]
    ta = niah.build(tok, TURN + 64, 21)[0][-TURN:]
    tb = niah.build(tok, TURN + 64, 31)[0][-TURN:]
    pc.prefill(0, base[:C] + ta[:10], C)                    # warm-up (program compile), not counted
    pc.snaps.clear()
    for P in PREF:
        pre = base[:P]
        ttnn.synchronize_device(mc.mesh); t0 = time.time()
        lg_a, b_a = pc.prefill(0, pre + ta, C); ttnn.synchronize_device(mc.mesh); t_cold = time.time() - t0
        t0 = time.time()
        lg_w, b_w = pc.prefill(0, pre + tb, C); ttnn.synchronize_device(mc.mesh); t_warm = time.time() - t0
        snaps = dict(pc.snaps)
        pc.snaps.clear()
        t0 = time.time()
        lg_c, b_c = pc.prefill(0, pre + tb, C); ttnn.synchronize_device(mc.mesh); t_coldb = time.time() - t0
        pc.snaps.clear()
        kl2 = None
        if os.environ.get("COLD2", "0") == "1":     # determinism yardstick: the same cold prefill once more
            lg_c2, _ = pc.prefill(0, pre + tb, C); pc.snaps.clear()
            l1, l2 = torch.log_softmax(lg_c.float(), -1), torch.log_softmax(lg_c2.float(), -1)
            kl2 = float((l1.exp() * (l1 - l2)).sum())
        la, lb = torch.log_softmax(lg_c.float(), -1), torch.log_softmax(lg_w.float(), -1)
        r = dict(prefix=P, turn=TURN, ttft_cold_s=round(t_cold, 2), ttft_warm_s=round(t_warm, 2), ttft_cold_b_s=round(t_coldb, 2),
                 restored_at=b_w, kl_warm_vs_cold=float((la.exp() * (la - lb)).sum()), top1_same=bool(int(lg_c.argmax()) == int(lg_w.argmax())),
                 max_abs_logit_diff=float((lg_c.float() - lg_w.float()).abs().max()), kl_cold_vs_cold=kl2, stats=dict(pc.stats))
        rep["runs"].append(r)
        print("[pc]", json.dumps(r), flush=True)
    json.dump(rep, open(f"/out/pcache_{os.environ.get('TAG', 'v1')}.json", "w"), indent=1)
finally:
    mc.close()
print("PC_DONE", flush=True)
