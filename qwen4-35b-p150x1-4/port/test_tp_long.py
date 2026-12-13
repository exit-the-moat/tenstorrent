# flash1: TP/EP chunked prefill + traced decode vs the CPU BF16 reference (golden seq), then optional NIAH.
import os, sys, time, json
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_tp as ft
from flash_tp_dec import TPDecoder
from flash_tp_prefill import TPPrefill

C = int(os.environ.get("C", "128")); NP = int(os.environ.get("NP", "64"))
g = torch.load("/out/ref_c1/golden.pt")[0]; ids = g["ids"].tolist()
counts = np.load("/out/ref_c1/counts.npy")
mc = ft.MeshCtx(trace_mb=int(os.environ.get("TRACE_MB", "768")))
rep = {}
try:
    m = ft.TPModel(mc, sessions=int(os.environ.get("SESS", "2")), max_ctx=int(os.environ.get("CTX", "4096")),
                   kv_fmt=os.environ.get("KVF", "bf16"), chunk=C, counts=counts,
                   slots=int(os.environ["SLOTS"]) if "SLOTS" in os.environ else None)
    rep["mem"] = dict(dense_plus_kv_gb=m.dense_gb, total_gb=m.total_gb, slots_per_card_layer=m.slots,
                      resident_pct=round(100 * ND_ * m.slots / 512, 1) if (ND_ := 2) else 0)
    print("[tpl] mem", rep["mem"], flush=True)
    pf, dec = TPPrefill(m), TPDecoder(m)
    S = min(1, m.sessions - 1)
    m.reset(S)
    t0 = time.time()
    lg = pf.prefill(S, 0, ids[:NP] + [0] * (C - NP), NP)
    res = []
    def cmp(t, lg):
        lr = torch.log_softmax(g["logits"][t].float(), -1); lq = torch.log_softmax(lg[: lr.shape[0]], -1)
        res.append(((lr.exp() * (lr - lq)).sum().item(), int(lq.argmax() == lr.argmax())))
    cmp(NP - 1, lg)
    tp = time.time() - t0
    for t in range(NP, len(ids)):
        cmp(t, dec.step(S, ids[t]))
    kl = [r[0] for r in res]
    rep["golden"] = dict(prefill_s=round(tp, 1), kl_prefill_last=kl[0], kl_decode_mean=float(np.mean(kl[1:])),
                         top1=float(np.mean([r[1] for r in res])), prefill_tm=pf.tm, swaps=pf.stats)
    print("[tpl] golden", rep["golden"], flush=True)
    if os.environ.get("NIAH", "0") == "1":
        import niah
        class P:   # adapter for niah.run
            def reset(self, s): m.reset(s)
            def prefill(self, s, toks):
                t0 = time.time(); lg = None
                pf.start_prefetch(s, toks, C)
                for st in range(0, len(toks), C):
                    ch = toks[st:st + C]
                    lg = pf.prefill(s, st, ch + [0] * (C - len(ch)), len(ch))
                    if st // C % 8 == 0:
                        print(f"[tpl] session {s} prefill {st + len(ch)}/{len(toks)} {time.time()-t0:.0f}s", flush=True)
                pf.pref = None
                return lg, time.time() - t0, []
            def decode(self, s, tok):
                return dec.step(s, tok), 0, 0
        rep["niah"] = niah.run(P(), m.sessions, m.max_ctx)
        rep["prefill_tm"] = pf.tm; rep["decode_tm"] = dec.tm; rep["swaps"] = pf.stats
        rep["hit_rate"] = float(m.hits[:, 0].sum() / max(1, m.hits.sum()))
    json.dump(rep, open(f"/out/tp_long_{os.environ.get('TAG', 'v1')}.json", "w"), indent=1, default=str)
finally:
    mc.close()
print("TPL_DONE", flush=True)
