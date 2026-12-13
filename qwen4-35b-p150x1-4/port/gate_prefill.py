# flash1: dev gate for prefill steps (TP/EP, 1 session): golden KL/top-1, KL of the last-token logits after an
# 8k prompt vs the chunk-1024 reference, short-context decode tok/s, 10 GSM8K (prompt via prefill), 20 needles at
# <= 32k (one prompt, one question). Env: C (chunk), PARTS (golden,kl,gsm,niah), TAG. -> /out/gate_prefill_<TAG>.json
import os, sys, time, json, re
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_tp as ft
from flash_tp_prefill import TPPrefill
from flash_tp_dec import TPDecoder
from flash_tp_moe import TPPrefillD
from flash_tp_moe2 import TPPrefillB
from flash_tp_trace import TPPrefillT
from tokenizers import Tokenizer
import niah

C = int(os.environ.get("C", "1024"))
TAG = os.environ.get("TAG", f"C{C}")
PARTS = os.environ.get("PARTS", "golden,kl,gsm,niah").split(",")
CTX = int(os.environ.get("CTX", "32768"))
STOP = (248044, 248046)
tokz = Tokenizer.from_file("/models/qwen38-flash-next/tokenizer.json")
counts = np.load("/out/ref_c1/counts.npy")
mc = ft.MeshCtx(trace_mb=int(os.environ.get("TRACE_MB", "768")))
rep = dict(C=C)


def save():
    json.dump(rep, open(f"/out/gate_prefill_{TAG}.json", "w"), indent=1, ensure_ascii=False, default=str)


try:
    m = ft.TPModel(mc, sessions=1, max_ctx=max(CTX, 2 * C), kv_fmt=os.environ.get("KVF", "fp8"), chunk=C, counts=counts)
    pf, dec = (TPPrefillT(m) if os.environ.get("TRACE", "0") == "1" else TPPrefillB(m) if os.environ.get("MOE2", "0") == "1" else TPPrefillD(m) if os.environ.get("DEVMOE", "0") == "1" else TPPrefill(m)), TPDecoder(m)
    if hasattr(pf, "ring"):
        [f.result() for f in pf.ring.prebuild(threads=1)]

    def prefill(ids, prefetch=True):
        m.reset(0); lg = None
        if prefetch:
            pf.start_prefetch(0, ids, C)
        for st in range(0, len(ids), C):
            ch = ids[st:st + C]
            lg = pf.prefill(0, st, ch + [0] * (C - len(ch)), len(ch))
        pf.pref = None
        return lg

    if "golden" in PARTS:
        g = torch.load("/out/ref_c1/golden.pt")[0]; ids = g["ids"].tolist(); NP = 64
        res = []

        def cmp(t, lg):
            lr = torch.log_softmax(g["logits"][t].float(), -1); lq = torch.log_softmax(lg[: lr.shape[0]].float(), -1)
            res.append(((lr.exp() * (lr - lq)).sum().item(), int(lq.argmax() == lr.argmax())))
        cmp(NP - 1, prefill(ids[:NP], prefetch=False))
        for t in range(NP, len(ids)):
            cmp(t, dec.step(0, ids[t]))
        rep["golden"] = dict(kl_prefill_last=res[0][0], kl_decode_mean=float(np.mean([r[0] for r in res[1:]])),
                             top1=float(np.mean([r[1] for r in res])), n=len(res))
        print("[gp] golden", rep["golden"], flush=True); save()

    if "kl" in PARTS:
        ids = niah.build(tokz, 8192 + 64, 7)[0][:8192]
        prefill(ids)                                    # warm-up: compiles this prompt's block shapes
        ttnn.synchronize_device(mc.mesh)
        t0 = time.time(); lg = prefill(ids); ttnn.synchronize_device(mc.mesh); dt = time.time() - t0
        ref_p = "/out/ref_last_8k_C1024.pt"
        if C == 1024 and not os.path.exists(ref_p):
            torch.save(lg, ref_p)
        r = dict(prefill_8k_s=round(dt, 2), prefill_8k_tok_s=round(8192 / dt, 1))
        if os.path.exists(ref_p):
            ref = torch.load(ref_p)
            la, lb = torch.log_softmax(ref.float(), -1), torch.log_softmax(lg.float(), -1)
            r.update(kl_vs_c1024=float((la.exp() * (la - lb)).sum()), top1_same=bool(int(ref.argmax()) == int(lg.argmax())))
        # short-context decode after the 8k prompt (1 session)
        o = [int(lg.argmax())]; steps = []
        for _ in range(48):
            ts = time.time(); o.append(int(dec.step(0, o[-1]).argmax())); steps.append(time.time() - ts)
        r["decode_tok_s_after_8k"] = round(1 / float(np.median(steps[4:])), 2)
        rep["kl"] = r
        print("[gp] kl", r, flush=True); save()

    if "gsm" in PARTS:
        Q = json.load(open("/w/prompts_gsm60.json"))[:10]
        runs = []
        for q in Q:
            lg = prefill(q["ids"], prefetch=False)
            out = [int(lg.argmax())]; t0 = time.time()
            while len(out) < 1024 and out[-1] not in STOP:
                out.append(int(dec.step(0, out[-1]).argmax()))
            text = tokz.decode(out, skip_special_tokens=False)
            nums = re.findall(r"-?\d[\d,]*\.?\d*", text.split("</think>")[-1].replace("$", ""))
            got = nums[-1].replace(",", "").rstrip(".") if nums else None
            ok = got is not None and abs(float(got) - float(str(q["ref"]).replace(",", ""))) < 1e-6
            runs.append(dict(idx=q["idx"], ref=q["ref"], got=got, ok=bool(ok), gen_tokens=len(out),
                             decode_tok_s=round((len(out) - 1) / (time.time() - t0), 2), text=text))
            print(f"[gp] gsm {q['idx']}: {ok} ({got} vs {q['ref']}) {runs[-1]['decode_tok_s']} tok/s", flush=True)
        rep["gsm10"] = dict(correct=sum(r["ok"] for r in runs), decode_tok_s_median=float(np.median([r["decode_tok_s"] for r in runs])),
                            runs=runs)
        print("[gp] gsm10", rep["gsm10"]["correct"], "/ 10", flush=True); save()

    if "niah" in PARTS:
        class P:
            def reset(self, s): m.reset(s)
            def prefill(self, s, toks):
                t0 = time.time(); lg = prefill(toks); return lg, time.time() - t0, []
            def decode(self, s, tok):
                return dec.step(s, tok), 0, 0
        rep["niah"] = niah.run(P(), 1, CTX)
        print("[gp] niah", rep["niah"]["sessions"][0]["found"], "/ 20", flush=True)
    rep["prefill_tm"] = pf.tm; rep["swaps"] = pf.stats
    save()
finally:
    mc.close()
print("GP_DONE", flush=True)
