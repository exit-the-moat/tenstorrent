# flash1: morning milestone gate for the final prefill configuration: full GSM8K 60 (prompt via prefill, greedy,
# max 1024 tokens; answers saved for the Haiku judge) and the 20-needle test at 32k with 2 sessions (one prompt per
# session, all 20 needles, one question). -> /out/gate_final_<TAG>.json
import os, sys, time, json, re
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_tp as ft
from flash_tp_moe2 import TPPrefillB
from flash_tp_dec import TPDecoder
from tokenizers import Tokenizer
import niah

C = int(os.environ.get("C", "8192")); TC = int(os.environ.get("TAILC", "2048"))
TAG = os.environ.get("TAG", "final")
PARTS = os.environ.get("PARTS", "gsm,niah").split(",")
STOP = (248044, 248046)
tokz = Tokenizer.from_file("/models/qwen38-flash-next/tokenizer.json")
counts = np.load("/out/ref_c1/counts.npy")
mc = ft.MeshCtx(trace_mb=768)
rep = dict(C=C, tail_chunk=TC, env={k: v for k, v in os.environ.items() if k.startswith("FLASH_")})


def save():
    json.dump(rep, open(f"/out/gate_final_{TAG}.json", "w"), indent=1, ensure_ascii=False, default=str)


try:
    m = ft.TPModel(mc, sessions=2, max_ctx=32768 + 2 * C, kv_fmt="fp8", chunk=C, counts=counts)
    pf, dec = TPPrefillB(m), TPDecoder(m)

    def prefill(s, ids, prefetch=True):
        m.reset(s); lg = None
        if prefetch:
            pf.start_prefetch(s, ids, C)
        for st in range(0, len(ids), C):
            ch = ids[st:st + C]
            cc = C if len(ch) == C else min(C, -(-len(ch) // TC) * TC)
            lg = pf.prefill(s, st, ch + [0] * (cc - len(ch)), len(ch))
        pf.pref = None
        return lg

    if "gsm" in PARTS:
        Q = json.load(open("/w/prompts_gsm60.json"))
        runs = []
        for q in Q:
            t0 = time.time(); lg = prefill(0, q["ids"], prefetch=False); tp = time.time() - t0
            out = [int(lg.argmax())]; t0 = time.time()
            while len(out) < 1024 and out[-1] not in STOP:
                out.append(int(dec.step(0, out[-1]).argmax()))
            text = tokz.decode(out, skip_special_tokens=False)
            nums = re.findall(r"-?\d[\d,]*\.?\d*", text.split("</think>")[-1].replace("$", ""))
            got = nums[-1].replace(",", "").rstrip(".") if nums else None
            ok = got is not None and abs(float(got) - float(str(q["ref"]).replace(",", ""))) < 1e-6
            runs.append(dict(idx=q["idx"], ref=q["ref"], got=got, ok=bool(ok), gen_tokens=len(out), prefill_s=round(tp, 2),
                             decode_tok_s=round((len(out) - 1) / (time.time() - t0), 2), text=text))
            print(f"[gf] gsm {q['idx']}: {ok} ({got} vs {q['ref']}) {runs[-1]['decode_tok_s']} tok/s", flush=True)
            rep["gsm60"] = dict(correct=sum(r["ok"] for r in runs), n=len(runs),
                                decode_tok_s_median=float(np.median([r["decode_tok_s"] for r in runs])), runs=runs)
            save()
        print("[gf] gsm60", rep["gsm60"]["correct"], "/", len(runs), flush=True)

    if "niah" in PARTS:
        class P:
            def reset(self, s): m.reset(s)
            def prefill(self, s, toks):
                t0 = time.time(); lg = prefill(s, toks); return lg, time.time() - t0, []
            def decode(self, s, tok):
                return dec.step(s, tok), 0, 0
        rep["niah2"] = niah.run(P(), 2, 32768)
        print("[gf] niah2", [x["found"] for x in rep["niah2"]["sessions"]], flush=True)
    rep["prefill_tm"] = pf.tm
    save()
finally:
    mc.close()
print("GF_DONE", flush=True)
