"""Full-model GSM-10 (10/10) + DFlash2 speed benchmark for Q4_DF2_FAST=1 on Card 2.
HOLD until host RAM slot is clear (available >= 28 GiB, no other full-model container running).
"""
import os, sys, json, re, time
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")

# Opt-in fast stack (plain 105.7 tok/s + DFlash2 R=8 verify stack)
for k, v in (
    ("FLASH_ND", "1"),
    ("FLASH_EXPERTS", "bsfp4"),
    ("Q4_GDNFAST", "1"),
    ("FLASH_GDN_CS", "2"),
    ("Q4_DENSE_SDPA", "1"),
    ("Q4_QSA_FUSE", "1"),
    ("Q4_WODRAM", "1"),
    ("Q4_HCFUSE2", "1"),
    ("Q4_HCFUSE2_INJ", "1"),
    ("Q4_HCFUSE2_L1", "1"),
    ("Q4_HCFUSE2_M8", "1"),
    ("Q4_SH9", "1"),
    ("Q4_RT8SM", "1"),
    ("Q4_MOESKEL", "1"),
    ("Q4_MOETAIL", "1"),
    ("Q4_SKIP_ZERO_RY", "1"),
    ("Q4_LMH_AMAX", "1"),
    ("Q4_DF2_MOE", "1"),
    ("Q4_DF2_MOE_FS", "1"),
    ("Q4_RT9_M8", "1"),
    ("Q4_DF2_SDPA", "1"),
    ("Q4_DF2_HPROJ_CARD", "1"),
    ("Q4_DF2_FAST", "1"),
    ("Q4_PLE_DEV3", "0"),
    ("Q4_GQB", "0"),
):
    os.environ.setdefault(k, v)

import torch, ttnn
import flash_cfg as C_
import flash_tp as ft
from flash_tp_dec import TPDecoder
from df2_engine import DF2SpecEngine
from tokenizers import Tokenizer

PROMPTS = os.environ.get("PROMPTS", "/w/prompts_gsm60_q4.json")
_n_arg = None
for _i, _a in enumerate(sys.argv[1:]):
    if _a == "--n" and _i + 2 < len(sys.argv):
        _n_arg = int(sys.argv[_i + 2])
    elif _a.startswith("--n="):
        _n_arg = int(_a.split("=", 1)[1])
if _n_arg is not None:
    SEL = list(range(_n_arg))
else:
    SEL = [int(x) for x in os.environ.get("SEL", "0,1,2,3,4,5,6,7,8,9").split(",")]
MAX_NEW = int(os.environ.get("MAX_NEW", "512"))
MAXC = int(os.environ.get("DF2_MAXC", "768"))
DHEAD = os.environ.get("DF2_DRAFT_HEAD", "bf4")
_OUT_ROOT = os.environ.get("Q4_CACHE_DIR", "/out")
OUT = os.environ.get("OUT", f"{_OUT_ROOT}/df2_merge_gsm10_bf4.json")

def extract_num(text):
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text.replace(",", ""))
    return m[-1] if m else None

def main():
    tok_p = os.environ.get("TOK") or os.path.join(C_.MD, "tokenizer-compat", "tokenizer.json")
    if not os.path.isfile(tok_p):
        tok_p = "/w/ref/tok/tokenizer.json"
    tok = Tokenizer.from_file(tok_p)
    all_p = json.load(open(PROMPTS))
    mc = ft.MeshCtx(trace_mb=int(os.environ.get("TRACE_MB", "768")))
    runs = []
    try:
        t0 = time.perf_counter()
        m = ft.TPModel(mc, sessions=1, max_ctx=4096, kv_fmt="bf16", counts=None)
        dec1 = TPDecoder(m)
        eng = DF2SpecEngine(m, dec1, maxc=MAXC, draft_head=DHEAD)
        print(f"[df2] model+engine loaded in {time.perf_counter()-t0:.1f}s (draft_head={DHEAD} maxc={MAXC})", flush=True)

        t_w = time.perf_counter()
        eng.warmup(sample_tok=int(all_p[SEL[0]]["ids"][0]))
        print(f"[df2] warmup+trace capture done in {time.perf_counter()-t_w:.1f}s", flush=True)

        correct = 0
        for idx in SEL:
            q = all_p[idx]
            ids = [int(x) for x in q["ids"]]
            ref = str(q["ref"]).strip()
            out_ids, st = eng.generate(ids, max_new=MAX_NEW, trace=True, dbg=(idx == SEL[0]))
            txt = tok.decode(out_ids, skip_special_tokens=False)
            got = extract_num(txt)
            ok = (got == ref)
            correct += int(ok)
            rec = dict(idx=q["idx"], P=len(ids), ref=ref, got=got, ok=ok, **st, text=txt[-200:])
            runs.append(rec)
            print(f"[p{idx:02d}] ok={ok} ref={ref} got={got} | tok={st['gen_tokens']} AL={st['AL']:.2f} "
                  f"tok/s={st['tok_s']:.1f} ms/step={st['ms_per_step']:.2f} "
                  f"(dft={st['draft_ms']:.2f} ver={st['verify_ms']:.2f} com={st['commit_ms']:.2f} ctx={st['ctx_append_ms']:.2f})",
                  flush=True)

        import statistics
        mean_al = sum(r["AL"] for r in runs) / max(1, len(runs))
        med_al = statistics.median(r["AL"] for r in runs) if runs else 0.0
        med_tps = statistics.median(r["tok_s"] for r in runs) if runs else 0.0
        peak_tps = max((r["tok_s"] for r in runs), default=0.0)
        mean_ms = sum(r["ms_per_step"] for r in runs) / max(1, len(runs))
        tot_tok = sum(max(0, r["gen_tokens"] - 1) for r in runs)
        tot_s = sum(r["decode_s"] for r in runs)
        agg_tps = tot_tok / max(tot_s, 1e-9)
        summary = dict(
            correct=correct, total=len(runs),
            mean_AL=round(mean_al, 3), median_AL=round(med_al, 3),
            agg_tok_s=round(agg_tps, 2), median_tok_s=round(med_tps, 2), peak_tok_s=round(peak_tps, 2),
            mean_ms_per_step=round(mean_ms, 2),
            mean_draft_ms=round(sum(r["draft_ms"] for r in runs) / max(1, len(runs)), 2),
            mean_verify_ms=round(sum(r["verify_ms"] for r in runs) / max(1, len(runs)), 2),
            mean_commit_ms=round(sum(r["commit_ms"] for r in runs) / max(1, len(runs)), 2),
            mean_ctx_ms=round(sum(r["ctx_append_ms"] for r in runs) / max(1, len(runs)), 2),
            draft_head=DHEAD, maxc=MAXC, runs=runs,
        )
        json.dump(summary, open(OUT, "w"), indent=1)
        print(f"\n=== GSM-{len(runs)} SUMMARY ({DHEAD}): {correct}/{len(runs)} | mean_AL={mean_al:.3f} med_AL={med_al:.3f} | "
              f"agg_tok/s={agg_tps:.2f} med_tok/s={med_tps:.2f} peak_tok/s={peak_tps:.2f} | "
              f"ms/step={mean_ms:.2f} (dft={summary['mean_draft_ms']:.2f} ver={summary['mean_verify_ms']:.2f} "
              f"com={summary['mean_commit_ms']:.2f} ctx={summary['mean_ctx_ms']:.2f}) ===", flush=True)
    finally:
        mc.close()

if __name__ == "__main__":
    main()
