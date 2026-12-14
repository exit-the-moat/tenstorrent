# stkpa needle gate: 20-needle prompts (niah.build, seeded, same prompts for base and dense), production chunked prefill
# (TPPrefillB, C=2048), greedy decode, scored per needle (niah.score). Env: NIAH_CTX (prompt length target), NIAH_SEED,
# NIAH_GEN (max new tokens), PFL_DENSE_ATT (0 base / 1 dense), TAG. Writes /out/trace/<TAG>/niah.json.
import os, sys, json, time, traceback
import numpy as np
import torch

_HERE_B = os.path.dirname(os.path.abspath(__file__))
_ROOT_B = os.path.dirname(_HERE_B)
for _p in (_HERE_B, _ROOT_B, "/w/stkd", "/w/stkd/bench"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import flash_tp as ft
from flash_tp_dec import TPDecoder
from flash_tp_moe2 import TPPrefillB
from flash_tp_prefill import TPPrefill
import niah
from tokenizers import Tokenizer

CTX = int(os.environ.get("NIAH_CTX", "8192"))
SEED = int(os.environ.get("NIAH_SEED", "1234"))
NGEN = int(os.environ.get("NIAH_GEN", "400"))
C = int(os.environ.get("C", "2048"))
TAG = os.environ.get("TAG", "niah")
_OUT_ROOT = os.environ.get("Q4_CACHE_DIR", "/out")
OUTD = f"{_OUT_ROOT}/trace/{TAG}"
os.makedirs(OUTD, exist_ok=True)
STOP = (248044, 248046)


def say(*a):
    print("[niah]", *a, flush=True)


def tok(lg):
    if lg.numel() == 1:
        return int(lg.reshape(-1)[0])
    return int(torch.argmax(lg.reshape(-1)[:248077].float()))


def main():
    t0 = time.time()
    tok_path = os.environ.get("TOK") or os.path.join(ft.C_.MD, "tokenizer-compat", "tokenizer.json")
    tk = Tokenizer.from_file(tok_path)
    ids, needles, _ = niah.build(tk, CTX - 512, SEED)
    say(f"prompt {len(ids)} tokens, 20 needles, seed {SEED}, dense {os.environ.get('PFL_DENSE_ATT', '0')}")
    mc = ft.MeshCtx(trace_mb=256)
    m = ft.TPModel(mc, sessions=1, max_ctx=max(16384, CTX + C), kv_fmt="bf16", chunk=C, counts=None)
    pf = TPPrefillB(m) if os.environ.get('NIAH_PF', 'b') == 'b' else TPPrefill(m)
    dec = TPDecoder(m)
    m.reset(0)
    tp0 = time.time()
    lg = None
    pf.start_prefetch(0, ids, C) if hasattr(pf, 'start_prefetch') and os.environ.get('NIAH_PREFETCH', '0') == '1' else None
    for st in range(0, len(ids), C):
        ch = ids[st:st + C]
        lg = pf.prefill(0, st, ch + [0] * (C - len(ch)), len(ch))
    pf.pref = None
    ttft = time.time() - tp0
    say(f"prefill {len(ids)} tokens: {ttft:.2f} s ({len(ids) / ttft:.0f} tok/s)")
    out = [tok(lg)]
    td = time.time()
    while len(out) < NGEN and out[-1] not in STOP:
        out.append(tok(dec.step(0, out[-1], trace=True)))
    text = tk.decode(out)
    found, detail = niah.score(text, needles)
    say(f"found {found}/20 needles; gen {len(out)} tokens in {time.time() - td:.1f} s")
    say("answer:", repr(text[:400]))
    res = dict(tag=TAG, ctx=CTX, prompt_tokens=len(ids), seed=SEED, dense=os.environ.get("PFL_DENSE_ATT", "0"),
               found=found, of=20, prefill_s=round(ttft, 2), gen_tokens=len(out), answer=text, detail=detail)
    json.dump(res, open(f"{OUTD}/niah.json", "w"), indent=1, ensure_ascii=False)
    say("NIAH_DONE")
    ft.MeshCtx.close(mc) if hasattr(ft.MeshCtx, "close") else None


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        say("NIAH_FAIL")
        sys.exit(1)
