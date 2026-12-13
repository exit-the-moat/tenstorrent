# flash1 / qwen4 P2: GSM8K on the TP/EP model (greedy, Qwen4 chat prompts). Knobs (env):
#   PROMPTS   prompt json (list of {idx, ref, ids}); default /w/prompts_gsm60_q4.json (made by mkgsm_q4.py)
#   NPROMPTS  how many prompts (default all; GSM-10 = 10)
#   MAX_NEW   max generated tokens (default 1024)
#   TOK       tokenizer.json (only for the decoded text; default /w/ref/tok/tokenizer.json)
#   OUT       result json (default /out/tp_gsm60.json)
#   COUNTS    optional routing counts .npy for the initial slot placement (default: none)
#   MAX_CTX   context for the KV cache (default 4096)
#   TRACE_MB  trace region in MB (default 768)
#   FLASH_ND  cards (1 or 2; see flash_cfg)
import os, sys, time, json
import numpy as np, torch, ttnn

ARGMAX_ON = os.environ.get("Q4_ARGMAX", "0") == "1"   # mk5 lever 2: step() returns [token] on the card-argmax path
def TOKEN(lg):
    return int(lg.reshape(-1)[0]) if ARGMAX_ON else int(lg.reshape(-1)[:248320].argmax())
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/mk5")
import flash_cfg as C_
import flash_tp as ft
from flash_tp_dec import TPDecoder
from tokenizers import Tokenizer

env = os.environ.get
PROMPTS = env("PROMPTS", "/w/prompts_gsm60_q4.json")
NPROMPTS = int(env("NPROMPTS", "0")) or None
MAX_NEW = int(env("MAX_NEW", "1024"))
TOK = env("TOK", "/w/ref/tok/tokenizer.json")
OUT = env("OUT", "/out/tp_gsm60.json")
COUNTS = env("COUNTS", "")
MAX_CTX = int(env("MAX_CTX", "4096"))
TRACE_MB = int(env("TRACE_MB", "768"))
STOP = set(C_.STOP)                       # generation_config eos ids (Qwen4: 248046, 248044)

tok = Tokenizer.from_file(TOK)
P = json.load(open(PROMPTS))[:NPROMPTS]
counts = np.load(COUNTS) if COUNTS else None
print(f"[gsm] nd={ft.ND} model={C_.MODEL_TYPE} prompts={len(P)} max_new={MAX_NEW} max_ctx={MAX_CTX} counts={'yes' if counts is not None else 'no'}", flush=True)
mc = ft.MeshCtx(trace_mb=TRACE_MB)
res = []
try:
    m = ft.TPModel(mc, sessions=1, max_ctx=MAX_CTX, kv_fmt="bf16", counts=counts)
    dec = TPDecoder(m)
    for q in P:
        m.reset(0)
        for t in q["ids"]:
            lg = dec.step(0, t)
        out = [TOKEN(lg)]
        t0 = time.time()
        while len(out) < MAX_NEW and out[-1] not in STOP:
            lg = dec.step(0, out[-1]); out.append(TOKEN(lg))
        text = tok.decode(out, skip_special_tokens=False)
        res.append(dict(idx=q["idx"], ref=q["ref"], text=text, gen_tokens=len(out), decode_tok_s=round((len(out) - 1) / max(1e-9, time.time() - t0), 2)))
        print(json.dumps(res[-1])[:200], flush=True)
    json.dump(dict(runs=res, nd=ft.ND, model_type=C_.MODEL_TYPE, max_new=MAX_NEW,
                   hit_rate=float(m.hits[:, 0].sum() / max(1, m.hits.sum()))), open(OUT, "w"), indent=1)
finally:
    mc.close()
print("TP_GSM_DONE", flush=True)
