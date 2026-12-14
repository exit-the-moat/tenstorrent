# GSM-60 quality gate for chunked prefill vs the token-loop prefill (1 card, same 60 questions, greedy).
# For each question: token-loop prefill + decode, then chunked prefill (TPPrefillB C=2048 by default) + decode.
# Scored inline with the same rule as runs/ep2c/ep2c_score.py: last "#### <number>" (else last number) vs ref.
# Env: C (2048), PF_B (1), MAX_NEW (448), NPROMPTS (all 60), TAG, TRACE_MB (256).
# Uses the production traced decode step (Q4_ARGMAX/Q4_DEMB/Q4_LMH_INK default on).
import os, sys, time, json, re
import torch, ttnn
_ROOT_B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT_B, "/w", "/w/stkd"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import flash_tp as ft
import flash_cfg as FC
from flash_tp_dec import TPDecoder
from flash_tp_prefill import TPPrefill
from flash_tp_moe2 import TPPrefillB
from tokenizers import Tokenizer

C = int(os.environ.get("C", "2048"))
PB = os.environ.get("PF_B", "1") == "1"
MAX_NEW = int(os.environ.get("MAX_NEW", "448"))
NPROMPTS = int(os.environ.get("NPROMPTS", "0")) or None
TAG = os.environ.get("TAG", f"gsm60_c{C}")
_OUT_ROOT = os.environ.get("Q4_CACHE_DIR", "/out")
OUTD = f"{_OUT_ROOT}/trace/{TAG}"; os.makedirs(OUTD, exist_ok=True)
def log(*a): print("[pfgsm60]", *a, flush=True)

PROMPTS = os.environ.get("PROMPTS", "/w/prompts_gsm60_q4.json")
Q = json.load(open(PROMPTS))[:NPROMPTS]
tokz = Tokenizer.from_file(os.environ.get("TOK", os.path.join(FC.MD, "tokenizer-compat", "tokenizer.json")))
STOP = set(FC.STOP)
log("prompts", len(Q), "C", C, "TPPrefillB", PB, "max_new", MAX_NEW, "stop", sorted(STOP))

mc = ft.MeshCtx(trace_mb=int(os.environ.get("TRACE_MB", "256")))
m = ft.TPModel(mc, sessions=1, max_ctx=int(os.environ.get("MAX_CTX", "4096")), kv_fmt="bf16", chunk=C, counts=None)
dec = TPDecoder(m)
pf = TPPrefillB(m) if PB else TPPrefill(m)
if hasattr(pf, "ring"):
    [f.result() for f in pf.ring.prebuild(threads=1)]

def tok(lg):
    return int(lg.reshape(-1)[0])

def release_traces():
    """Free the decode traces before a prefill allocates device buffers (their L1 outputs clash with prefill CBs)."""
    import gc
    for _key, val in list(getattr(dec, "traces", {}).items()):
        for t in val[0]:
            ttnn.release_trace(mc.mesh, t)
    dec.traces = {}
    gc.collect()

def loop_prefill(ids):
    m.reset(0); lg = None
    for t in ids:
        lg = dec.step(0, t)            # production traced step
    return lg

def chunk_prefill(ids):
    m.reset(0); lg = None
    pf.start_prefetch(0, ids, C)
    for st in range(0, len(ids), C):
        ch = ids[st:st + C]; v = len(ch)
        lg = pf.prefill(0, st, ch + [0] * (C - v), v)
    pf.pref = None
    return lg

def gen(lg):
    out = [tok(lg)]
    while len(out) < MAX_NEW and out[-1] not in STOP:
        out.append(tok(dec.step(0, out[-1])))   # traced decode
    return out

def score(text, ref):
    mm = re.findall(r"####\s*\$?([-0-9.,]+)", text)
    pred = mm[-1].replace(",", "").rstrip(".") if mm else None
    if pred is None:
        mm = re.findall(r"(-?[\d,]*\.?\d+)", text)
        pred = mm[-1].replace(",", "").rstrip(".") if mm else None
    try:
        good = pred is not None and float(pred) == float(str(ref).replace(",", ""))
    except (TypeError, ValueError):
        good = False
    return good, pred

runs = []
t_job = time.time()
tp_loop = tp_chunk = td_loop = td_chunk = 0.0
for n, q in enumerate(Q):
    ids = q["ids"]; ref = q["ref"]
    release_traces()
    t0 = time.time(); lg = loop_prefill(ids); t1 = time.time()
    g_loop = gen(lg); t2 = time.time()
    release_traces()
    t3 = time.time(); lgc = chunk_prefill(ids); t4 = time.time()
    g_chunk = gen(lgc); t5 = time.time()
    txt_l = tokz.decode(g_loop, skip_special_tokens=True)
    txt_c = tokz.decode(g_chunk, skip_special_tokens=True)
    ok_l, pred_l = score(txt_l, ref); ok_c, pred_c = score(txt_c, ref)
    tp_loop += t1 - t0; td_loop += t2 - t1; tp_chunk += t4 - t3; td_chunk += t5 - t4
    runs.append(dict(idx=q["idx"], ref=ref, ok_loop=ok_l, ok_chunk=ok_c, pred_loop=pred_l, pred_chunk=pred_c,
                     n_loop=len(g_loop), n_chunk=len(g_chunk),
                     t_loop_prefill=round(t1 - t0, 2), t_loop_decode=round(t2 - t1, 2),
                     t_chunk_prefill=round(t4 - t3, 2), t_chunk_decode=round(t5 - t4, 2),
                     text_loop=txt_l, text_chunk=txt_c))
    log(n, "idx", q["idx"], "ref", ref, "loop", ok_l, pred_l, "chunk", ok_c, pred_c,
        "| loop %.1fs+%.1fs chunk %.1fs+%.1fs" % (t1 - t0, t2 - t1, t4 - t3, t5 - t4))

s_loop = sum(r["ok_loop"] for r in runs); s_chunk = sum(r["ok_chunk"] for r in runs)
rep = dict(C=C, TPPrefillB=PB, prompts=len(runs), max_new=MAX_NEW,
           score_loop=s_loop, score_chunk=s_chunk, gap=s_loop - s_chunk,
           wall_s=round(time.time() - t_job, 1),
           prefill_loop_s=round(tp_loop, 1), prefill_chunk_s=round(tp_chunk, 1),
           decode_loop_s=round(td_loop, 1), decode_chunk_s=round(td_chunk, 1), runs=runs)
json.dump(rep, open(f"{OUTD}/gsm60_report.json", "w"), indent=1)
log("GSM60 loop", s_loop, "/", len(runs), "chunk", s_chunk, "/", len(runs), "gap", rep["gap"])
log("time: loop prefill %.0fs decode %.0fs | chunk prefill %.0fs decode %.0fs | wall %.0fs" %
    (tp_loop, td_loop, tp_chunk, td_chunk, rep["wall_s"]))
diffs = [(r["idx"], r["ref"], r["pred_loop"], r["pred_chunk"]) for r in runs if r["ok_loop"] != r["ok_chunk"]]
log("per-question disagreements", json.dumps(diffs))
mc.close()
log("PFGSM60_DONE")
