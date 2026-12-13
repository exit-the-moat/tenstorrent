# pf gate: chunked prefill on Qwen4 (1 card) vs the existing token loop (TPDecoder.step).
# Env: C (chunk rows the model is built for), N (prompt tokens, ids cycled from prompts_gsm60_q4.json[0]),
# PF_MODE=both|chunk|loop, PF_REPS, PF_B=1 -> TPPrefillB, PF_DBG=1 -> per-layer hidden PCC, TRACE_MB, TAG.
# The token loop runs with Q4_ARGMAX=0 Q4_DEMB=0 Q4_LMH_INK=0 (full logits) - set in the caller env.
import os, sys, time, json
import numpy as np, torch, ttnn
sys.path.insert(0, "/w/model")
import flash_tp as ft
from flash_tp_dec import TPDecoder, VOCAB_REAL
from flash_tp_prefill import TPPrefill
from flash_tp_moe2 import TPPrefillB

C = int(os.environ.get("C", "1024"))
N = int(os.environ.get("N", "115"))
MODE = os.environ.get("PF_MODE", "both")
REPS = int(os.environ.get("PF_REPS", "1"))
TAG = os.environ.get("TAG", f"c{C}n{N}")
USEB = os.environ.get("PF_B", "0") == "1"
DBG = os.environ.get("PF_DBG", "0") == "1"
OUTD = f"/out/trace/{TAG}"; os.makedirs(OUTD, exist_ok=True)

def log(*a): print("[pf]", *a, flush=True)

base = json.load(open("/w/prompts_gsm60_q4.json"))[0]["ids"]
ids = [base[i % len(base)] for i in range(N)]

log("build model C", C, "N", N, "max_ctx", max(16384, N + C), "TPPrefillB", USEB, "DBG", DBG)
mc = ft.MeshCtx(trace_mb=int(os.environ.get("TRACE_MB", "256")))
m = ft.TPModel(mc, sessions=1, max_ctx=max(16384, N + C), kv_fmt="bf16", chunk=C, counts=None)

class Rec(TPDecoder):
    def __init__(self, m):
        super().__init__(m); self.rec = {}
    def _run(self, ops, s, o):
        for op in ops:
            super()._run([op], s, o)
            if op[0] == "B":
                self.rec[op[1]] = mc.host0(o["h"]).float().reshape(-1).clone()

dec = Rec(m) if DBG else TPDecoder(m)
pf = TPPrefillB(m) if USEB else TPPrefill(m)
if hasattr(pf, "ring"):
    [f.result() for f in pf.ring.prebuild(threads=1)]

def chunked(ids, pref=True):
    m.reset(0); lg = None
    pf.dbg_h = []
    if pref:
        pf.start_prefetch(0, ids, C)
    for st in range(0, len(ids), C):
        ch = ids[st:st + C]; v = len(ch)
        lg = pf.prefill(0, st, ch + [0] * (C - v), v)
    pf.pref = None
    return lg

def loop(ids):
    m.reset(0); lg = None
    for tk in ids:
        lg = dec.step(0, tk, trace=False)
    return lg

def cos(a, b):
    a = a.float().reshape(-1); b = b.float().reshape(-1)
    k = min(len(a), len(b)); a, b = a[:k], b[:k]
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))

def top1(lg):
    return int(torch.argmax(lg[:VOCAB_REAL].float()))

rep = dict(C=C, N=N, mode=MODE, reps=REPS, TPPrefillB=USEB)

if MODE in ("both", "chunk"):
    t0 = time.time(); chunked(ids); ttnn.synchronize_device(mc.mesh)
    rep["warm_s"] = round(time.time() - t0, 2)
    log("warm chunked", rep["warm_s"], "s")
    times = []
    for r in range(REPS):
        pf.tm.clear(); (pf.dm.tm.clear() if hasattr(pf,"dm") else None)
        t0 = time.time(); lg_c = chunked(ids); ttnn.synchronize_device(mc.mesh); dt = time.time() - t0
        times.append(dt); log(f"chunked r{r}: {dt:.3f}s {N/dt:.1f} tok/s")
    rep["chunk_s"] = [round(t, 3) for t in times]
    rep["chunk_tok_s"] = [round(N / t, 1) for t in times]
    rep["chunk_median_s"] = round(float(np.median(times)), 3)
    rep["chunk_tm_ms"] = {k: round(1e3 * v / max(1, len(times)), 1) for k, v in pf.tm.items()}
    torch.save(lg_c, f"{OUTD}/chunk_logits.pt")

if MODE in ("both", "loop"):
    t0 = time.time(); lg_r = loop(ids); dt = time.time() - t0
    rep["loop_s"] = round(dt, 3); rep["loop_tok_s"] = round(N / dt, 1)
    log(f"token loop: {dt:.3f}s {N/dt:.1f} tok/s")
    torch.save(lg_r, f"{OUTD}/ref_logits.pt")
    if MODE == "both":
        rep["pcc_cos"] = round(cos(lg_c, lg_r), 6)
        rep["top1_chunk"] = top1(lg_c); rep["top1_ref"] = top1(lg_r)
        rep["top1_same"] = rep["top1_chunk"] == rep["top1_ref"]
        log("PCC", rep["pcc_cos"], "top1", rep["top1_chunk"], rep["top1_ref"])
    if DBG:
        pc = {L: round(cos(pf.dbg_h[L], dec.rec[L]), 5) for L in range(len(pf.dbg_h)) if L in dec.rec}
        rep["pcc_layers"] = pc
        log("per-layer PCC", pc)
        torch.save(dict(pref=pf.dbg_h, loop={L: dec.rec[L] for L in dec.rec}), f"{OUTD}/dbg_h.pt")

json.dump(rep, open(f"{OUTD}/meta_pf.json", "w"), indent=1)
import flash_qsa as _fq
json.dump({f"{k[0]}|{k[1]}": v for k, v in _fq.SEG.items()}, open(f"{OUTD}/seg.json", "w"))
log("wrote", f"{OUTD}/meta_pf.json")
log("dm_tm_ms", {k: round(1e3*v/max(1,REPS),1) for k,v in (pf.dm.tm.items() if hasattr(pf,"dm") else [])}); mc.close()
log("PF_DONE")
