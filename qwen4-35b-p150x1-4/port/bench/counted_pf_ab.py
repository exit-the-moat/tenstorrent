# stkd counted 8k prefill A/B (card 0, one model build). Arms: A = base (PFL_DENSE_ATT off), B = dense (on), run in the
# order A,B,B,A. Each arm: reset the session, chunked prefill of the 8192-token prompt (TPPrefillB, C 2048), device-synced
# wall clock; tok/s = 8192 / time. One uncounted warm-up prefill first. REFUSES unless /opt/ep0/quiet.flag is owner=stk
# (checked by the launcher on the host: REQUIRE_QUIET=1).
# Output: /out/trace/counted_pf_ab/ab.json. Markers: AB_DONE / AB_FAIL.
import os, sys, json, time, traceback
import numpy as np
import torch
import ttnn

sys.path.insert(0, "/w/stkd")
sys.path.insert(0, "/w/stkd/bench")
import flash_tp as ft
import flash_qsa as fq
from flash_tp_moe2 import TPPrefillB

N = int(os.environ.get("AB_N", "8192"))
C = int(os.environ.get("C", "2048"))
ORDER = os.environ.get("AB_ORDER", "A,B,B,A").split(",")
OUTD = "/out/trace/counted_pf_ab"
os.makedirs(OUTD, exist_ok=True)


def say(*a):
    print("[ab]", *a, flush=True)


def main():
    base = json.load(open("/w/prompts_gsm60_q4.json"))[0]["ids"]
    ids = [base[i % len(base)] for i in range(N)]
    say("flags at start: PFL_DENSE_ATT", fq.PFL_DENSE_ATT, "PFL_BLOCKMASK", fq.PFL_BLOCKMASK, "N", N, "C", C, "order", ORDER)
    mc = ft.MeshCtx(trace_mb=256)
    m = ft.TPModel(mc, sessions=1, max_ctx=max(16384, N + C), kv_fmt="bf16", chunk=C, counts=None)
    pf = TPPrefillB(m)

    def prefill():
        m.reset(0)
        lg = None
        for st in range(0, len(ids), C):
            ch = ids[st:st + C]
            lg = pf.prefill(0, st, ch + [0] * (C - len(ch)), len(ch))
        ttnn.synchronize_device(mc.mesh)
        return lg

    prefill()                                   # uncounted warm-up (base path)
    res = []
    for arm in ORDER:
        fq.PFL_DENSE_ATT = (arm == "B")
        t0 = time.perf_counter()
        lg = prefill()
        dt = time.perf_counter() - t0
        res.append(dict(arm=arm, dense=fq.PFL_DENSE_ATT, prefill_s=round(dt, 3), tok_s=round(N / dt, 1)))
        say(f"arm {arm} dense={fq.PFL_DENSE_ATT}: {dt:.3f} s  {N / dt:.1f} tok/s")
    summ = {}
    for r in res:
        summ.setdefault(r["arm"], []).append(r["tok_s"])
    summary = {k: dict(tok_s=v, median=float(np.median(v))) for k, v in summ.items()}
    say("arm medians:", {k: round(v["median"], 1) for k, v in summary.items()})
    if "A" in summary and "B" in summary:
        say(f"B/A median ratio {summary['B']['median'] / summary['A']['median']:.4f}")
    json.dump(dict(order=ORDER, N=N, C=C, runs=res, summary=summary), open(f"{OUTD}/ab.json", "w"), indent=1)
    say("AB_DONE")
    ttnn.close_mesh_device(mc.mesh)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        say("AB_FAIL")
        sys.exit(1)
