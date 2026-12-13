# stk counted decode (one card, one config per process). REFUSES to start unless /opt/ep0/quiet.flag exists and has owner=stk.
# Prompt 0 (115 tokens) token-by-token prefill (eager), traced greedy decode: 1 warm-up capture step + STK_STEPS counted
# steps. Each counted step is timed with wall clock around dec.step (includes the host readback of the token, so it is
# the per-token latency a user sees). Output: /mnt/nvme/qwen4-cache/stk_gate/counted_<CFG>_<TAG>.json
# Markers: STK_COUNTED_DONE / STK_COUNTED_FAIL / STK_COUNTED_REFUSED.
import os, sys, time, json, traceback
import numpy as np, torch, ttnn

sys.path.insert(0, os.environ.get("STK_TREE", "/w/stk"))
import flash_tp as ft
import flash_qsa as fq
from flash_tp_dec import TPDecoder

FLAG = "/opt/ep0/quiet.flag"
CFG = os.environ.get("STK_CFG", "base")
TAG = os.environ.get("STK_TAG", "x")
STEPS = int(os.environ.get("STK_STEPS", "256"))
FLAGS = {
    "base": dict(DENSE_SDPA=False, ROPE_HF=False, ATT_OUT=False),
    "dense_rope": dict(DENSE_SDPA=True, ROPE_HF=True, ATT_OUT=True),
}[CFG]
for k, v in FLAGS.items():
    setattr(fq, k, v)
OUTD = "/out/stk_gate"


def say(*a):
    print("[counted]", *a, flush=True)


def quiet_ok():
    if os.environ.get("STK_QUIET_OWNER") == "stk":
        return True, "launcher verified /opt/ep0/quiet.flag owner=stk on the host"
    try:
        txt = open(FLAG).read()
    except OSError:
        return False, "quiet.flag absent"
    owner = [l.split("=", 1)[1].strip() for l in txt.splitlines() if l.startswith("owner=")]
    return (owner == ["stk"]), f"quiet.flag owner={owner}"


def tok(lg):
    if lg.numel() == 1:
        return int(lg.reshape(-1)[0])
    return int(torch.argmax(lg.reshape(-1)[:248077].float()))


def main():
    ok, why = quiet_ok()
    say("quiet check:", why)
    if not ok:
        say("STK_COUNTED_REFUSED: not started, the host is not quiet for stk")
        return 3
    say("config", CFG, FLAGS, "steps", STEPS, "module flags", {k: getattr(fq, k) for k in FLAGS},
        "env", {k: v for k, v in os.environ.items() if k.startswith(("Q4_", "FLASH_", "STK_"))})
    ids = json.load(open("/w/prompts_gsm60_q4.json"))[0]["ids"]
    mc = ft.MeshCtx(trace_mb=256)
    m = ft.TPModel(mc, sessions=1, max_ctx=4096, kv_fmt="bf16", chunk=256, counts=None)
    dec = TPDecoder(m)
    m.reset(0)
    t0 = time.time()
    for tk in ids:
        lg = dec.step(0, tk, trace=False)
    say(f"prefill {len(ids)} tokens {time.time() - t0:.1f}s")
    cur = tok(lg)
    lg = dec.step(0, cur, trace=True)          # trace capture (not counted)
    cur = tok(lg)
    lg = dec.step(0, cur, trace=True)          # warm-up replay (not counted)
    cur = tok(lg)
    times, toks = [], []
    for r in range(STEPS):
        t1 = time.perf_counter()
        lg = dec.step(0, cur, trace=True)
        cur = tok(lg)
        times.append((time.perf_counter() - t1) * 1e3)
        toks.append(cur)
    arr = np.array(times)
    res = dict(cfg=CFG, tag=TAG, flags=FLAGS, steps=STEPS, ms_median=float(np.median(arr)), ms_mean=float(arr.mean()),
               tok_s_mean=float(1e3 / arr.mean()), tok_s_median=float(1e3 / np.median(arr)), ms=times, tokens=toks)
    os.makedirs(OUTD, exist_ok=True)
    json.dump(res, open(f"{OUTD}/counted_{CFG}_{TAG}.json", "w"))
    say(f"{CFG} {TAG}: median {res['ms_median']:.2f} ms/token = {res['tok_s_median']:.2f} tok/s; mean {res['tok_s_mean']:.2f} tok/s over {STEPS}")
    say("STK_COUNTED_DONE")


if __name__ == "__main__":
    try:
        sys.exit(main() or 0)
    except Exception:
        traceback.print_exc()
        say("STK_COUNTED_FAIL")
        sys.exit(1)
