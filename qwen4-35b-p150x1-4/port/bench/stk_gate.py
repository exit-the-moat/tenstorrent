# stk one-card gate driver (candidate 1 + 3a/3b). One config per process.
#   STK_CFG = base | dense | dense_rope     (dense = Q4_DENSE_SDPA path; dense_rope = + Q4_STK_ROPEHF + Q4_ATT_OUT)
#   STK_TRACE = 0 (eager: records tokens and the hidden state of every layer at every decode step) | 1 (traced: tokens only)
#   STK_STEPS = 64 greedy decode steps after the prompt (prompt 0 of prompts_gsm60_q4.json, prefilled token by token).
# Output: /out/stk_gate/<CFG>_<eager|traced>.npz (tokens, H[step, layer, HC*H] for eager). Compare with stk_gate_compare.py.
# Markers: STK_GATE_DONE / STK_GATE_FAIL. Runs on card 1 under the card lock (stk_run.sh).
import os, sys, time, json, traceback
import numpy as np, torch, ttnn

sys.path.insert(0, os.environ.get("STK_TREE", "/w/stk"))   # model tree: /w/stk (q4/stk), /w/stkm (merged), /w/model (live)
import flash_tp as ft
import flash_qsa as fq
from flash_tp_dec import TPDecoder

CFG = os.environ.get("STK_CFG", "base")
TRACE = os.environ.get("STK_TRACE", "0") == "1"
STEPS = int(os.environ.get("STK_STEPS", "64"))
NLAY = 40
FLAGS = {
    "base": dict(DENSE_SDPA=False, ROPE_HF=False, ATT_OUT=False),
    "dense": dict(DENSE_SDPA=True, ROPE_HF=False, ATT_OUT=False),
    "dense_rope": dict(DENSE_SDPA=True, ROPE_HF=True, ATT_OUT=True),
}[CFG]
for k, v in FLAGS.items():
    setattr(fq, k, v)
TAG = f"{CFG}_{'traced' if TRACE else 'eager'}{os.environ.get('STK_SUF', '')}"
OUTD = "/out/stk_gate"
os.makedirs(OUTD, exist_ok=True)


def say(*a):
    print("[stkgate]", *a, flush=True)


def tok(lg):
    # Q4_ARGMAX=1 (the default in flash_tp_dec): step() returns the on-card argmax as a one-element tensor
    if lg.numel() == 1:
        return int(lg.reshape(-1)[0])
    return int(torch.argmax(lg[:248077].float()))


class Rec(TPDecoder):
    """Records the hidden state after every layer block of the current step (eager only)."""
    def __init__(self, m):
        super().__init__(m)
        self.rec = {}

    def _run(self, ops, s, o):
        for op in ops:
            super()._run([op], s, o)
            if op[0] == "B" and op[1] < NLAY:
                self.rec[op[1]] = self.mc.host0(o["h"]).float().reshape(-1).clone().numpy()


def main():
    say("config", CFG, FLAGS, "trace", TRACE, "steps", STEPS, "flash_qsa from", fq.__file__)
    ids = json.load(open("/w/prompts_gsm60_q4.json"))[0]["ids"]
    mc = ft.MeshCtx(trace_mb=256)
    m = ft.TPModel(mc, sessions=1, max_ctx=4096, kv_fmt="bf16", counts=None)
    dec = TPDecoder(m) if TRACE else Rec(m)
    m.reset(0)
    t0 = time.time()
    for tk in ids:
        lg = dec.step(0, tk, trace=False)
    say(f"prefill {len(ids)} tokens eager {time.time() - t0:.1f}s")
    cur = tok(lg)
    toks, H = [], []
    t1 = time.time()
    for r in range(STEPS):
        lg = dec.step(0, cur, trace=TRACE)
        if not TRACE:
            H.append(np.stack([dec.rec[L] for L in range(NLAY)]))
        cur = tok(lg)
        toks.append(cur)
        if r % 16 == 0 or r == STEPS - 1:
            say(f"step {r} token {cur} ({time.time() - t1:.1f}s)")
    np.savez(f"{OUTD}/{TAG}.npz", tokens=np.array(toks, dtype=np.int64),
             H=(np.array(H, dtype=np.float32) if H else np.zeros((0,))))
    say("saved", f"{OUTD}/{TAG}.npz", "tokens", toks[:8], "...")
    say("STK_GATE_DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        say("STK_GATE_FAIL")
        sys.exit(1)
