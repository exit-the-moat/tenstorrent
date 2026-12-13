"""D3b step 1a: target greedy continuations + hidden tap candidates for the cheap AL check.

Runs the 1-card production target (flash_card.FlashModel, merged q4/final) on GSM8K prompts
(env PROMPTS, default 0,1,2), each followed by N greedy tokens it generates itself, capturing the
DFlash tap candidates at layers [19,23,27,31,35] with FLASH_TAPS (debug switch, default off; see
patch_d3b.py):

  a  mixed attn input of layer tap+1  (state after the tap layer - the du.py "+1" point)
  p  mixed attn input of layer tap
  h4 4-stream layer input of layer tap+1 [4,2048]
  c  attention output of layer tap
  m  mlp mixed input of layer tap

Writes /w/df2/df2_al_target_p<i>.npz per prompt:
  taps_a/taps_p/taps_c/taps_m [P+N, 5, 2048] float32, taps_h4 [P+N, 5, 4, 2048] float32
  tokens [P+N] int64 (prompt ids, then the N greedy continuation tokens), prompt_len, gen_next,
  mask_token_id, prompt_index

Greedy: y_0 = argmax(logits after the last prompt token); every generated token is fed back, so
tokens[P+i] is the model's own continuation at position P+i (what a plain decode would emit).
"""
import json
import os
import sys
import time

import numpy as np
import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/w/model")
sys.path.insert(0, "/w")
sys.path.insert(0, HERE)

TAPS = [int(x) for x in os.environ.get("FLASH_TAPS", "19,23,27,31,35").split(",") if x.strip()]
os.environ["FLASH_TAPS"] = ",".join(str(t) for t in TAPS)      # read in FlashModel.__init__

import flash_card as fc  # noqa: E402

KEYS = ("a", "p", "c", "m")


def cap(m):
    return ({k: np.stack([np.asarray(m.last_taps[t][k], np.float32) for t in TAPS]) for k in KEYS},
            np.stack([np.asarray(m.last_taps[t]["h4"], np.float32) for t in TAPS]))


def run_prompt(m, ids, N, tag):
    t1 = time.time()
    acc = {k: [] for k in KEYS}
    h4s, toks = [], []
    lg = None
    for i, tok in enumerate(ids):
        lg, _, _ = m.step(tok)
        c, h4 = cap(m)
        for k in KEYS:
            acc[k].append(c[k])
        h4s.append(h4)
        toks.append(tok)
        if i == 0 or (i + 1) % 64 == 0:
            print("%s prompt %d/%d %.1fs" % (tag, i + 1, len(ids), time.time() - t1), flush=True)
    y = int(lg.argmax())
    for i in range(N):
        toks.append(y)
        lg, _, _ = m.step(y)
        c, h4 = cap(m)
        for k in KEYS:
            acc[k].append(c[k])
        h4s.append(h4)
        y = int(lg.argmax())
        if (i + 1) % 16 == 0:
            print("%s gen %d/%d %.1fs" % (tag, i + 1, N, time.time() - t1), flush=True)
    print("%s continuation: %s" % (tag, np.asarray(toks[len(ids):], np.int64).tolist()), flush=True)
    out = dict(tokens=np.asarray(toks, np.int64), prompt_len=np.int64(len(ids)),
               gen_next=np.int64(y), taps_h4=np.stack(h4s).astype(np.float32),
               taps_layers=np.asarray(TAPS, np.int64))
    for k in KEYS:
        out["taps_" + k] = np.stack(acc[k]).astype(np.float32)
    return out, time.time() - t1


def main():
    N = int(os.environ.get("N", "64"))
    which = [int(x) for x in os.environ.get("PROMPTS", "0,1,2").split(",") if x.strip()]
    long_len = int(os.environ.get("LONG", "0"))
    mask_id = int(os.environ.get("DF2_MASK", "248077"))
    prompts = json.load(open("/w/prompts_gsm60_q4.json"))
    print("prompts %s, generate %d, taps %s, long %d" % (which, N, TAPS, long_len), flush=True)

    dev = ttnn.open_device(device_id=0)
    try:
        t0 = time.time()
        m = fc.FlashModel(dev)
        print("target loaded %.1fs" % (time.time() - t0), flush=True)
        jobs = [(pi, [int(t) for t in prompts[pi]["ids"]]) for pi in which]
        if long_len:                     # one synthetic long prefix: prompt 0 repeated (a concatenation
            ids0 = [int(t) for t in prompts[0]["ids"]]   # of different prompts made the model emit EOS)
            cat = (ids0 * (long_len // len(ids0) + 1))[:long_len]
            jobs.append((100, cat))
        for pi, ids in jobs:
            m.reset()
            out, dt = run_prompt(m, ids, N, "p%d" % pi)
            out["mask_token_id"] = np.int64(mask_id)
            out["prompt_index"] = np.int64(pi)
            fn = "/w/df2/df2_al_target_p%d.npz" % pi
            np.savez_compressed(fn, **out)
            print("saved %s taps %s tokens %s in %.1fs" % (fn, out["taps_a"].shape,
                                                           out["tokens"].shape, dt), flush=True)
    finally:
        ttnn.close_device(dev)
    print("AL_TARGET_DONE", flush=True)


if __name__ == "__main__":
    main()
