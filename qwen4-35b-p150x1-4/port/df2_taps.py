"""D3a: capture the DFlash target taps from the 1-card Qwen4 model.

Taps = the 2048-wide hidden after each target layer in [19,23,27,31,35].  du.py:380-385 in
the SGLang reference: "DFlash uses hidden states after each selected target layer (HF-style).
SGLang captures before layer i, so the model hook will typically add +1."  Qwen4's residual
stream is 4x2048 hyper-connections, so the 2048-wide hidden at that point is the mixed input
of the next layer's attn_hyper_connection (per-stream RMSNorm + sigmoid mix).  FlashModel
records it in `last_taps[L]` (patched, FLASH_TAPS switch, default off).

Run: CARDS=<n> MODEL=/opt/llm/hf/qwen4-35b-a3b-fp8 MODEL_NAME=qwen4 /opt/qwen4/run.sh \
       python3 -I df2/df2_taps.py
Writes /w/df2/df2_taps_p<NT>.npz: taps [NT, 5, 2048] f32 (layer order 19,23,27,31,35), ids,
positions, prompt.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import ttnn

sys.path.insert(0, "/w/model")
sys.path.insert(0, "/w")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # patched worktree copy first
import flash_card as fc
from flash_cfg import H

TAPS = [int(x) for x in os.environ.get("TAPS", "19,23,27,31,35").split(",")]
NT = int(os.environ.get("NT", "64"))
PROMPTS = os.environ.get("PROMPTS", "/w/prompts_gsm60_q4.json")
os.environ["FLASH_TAPS"] = ",".join(str(t) for t in TAPS)

prompts = json.load(open(PROMPTS))
ids = [int(t) for t in prompts[0]["ids"][:NT]]
assert len(ids) == NT, (len(ids), NT)
print("[taps] prompt %r ids[:8]=%s" % (prompts[0].get("prompt", "")[:60], ids[:8]), flush=True)

dev = ttnn.open_device(device_id=0, l1_small_size=32768)
try:
    t0 = time.time()
    m = fc.FlashModel(dev)
    print("[taps] model loaded in %.0fs; taps=%s" % (time.time() - t0, TAPS), flush=True)
    m.reset()
    out = np.zeros((NT, len(TAPS), H), np.float32)
    t1 = time.time()
    for i, tok in enumerate(ids):
        m.step(tok)
        assert len(m.last_taps) == len(TAPS), (i, sorted(m.last_taps))
        out[i] = np.stack([m.last_taps[t] for t in TAPS])
        if i % 16 == 15:
            print("[taps] %d/%d tokens (%.1fs)" % (i + 1, NT, time.time() - t1), flush=True)
    dt = time.time() - t1
finally:
    ttnn.close_device(dev)

np.savez("/w/df2/df2_taps_p%d.npz" % NT, taps=out, ids=np.array(ids, np.int64),
         positions=np.arange(NT, dtype=np.int32), prompt=prompts[0].get("prompt", "")[:200])
print("[taps] %d tokens in %.1fs (%.3f s/token)" % (NT, dt, dt / NT), flush=True)
print("[taps] mean %.5f std %.5f absmax %.4f" % (out.mean(), out.std(), np.abs(out).max()), flush=True)
print("TAPS_DONE", flush=True)
