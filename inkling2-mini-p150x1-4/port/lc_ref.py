"""ink2 lc_ref: long_ctx.py reference half only (LC_DEC = the decoded tokens)."""
"""ink2 S17 long-context decode check (no CPU golden needed): a long prompt (the long_window golden's item list tiled to
LC_N tokens, its question at the end) is batch-prefilled, then K tokens are decoded greedily with the traced decode
(AttD over the long cache). Reference: reset, prefill the prompt again, then prefill the K-1 decoded tokens with all
logits (prefill attention = a separate implementation): every decoded token must be the prefill argmax at its position.
Env: LC_N (prompt tokens, default 8192), LC_K (default 16); INK_L must be >= LC_N + LC_K + 32."""
from ink_open import dev_kw
import json, os, sys, time
import torch
import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
from ink_tt import InklingTT
from ink_prefill import Prefill

GD = os.environ.get("INK_GOLDEN", "/out/golden/bf16")
N, K = int(os.environ.get("LC_N", "8192")), int(os.environ.get("LC_K", "16"))


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


ids = json.load(open(f"{GD}/long_window.json"))["ids"]
a, b = 24, len(ids) - 40                      # header | items | question
mid = ids[a:b]
body = (mid * (N // len(mid) + 2))[:N - a - (len(ids) - b)]
prompt = ids[:a] + body + ids[b:]
assert len(prompt) == N
dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=int(os.environ.get("INK_TRACE_MB", "400")) * 1024 * 1024, **dev_kw())
m = InklingTT(dev)
m.capture()
pf = Prefill(m)
dec = [int(x) for x in os.environ["LC_DEC"].split(",")]   # ink2: decoded tokens of a separate long_ctx run
K = len(dec)
print("LC_REF_ONLY: reference prefill in a fresh process", flush=True)
m.reset()
lg0 = pf(prompt)
lr = pf(dec[:-1], all_logits=True)
ref = [lg0.float().reshape(-1)] + [lr[t].float().reshape(-1) for t in range(K - 1)]
agree = sum(int(int(ref[t].argmax()) == dec[t]) for t in range(K))
first_bad = next((t for t in range(K) if int(ref[t].argmax()) != dec[t]), None)
print(f"LC_REF tokens {[int(r.argmax()) for r in ref]}", flush=True)
print(f"LC_AGREE {agree}/{K} first mismatch {first_bad}", flush=True)
ttnn.close_device(dev)
print("LC_DONE", flush=True)
