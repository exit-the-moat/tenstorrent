"""ink2 prefill goal: prefix-cache gate + TTFT. Prompt = A (PC_A tokens, the long_window golden's items tiled) + B
(PC_B tokens of a follow-up turn). Cold: prefill A+B but its last token, then greedy plain decode PC_G tokens. Cached:
prefill A, save, prefill a different prompt (cache pollution), restore A, prefill B but its last token, greedy decode.
Gate: the PC_G tokens equal. TTFT = time to the first generated token (cold: the whole prompt; hit: restore + B)."""
import json, os, sys, time
import torch, ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
import ink_w as W
from ink_open import dev_kw, pf_trace_mb
from ink_prefill import Prefill
from ink_pcache import PrefixCache
from ink_tt import InklingTT
dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=pf_trace_mb() << 20, **dev_kw())
m = InklingTT(dev)
m.reset()
pc = PrefixCache(m, 1)   # before the capture
m.capture()
pf = Prefill(m)
ids = json.load(open("/out/golden/bf16/long_window.json"))["ids"]
mid = ids[24:len(ids) - 40]
NA, NB, NG = int(os.environ.get("PC_A", "8192")), int(os.environ.get("PC_B", "1024")), int(os.environ.get("PC_G", "32"))
A = ids[:24] + (mid * (NA // len(mid) + 2))[:NA - 24]
B = (mid[101:] + mid * (NB // len(mid) + 2))[:NB - 40] + ids[len(ids) - 40:]
P = A + B


def gen(first):
    t0 = time.perf_counter()
    g = [int(torch.as_tensor(m.step(first)).reshape(-1)[:W.VOCAB].argmax())]
    t1 = time.perf_counter() - t0
    while len(g) < NG:
        g.append(int(torch.as_tensor(m.step(g[-1])).reshape(-1)[:W.VOCAB].argmax()))
    return g, t1


m.reset()
t0 = time.perf_counter()
pf(P[:-1])
g_cold, tf = gen(P[-1])
ttft_cold = time.perf_counter() - t0 - sum([0])
print(f"PC cold: {len(P)} tokens, prefill + first token {ttft_cold:.2f} s (TTFT); tokens {g_cold[:8]}", flush=True)
m.reset()
pf(A)
pc.save(A)
m.recapture()   # entries were allocated before the capture; recapture anyway (program cache grew)
m.reset()
pf(list(range(2000, 2000 + 2048)))   # another prompt in between (the cache must not depend on the live state)
m.reset()
t0 = time.perf_counter()
i = pc.lookup(P[:-1])
n = pc.restore(i)
t_rest = time.perf_counter() - t0
pf(P[n:-1])
g_hit, _ = gen(P[-1])
ttft_hit = time.perf_counter() - t0
same = g_hit == g_cold
print(f"PC hit: prefix {n} restored in {t_rest * 1e3:.1f} ms, suffix {len(P) - 1 - n} prefilled; TTFT {ttft_hit:.2f} s; "
      f"tokens {'IDENTICAL' if same else 'DIFF at ' + str(next(j for j, (a, b) in enumerate(zip(g_hit, g_cold)) if a != b))} "
      f"({NG} greedy tokens)", flush=True)
print(f"PC_RESULT A={NA} B={NB}: cold TTFT {ttft_cold:.2f} s, hit TTFT {ttft_hit:.2f} s, {'OK' if same else 'BAD'}", flush=True)
ttnn.close_device(dev)
os._exit(0)
