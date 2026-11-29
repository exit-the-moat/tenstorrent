"""ep5 (27 Nov 2026): Inkling-2-Mini time to first token on the head-to-head prompts, final tree ep5/ink-pf.
Same path as a resident server: m.capture(), then the traced prefill
(PrefillT on 1 card, rows_class on the mesh), first token = argmax of the prefill logits. One warm-up per prompt,
then H2H_RUNS timed calls. Also a long-context probe: H2H_LONG=32768,131072 random-id prompts (TTFT only).
usage (in /w): INK_PF_PFG=1 INK_PF_CHUNK=2048 PB_TRACED=1 INK_DEVARGMAX=0 [mesh env] python /w/ink_ttft.py <tag>
"""
import json, os, statistics as st, sys, time
sys.path.insert(0, "/w")
os.environ.setdefault("INK_KDIR", "/w/kernels")
import torch, ttnn
import ink_w as W

TAG = sys.argv[1]
RUNS = int(os.environ.get("H2H_RUNS", "3"))
SCHEME = os.environ.get("INK_SCHEME", "1c")
if SCHEME == "1c":
    from ink_open import dev_kw
    from ink_tt import InklingTT
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=int(os.environ.get("INK_TRACE_MB", "400")) << 20, **dev_kw())
    m = InklingTT(dev)
else:
    from tpopen import open_mesh
    from ink_ep import InklingEP
    dev = open_mesh(); m = InklingEP(dev)
m.capture()
import ink_pftrace as PT_
pf = (PT_.rows_class() if SCHEME != "1c" else PT_.PrefillT)(m)
cases = []
for i in range(3):
    d = torch.load(f"/out/spec/code{i}_640.pt")
    ids = d["ids"].tolist() if hasattr(d["ids"], "tolist") else list(d["ids"])
    cases.append((f"code{i}", ids[:d["n_prompt"]]))
cases.append(("sky", torch.load("/out/golden/bf16/sky.pt")["ids"].tolist()))
torch.manual_seed(0)
for L in [int(x) for x in os.environ.get("H2H_LONG", "").split(",") if x]:
    cases.append((f"rand{L}", torch.randint(1000, 150000, (L,)).tolist()))
res = {}
for name, ids in cases:
    ts, firsts = [], []
    nrun = RUNS if not name.startswith("rand") else 1
    for r in range(nrun + (0 if name.startswith("rand") else 1)):
        m.reset()
        t0 = time.perf_counter()
        lg = pf(ids)
        tok = int(torch.as_tensor(lg).reshape(-1)[:W.VOCAB].float().argmax())
        dt = time.perf_counter() - t0
        if r or name.startswith("rand"):
            ts.append(dt); firsts.append(tok)
        print(f"H2HT {TAG} {name} ({len(ids)} tokens) run {r}: TTFT {dt:.3f} s, first token {tok}", flush=True)
    res[name] = dict(n_prompt=len(ids), ttft=ts, ttft_median=st.median(ts), first=firsts)
    print(f"H2HT {TAG} {name}: {len(ids)} prompt tokens, TTFT median {st.median(ts):.3f} s", flush=True)
os.makedirs("/out/h2h", exist_ok=True)
json.dump(res, open(f"/out/h2h/{TAG}_ttft.json", "w"))
print(f"H2HT_SUMMARY {TAG}: " + ", ".join(f"{k} {v['ttft_median']:.3f} s" for k, v in res.items()), flush=True)
print("H2HT_DONE", flush=True)
os._exit(0)
