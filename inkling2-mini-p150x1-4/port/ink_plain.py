"""ep5 (27 Nov 2026): Inkling-2-Mini plain decode on the head-to-head prompts, final tree ep5/ink-pf (041e868).

Prompts: code0/1/2_640 (/out/spec/*.pt prompt ids, effort none; = the Qwen comparison prompts) + sky.
Decode path = the counted plain path (INK_CIN=1 INK_PIPE=1, pipelined step_dev(), greedy on the card), prompt fed
token by token, 640 new tokens (sky 64). Timed in two segments: the thinking part (thinking ends at 190 / 209 / 173
tokens, port plan section 15) and the answer part after it. Runs H2H_RUNS times per prompt.
Writes /out/h2h/<tag>_plain.json with tokens, so the spec lossless check can compare against them.
usage (in /w): INK_CIN=1 INK_PIPE=1 [INK_SCHEME=ep INK_TP=N ...] python /w/ink_plain.py <tag>
"""
import json, os, statistics as st, sys, time
sys.path.insert(0, "/w")
os.environ.setdefault("INK_KDIR", "/w/kernels")
import torch, ttnn
import ink_w as W
from tpopen import open_mesh, close_mesh

TAG = sys.argv[1]
RUNS = int(os.environ.get("H2H_RUNS", "3"))
THINKS = {"code0": 190, "code1": 209, "code2": 173, "sky": 0}
SCHEME = os.environ.get("INK_SCHEME", "1c")
if SCHEME == "ep":
    from ink_ep import InklingEP as M
else:
    from ink_tt import InklingTT as M
    from ink_open import dev_kw
if SCHEME == "1c":
    mesh = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=int(os.environ.get("INK_TRACE_MB", "400")) << 20, **dev_kw())
    close_mesh = ttnn.close_device
else:
    mesh = open_mesh()
m = M(mesh)
m.capture()
cases = []
for i in range(3):
    d = torch.load(f"/out/spec/code{i}_640.pt")
    ids = d["ids"].tolist() if hasattr(d["ids"], "tolist") else list(d["ids"])
    cases.append((f"code{i}", ids[:d["n_prompt"]], 640))
cases.append(("sky", torch.load("/out/golden/bf16/sky.pt")["ids"].tolist(), 64))
res = {}
for name, ids, n in cases:
    th = THINKS[name]
    runs = []
    for r in range(RUNS + 1):          # run 0 = warm-up of this prompt length, not counted
        m.reset()
        T = len(ids)
        for t in ids:
            m.step_dev(t)
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for s in range(th):
            m.step_dev(None)
        ttnn.synchronize_device(mesh)
        t1 = time.perf_counter()
        for s in range(n - 1 - th):
            m.step_dev(None)
        ttnn.synchronize_device(mesh)
        t2 = time.perf_counter()
        toks = m.greedy.read(T - 1, T - 1 + n)
        all_tps = (n - 1) / (t2 - t0)
        ans_tps = (n - 1 - th) / (t2 - t1)
        if r:
            runs.append(dict(all_tps=round(all_tps, 2), ans_tps=round(ans_tps, 2), ms_per_token=round((t2 - t0) / (n - 1) * 1e3, 3), toks=toks))
        print(f"H2HI plain {TAG} {name} run {r}{' (warm-up)' if r == 0 else ''}: {all_tps:.2f} tok/s all, {ans_tps:.2f} after thinking, "
              f"{(t2 - t0) / (n - 1) * 1e3:.2f} ms/token, first tokens {toks[:8]}", flush=True)
    same = len({tuple(x["toks"]) for x in runs}) == 1
    res[name] = dict(ids=ids, ref=runs[0]["toks"], runs=runs, identical=same,
                     ans_tps_median=st.median(x["ans_tps"] for x in runs), all_tps_median=st.median(x["all_tps"] for x in runs))
    print(f"H2HI plain {TAG} {name}: after thinking median {res[name]['ans_tps_median']:.2f}, all tokens median "
          f"{res[name]['all_tps_median']:.2f}, runs identical {same}", flush=True)
# compare with spec_run's token-by-token host-argmax references if they exist
ref = os.environ.get("H2H_SREF")
if ref and os.path.exists(ref):
    R = json.load(open(ref))
    for k in ("code0", "code1", "code2"):
        kk = f"{k}_640"
        if kk in R:
            a, b = res[k]["ref"], R[kk]["ref"]
            fd = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
            print(f"H2HI plain {TAG} {k} vs spec_run plain ref: {'IDENTICAL' if fd is None else f'DIFF at token {fd}'} over {min(len(a), len(b))}", flush=True)
meds = [res[k]["ans_tps_median"] for k in ("code0", "code1", "code2")]
print(f"H2HI_SUMMARY plain {TAG}: code after-thinking medians {meds} -> median {st.median(meds):.2f} tok/s; all-token medians "
      f"{[res[k]['all_tps_median'] for k in ('code0', 'code1', 'code2')]}", flush=True)
os.makedirs("/out/h2h", exist_ok=True)
json.dump(res, open(f"/out/h2h/{TAG}_plain.json", "w"))
close_mesh(mesh)
print("H2HI_DONE", flush=True)
os._exit(0)
