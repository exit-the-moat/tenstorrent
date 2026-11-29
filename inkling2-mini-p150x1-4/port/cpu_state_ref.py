"""ink2 S115: fp32 CPU reference STATE after a cached prefill of the GSM60 text (to N tokens), for the per-visit gate:
hidden state after every visit (49), and every cache layer's tensors (keys, values, conv states), as stored by the
transformers DynamicCache. usage: venv/bin/python cpu_state_ref.py PROMPT OUT.pt
PROMPT: gsm:<N> (GSM60 text cut to N tokens) or golden:<name> (the ids of /out/golden/bf16/<name>.pt).
QREF=<dir> (S117): the quantized reference, the port's BF8 weights (qref_export.py) instead of the checkpoint's for the
attention projections, the global k / v weight_proj, the BF8 expert layers and the head; fp32 math."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import inkling_ref as R

PROMPT, OUT = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], "--dtype", os.environ.get("DTYPE", "fp32"), "--threads", os.environ.get("THREADS", "6"), "--prompts", "x", "--out", "/tmp"]
args = R.parse()
torch.set_num_threads(args.threads)
model, tok, tcfg, nload = R.build(args)
print(f"BUILD_OK {nload}", flush=True)
QREF = os.environ.get("QREF")
if QREF:
    params = dict(model.named_parameters())
    nset = 0
    for fn in sorted(os.listdir(QREF)):
        d = torch.load(os.path.join(QREF, fn))
        if fn.startswith("exp_l"):
            l = int(fn[5:-3])
            ex = model.model.layers[l].mlp.experts
            gu, dn = d["gu"], d["dn"]
            ex.weights = (lambda idx, gu=gu, dn=dn: (gu[list(idx)].float(), dn[list(idx)].float()))
            nset += 1
            continue
        for k, t in d.items():
            n = R.map_key(k)
            P = params[n]
            if n == "lm_head.weight":
                t = t[:P.shape[0]]
            assert tuple(t.shape) == tuple(P.shape), (k, n, t.shape, P.shape)
            P.data = t.float().contiguous()
            nset += 1
    print(f"QREF {QREF}: {nset} tensors / expert layers replaced", flush=True)
kind, arg = PROMPT.split(":")
if kind == "gsm":
    qs = json.load(open("/out/gsm60_ids.json"))
    ids = []
    while len(ids) < int(arg):
        for q in qs:
            ids += q["ids"]
    ids = torch.tensor([ids[:int(arg)]])
else:
    ids = torch.as_tensor(torch.load(f"/out/golden/bf16/{arg}.pt", weights_only=False)["ids"]).reshape(1, -1)
N = ids.shape[1]
print(f"PROMPT {PROMPT}: {N} tokens", flush=True)
from transformers import DynamicCache
cache = DynamicCache(config=tcfg)
t0 = time.time()
with torch.no_grad():
    out = model(input_ids=ids, cache=cache, use_cache=True, output_hidden_states=True)
print(f"PREFILL {time.time() - t0:.1f} s", flush=True)
lt = out.logits[0, -1].float().topk(5)
print("CPU top-5", [(int(i), round(float(v), 3)) for v, i in zip(lt.values, lt.indices)], flush=True)
if OUT == "none":   # S118: print only (no state file)
    print("CPUREF_DONE", flush=True)
    sys.exit(0)
cache = out.cache if getattr(out, "cache", None) is not None else cache
layers = []
for i, L in enumerate(cache.layers):
    d = {"cls": type(L).__name__}
    for k in ("keys", "values"):
        v = getattr(L, k, None)
        if isinstance(v, torch.Tensor):
            d[k] = v.float().clone()
    cs = getattr(L, "conv_states", None)
    if isinstance(cs, dict):
        d["conv"] = {j: (t.float().clone() if isinstance(t, torch.Tensor) else None) for j, t in cs.items()}
    layers.append(d)
    if i < 3 or i == len(cache.layers) - 1:
        print(i, d["cls"], {k: (tuple(v.shape) if isinstance(v, torch.Tensor) else {j: None if t is None else tuple(t.shape) for j, t in v.items()}) for k, v in d.items() if k != "cls"}, flush=True)
hs = torch.stack([h[0].float() for h in out.hidden_states])
if os.environ.get("GOLDEN"):   # S117: also the golden format of pf_gate.py (ids, hidden_states, logits of all positions)
    torch.save({"ids": ids[0], "hidden_states": hs, "logits": out.logits[0].bfloat16(), "ref": "fp32 math, port weights" if QREF else "fp32"},
               os.environ["GOLDEN"])
    print(f"GOLDEN {os.environ['GOLDEN']}", flush=True)
torch.save({"ids": ids[0], "hidden": hs, "layers": layers, "logits": out.logits[0, -1].float()}, OUT)
print(f"layers {len(layers)}, hidden {tuple(hs.shape)}", flush=True)
print("CPUREF_DONE", flush=True)
