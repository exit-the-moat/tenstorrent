"""ink2 S119: the bf16 envelope of the approved prefill gate (Sebastian, 24 Nov). transformers on the CPU in bf16 vs fp32
(checkpoint weights), the same prompt: PCC per DEVICE visit of the hidden state, K / V caches and conv histories (k, v,
attn, mlp), plus the final norm row and the last-token logits. Writes only a small json (no state files).
Gate: device vs the quantized fp32 reference (QREF) >= envelope - 0.01 per visit and quantity.
usage: venv/bin/python cpu_envelope.py PROMPT OUT.json   (PROMPT gsm:<N> | golden:<name>)"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import inkling_ref as R

PROMPT, OUT = sys.argv[1], sys.argv[2]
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


def run(dtype):
    sys.argv = [sys.argv[0], "--dtype", dtype, "--threads", os.environ.get("THREADS", "6"), "--prompts", "x", "--out", "/tmp"]
    args = R.parse()
    torch.set_num_threads(args.threads)
    model, tok, tcfg, _ = R.build(args)
    from transformers import DynamicCache
    cache = DynamicCache(config=tcfg)
    t0 = time.time()
    with torch.no_grad():
        out = model(input_ids=ids, cache=cache, use_cache=True, output_hidden_states=True)
    cache = out.cache if getattr(out, "cache", None) is not None else cache
    st = {"hidden": torch.stack([h[0].float() for h in out.hidden_states]), "logits": out.logits[0, -1].float(), "layers": []}
    for L in cache.layers:
        st["layers"].append({"keys": L.keys.float().clone(), "values": L.values.float().clone(),
                             "conv": {j: t.float().clone() for j, t in L.conv_states.items()}})
    print(f"ENV {dtype}: prefill {time.time() - t0:.0f} s", flush=True)
    del model, out, cache
    return st


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


f32 = run("fp32")
b16 = run("bf16")
# device visit order (layer, pass): layers 0..17 pass 0, 6..17 pass 1 and 2, then 18..23; CPU cache index: pass 0 = layer,
# pass 1 / 2 of 6..17 at 24.. / 36..
vis = [(l, 0) for l in range(18)] + [(l, 1) for l in range(6, 18)] + [(l, 2) for l in range(6, 18)] + [(l, 0) for l in range(18, 24)]
cidx = [l if p == 0 else 24 + 12 * (p - 1) + (l - 6) for l, p in vis]
env = {"prompt": PROMPT, "n": N, "ref": "transformers bf16 vs fp32 on the CPU (checkpoint weights)", "margin": 0.01,
       "hidden": [], "K": [], "V": [], "k": [], "v": [], "attn": [], "mlp": []}
for v in range(48):
    a, b = b16["layers"][cidx[v]], f32["layers"][cidx[v]]
    env["hidden"].append(pcc(b16["hidden"][v + 1], f32["hidden"][v + 1]) if v < 47 else None)   # visit 47: no CPU record
    env["K"].append(pcc(a["keys"], b["keys"]))
    env["V"].append(pcc(a["values"], b["values"]))
    for nm, j in (("k", 0), ("v", 1), ("attn", 2), ("mlp", 3)):
        env[nm].append(pcc(a["conv"][j][..., 1:], b["conv"][j][..., 1:]))   # the 3 history rows x_{n-1..n-3}
env["final"] = pcc(b16["hidden"][48], f32["hidden"][48])
env["logits"] = pcc(b16["logits"], f32["logits"])
json.dump(env, open(OUT, "w"), indent=1)
print("ENV mins: " + ", ".join(f"{k} {min(x for x in env[k] if x is not None):.4f}" for k in ("hidden", "K", "V", "k", "v", "attn", "mlp")) +
      f"; final {env['final']:.4f}, logits {env['logits']:.5f}", flush=True)
print("ENV_DONE", flush=True)
