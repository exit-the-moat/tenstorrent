"""ink2 prefill gate: NIAH with NI_K (20) needles in ONE prompt of ~NI_N tokens (filler = the long_window golden's
text, tiled). Needles: "Fact {k}: the access code of vault {name} is {5 digits}." at evenly spread depths; the question
asks for every vault's code. Batched prefill of the prompt, greedy decode (traced) up to NI_GEN tokens; score = the
needles whose code appears next to its vault name in the answer (and the plain count of codes anywhere)."""
import json, os, random, re, sys, time
import torch, ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
import ink_w as W
from ink_open import dev_kw, pf_trace_mb
from ink_prefill import Prefill
from transformers import AutoTokenizer
N, K, NG = int(os.environ.get("NI_N", "32768")), int(os.environ.get("NI_K", "20")), int(os.environ.get("NI_GEN", "600"))
tok = AutoTokenizer.from_pretrained(os.environ["INK_MODEL"])
gid = json.load(open("/out/golden/bf16/long_window.json"))["ids"]
filler = tok.decode(gid[24:len(gid) - 40])
rng = random.Random(7)
names = ["Amber", "Basalt", "Cedar", "Dune", "Ember", "Fjord", "Garnet", "Harbor", "Iris", "Juniper", "Kestrel", "Lumen",
         "Maple", "Nimbus", "Onyx", "Pebble", "Quartz", "Raven", "Sierra", "Tundra"][:K]
codes = {n: rng.randint(10000, 99999) for n in names}
ftoks = tok(filler, add_special_tokens=False).input_ids
q = ("Above, the text contains facts about the access codes of 20 vaults. List every vault with its access code, one per "
     "line, as 'Vault: code'.")
budget = N - 200
body = (ftoks * (budget // len(ftoks) + 1))[:budget]
pos = [int((i + 0.5) * len(body) / K) for i in range(K)]
parts, last = [], 0
for i, n in enumerate(names):
    parts += body[last:pos[i]]
    parts += tok(f" Fact {i + 1}: the access code of vault {n} is {codes[n]}. ", add_special_tokens=False).input_ids
    last = pos[i]
parts += body[last:]
text_ids = parts
msgs = [{"role": "user", "content": "<<DOC>>\n\n" + q}]
tmpl = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True, reasoning_effort="none").input_ids
doc = tok("<<DOC>>", add_special_tokens=False).input_ids
j = next(i for i in range(len(tmpl)) if tmpl[i:i + len(doc)] == doc)
ids = tmpl[:j] + text_ids + tmpl[j + len(doc):]
if os.environ.get("NI_ALIGN", "1") == "1":   # prompt but its last token = whole 512-token chunks (the trailing filler shortened):
    ex = (len(ids) - 1) % 512                  # a partial last chunk at 32k hits a CB / L1 clash in today's SDPA path
    text_ids = text_ids[:len(text_ids) - ex]
    ids = tmpl[:j] + text_ids + tmpl[j + len(doc):]
SCHEME = os.environ.get("INK_SCHEME", "1c")
if SCHEME == "1c":
    from ink_tt import InklingTT as M_
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=pf_trace_mb() << 20, **dev_kw())
    close = ttnn.close_device
else:
    from tpopen import open_mesh, close_mesh as close
    from ink_ep import InklingEP as M_
    dev = open_mesh()
m = M_(dev)
m.capture()
ROWS_ = os.environ.get("INK_PF_ROWS", "1") == "1" and SCHEME != "1c"
if os.environ.get("PB_TRACED", "0") == "1":   # the bsfp4 PrefillT (traced), over the row split on the mesh
    import ink_pftrace as PT_
    pf = (PT_.rows_class() if ROWS_ else PT_.PrefillT)(m)
else:
    pf = (__import__("ink_pfrows").PrefillRows if ROWS_ else Prefill)(m)
m.reset()
t0 = time.time()
pf(ids[:-1])
tp = time.time() - t0
g = [int(torch.as_tensor(m.step(ids[-1])).reshape(-1)[:W.VOCAB].argmax())]
t1 = time.time()
while len(g) < NG and g[-1] != W.EOS:
    g.append(int(torch.as_tensor(m.step(g[-1])).reshape(-1)[:W.VOCAB].argmax()))
t2 = time.time()
print(f"NIAH_TIME TTFT {t1 - t0:.1f} s (prefill + first token), decode {(len(g) - 1) / max(t2 - t1, 1e-9):.2f} tok/s over {len(g) - 1} tokens", flush=True)
ans = tok.decode(g, skip_special_tokens=False)
ans_full = ans
ans = ans.split("<|content_text|>")[-1] if "<|content_text|>" in ans else ans
hit = sum(1 for n in names if re.search(rf"{n}\D{{0,40}}{codes[n]}", ans))   # the vault name, then its code (no other digits between)
anyc = sum(1 for n in names if str(codes[n]) in ans)
print(f"NIAH prompt {len(ids)} tokens, prefill {tp:.1f} s ({len(ids) / tp:.0f} tok/s), {len(g)} tokens out", flush=True)
print(f"NIAH answer: {ans[:1200]!r}", flush=True)
print(f"NIAH_RESULT N={len(ids)} scheme={SCHEME}: {hit}/{K} needles (vault + code), {anyc}/{K} codes anywhere", flush=True)
close(dev)
os._exit(0)
