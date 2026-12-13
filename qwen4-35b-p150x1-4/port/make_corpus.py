# flash1: chat-formatted corpus for routing traces (prompt + an assistant answer written by Qwen 3.8 27B in Ep2 runs).
import json, glob, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/models/qwen38-flash-next")
MAXT = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
out = []

def add(name, prompt, answer):
    msgs = [{"role": "user", "content": prompt}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pid = tok(p, add_special_tokens=False)["input_ids"]
    aid = tok(answer, add_special_tokens=False)["input_ids"]
    ids = (pid + aid)[:MAXT]
    out.append(dict(name=name, ids=ids, answer_start=len(pid)))

# short smoke sequence first (golden)
add("golden_hashmap", "Explain in plain words what a hash map is and when it is slower than a list.",
    "A hash map stores values under keys. It turns each key into a number")
seen = {}
for f in sorted(glob.glob("/w/src/check/*.json")):
    try: d = json.load(open(f))
    except Exception: continue
    if isinstance(d, list):
        for r in d:
            if isinstance(r, dict) and "prompt" in r and "text" in r and len(r["text"]) > len(seen.get(r["prompt"], "")):
                seen[r["prompt"]] = r["text"]
for i, (p, t) in enumerate(seen.items()):
    add(f"check{i}", p, t)
for r in json.load(open("/w/src/jf_wy_o1_h0.json")):
    a = r.get("A", "").replace("[cut at the 1536-token cap]\n", "")
    if len(a) > 500:
        add(r["id"], r["prompt"], a)
n = 0
for line in open("/w/src/gsm_answers.jsonl"):
    r = json.loads(line)
    if r.get("text") and n < 6:
        add(f"gsm{r['idx']}", r.get("question", "Solve the math word problem step by step."), r["text"]); n += 1
json.dump(out, open(sys.argv[1], "w"))
print(len(out), "seqs", sum(len(o["ids"]) for o in out), "tokens", [len(o["ids"]) for o in out])
