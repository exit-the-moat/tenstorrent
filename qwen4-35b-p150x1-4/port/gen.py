# flash1: greedy generation with the phase-1 card model; prints the text, TTFT and decode tok/s separately.
import os, sys, time, json
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_card as fc
from tokenizers import Tokenizer

NGEN = int(os.environ.get("NGEN", "48"))
tok = Tokenizer.from_file("/models/qwen38-flash-next/tokenizer.json")
prompts = json.load(open("/w/prompts.json"))
dev = ttnn.open_device(device_id=0, l1_small_size=32768)
m = fc.FlashModel(dev)
print(f"[gen] loaded {m.load_s:.0f}s", flush=True)
EOS_IDS = {248044, 248046}
res = []
for p in prompts:
    m.reset()
    t0 = time.time()
    for t in p["ids"]:
        lg, _, _ = m.step(t)
    ttft = time.time() - t0
    out = [int(lg.argmax())]
    t1 = time.time(); steps = []; hexp = []
    while len(out) < NGEN and out[-1] not in EOS_IDS:
        ts = time.time()
        lg, _, tm = m.step(out[-1])
        steps.append(time.time() - ts); hexp.append(tm["host_exp"])
        out.append(int(lg.argmax()))
    dec = time.time() - t1
    text = tok.decode(out, skip_special_tokens=False)
    r = dict(prompt=p["prompt"], prompt_tokens=len(p["ids"]), ttft_s=round(ttft, 2), gen_tokens=len(out),
             decode_tok_s=round((len(out) - 1) / dec, 3) if dec > 0 else None,
             step_ms_median=round(1e3 * float(np.median(steps)), 1) if steps else None,
             host_experts_ms_median=round(1e3 * float(np.median(hexp)), 1) if hexp else None, text=text)
    res.append(r)
    print(json.dumps(r, ensure_ascii=False), flush=True)
json.dump(res, open(f"/out/gen_{os.environ.get('TAG','p1')}.json", "w"), indent=1, ensure_ascii=False)
np.save(f"/out/expert_stats_{os.environ.get('TAG','p1')}.npy", m.experts.stats)
ttnn.close_device(dev)
print("GEN_DONE", flush=True)
