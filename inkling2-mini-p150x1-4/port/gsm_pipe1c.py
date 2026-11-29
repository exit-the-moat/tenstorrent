from ink_open import dev_kw
import os
"""ink2: pipelined GSM8K (INK_PIPE=1 INK_CIN=1; INK_SCHEME=ep|tp). ink2: GSM8K on the 1 x N mesh (TP, devices 0+3) (greedy, effort "none"), first N of gsm8k60.jsonl (the Episode 1/2 question set) (Ep1/Ep2 prompt).

usage: python model-tp2/gsm_card_tp.py <ids json> <max_new> [tag]   -> /out/gsm_<tag>.jsonl + GSM_SCORE line
Prefill is sequential through the traced decode step (M1); generation stops at EOS (200006).
"""
import json, os, re, sys, time
import torch
import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
import ink_w as W
from ink_ep import InklingEP
from ink_tp import InklingTP as _TP
from ink_tt import InklingTT
InklingTP = {"ep": InklingEP, "tp": _TP, "1c": InklingTT}[os.environ.get("INK_SCHEME", "ep")]
from tpopen import open_mesh, close_mesh
from tokenizers import Tokenizer

src = sys.argv[1]
max_new = int(sys.argv[2])
tag = sys.argv[3] if len(sys.argv) > 3 else "card"
tok = Tokenizer.from_file(f"{W.MD}/tokenizer.json")


def last_number(s):
    m = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", s) or re.findall(r"(-?[\d,]*\.?\d+)", s)
    return m[-1].replace(",", "").rstrip(".") if m else None


def main():
    qs = json.load(open(src))
    if os.environ.get("INK_SCHEME") == "1c":
        dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=400 * 1024 * 1024, **dev_kw())
    else:
        dev = open_mesh()
    m = InklingTP(dev)
    m.capture()
    ok = 0
    out = open(f"/out/gsm_{tag}.jsonl", "w")
    tot_tok, tot_t = 0, 0.0
    for q in qs:
        m.reset()
        t0 = time.time()
        for t in q["ids"]:
            m.step_dev(t)
        ttnn.synchronize_device(dev)
        tp = time.time() - t0
        P = len(q["ids"])
        gen = []
        t1 = time.time()
        K = int(os.environ.get("INK_PIPE_K", "16"))     # greedy steps enqueued between history reads (EOS seen up to K-1 steps late)
        while len(gen) < max_new:
            for _ in range(K):
                m.step_dev(None)
            got = m.greedy.read(P - 1 + len(gen), P - 1 + len(gen) + K)
            stop = False
            for t in got:
                gen.append(t)
                if t == W.EOS or len(gen) >= max_new:
                    stop = True
                    break
            if stop:
                break
        td = time.time() - t1
        tot_tok += len(gen); tot_t += td
        text = tok.decode(gen, skip_special_tokens=False)
        ans_text = text.split("<|content_text|>")[-1] if "<|content_text|>" in text else text
        pred = last_number(ans_text)
        try:
            good = pred is not None and abs(float(pred) - float(q["answer"].replace(",", ""))) < 1e-6
        except ValueError:
            good = False
        ok += int(good)
        out.write(json.dumps({"name": q["name"], "answer": q["answer"], "pred": pred, "ok": good, "n_gen": len(gen),
                              "eos": gen[-1] == W.EOS, "prefill_s": round(tp, 1), "decode_s": round(td, 1), "text": text}) + "\n")
        out.flush()
        print(f"{q['name']}: {'OK ' if good else 'BAD'} pred {pred} gold {q['answer']}  {len(gen)} tok {td:.0f}s  prefill {len(q['ids'])} tok {tp:.0f}s", flush=True)
    print(f"GSM_SCORE {ok}/{len(qs)}  decode {tot_tok/tot_t:.2f} tok/s", flush=True)
    (ttnn.close_device if os.environ.get("INK_SCHEME") == "1c" else close_mesh)(dev)


if __name__ == "__main__":
    main()
