import os
"""ink2: GSM8K on the 1 x N mesh (TP, devices 0+3) (greedy, effort "none"), first N of gsm8k60.jsonl (the Episode 1/2 question set) (Ep1/Ep2 prompt).

usage: python model-tp2/gsm_card_tp.py <ids json> <max_new> [tag]   -> /out/gsm_<tag>.jsonl + GSM_SCORE line
Prefill is sequential through the traced decode step (M1); generation stops at EOS (200006).
"""
import json, os, re, sys, time
import torch
import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
import ink_w as W
from ink_ep import InklingEP as InklingTP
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
            logits = m.step(t)
        tp = time.time() - t0
        gen = []
        t1 = time.time()
        nxt = int(logits.argmax())
        while len(gen) < max_new:
            gen.append(nxt)
            if nxt == W.EOS:
                break
            logits = m.step(nxt)
            nxt = int(logits.argmax())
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
    close_mesh(dev)


if __name__ == "__main__":
    main()
