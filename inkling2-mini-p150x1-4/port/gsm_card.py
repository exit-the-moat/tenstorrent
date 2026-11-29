from ink_open import dev_kw
import os
"""ink2: GSM8K on the card (greedy, effort "none"), first N of gsm8k60.jsonl (the Episode 1/2 question set) (Ep1/Ep2 prompt).

usage: python model/gsm_card.py <ids json> <max_new> [tag]   -> /out/gsm_<tag>.jsonl + GSM_SCORE line
Prefill is sequential through the traced decode step (M1); generation stops at EOS (200006).
"""
import json, os, re, sys, time
import torch
import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ink_w as W
from ink_tt import InklingTT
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
    SCHEME = os.environ.get("INK_SCHEME", "1c")   # ink2 pf: 1 card or the EP mesh (open_mesh, InklingEP)
    if SCHEME == "1c":
        dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=int(os.environ.get("INK_TRACE_MB", "400")) * 1024 * 1024, **dev_kw())
        m = InklingTT(dev)
        close = ttnn.close_device
    else:
        from tpopen import open_mesh, close_mesh as close
        from ink_ep import InklingEP
        dev = open_mesh()
        m = InklingEP(dev)
    m.capture()
    pf = None
    if os.environ.get("INK_PF", "0") == "1":   # M3: batched prefill of the prompt (the row split on the mesh)
        from ink_prefill import Prefill
        ROWS_ = os.environ.get("INK_PF_ROWS", "1") == "1" and SCHEME != "1c"
        if os.environ.get("PB_TRACED", "0") == "1":   # the counted traced prefill (PrefillT / PrefillRowsT)
            import ink_pftrace as PT_
            pf = (PT_.rows_class() if ROWS_ else PT_.PrefillT)(m)
        else:
            pf = (__import__("ink_pfrows").PrefillRows if ROWS_ else Prefill)(m)
    ok = 0
    out = open(f"/out/gsm_{tag}.jsonl", "w")
    tot_tok, tot_t = 0, 0.0
    for q in qs:
        m.reset()
        t0 = time.time()
        if pf is not None:
            logits = pf(q["ids"])
        else:
            for t in q["ids"]:
                logits = m.step(t)
        tp = time.time() - t0
        gen = []
        t1 = time.time()
        nxt = int(torch.as_tensor(logits).reshape(-1)[:W.VOCAB].argmax())
        while len(gen) < max_new:
            gen.append(nxt)
            if nxt == W.EOS:
                break
            logits = m.step(nxt)
            nxt = int(torch.as_tensor(logits).reshape(-1)[:W.VOCAB].argmax())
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
    close(dev)


if __name__ == "__main__":
    main()
