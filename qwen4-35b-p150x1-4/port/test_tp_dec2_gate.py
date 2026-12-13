# flash1: dev gate for M=2 batched decode (TPDecoder2).
# 1) drift check on pair (2,4): single vs batched logits per step for both rows (KL, top-2 gap at the first diff)
# 2) golden KL / top-1, both rows teacher-forced on the golden sequence (vs CPU BF16 reference)
# 3) 10 GSM8K run batched (5 pairs, greedy, max 1024 tokens) -> answers + simple last-number score
# Writes /out/tp_dec2_gate.json.
import os, sys, time, json, re
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_tp as ft
from flash_tp_prefill import TPPrefill
from flash_tp_dec import TPDecoder
from flash_tp_dec2 import TPDecoder2
from tokenizers import Tokenizer

tokz = Tokenizer.from_file("/models/qwen38-flash-next/tokenizer.json")
C = 128
STOP = (248044, 248046)
counts = np.load("/out/ref_c1/counts.npy")
mc = ft.MeshCtx(trace_mb=1024)
rep = {}
PARTS = os.environ.get("PARTS", "1,2,3").split(",")


def kl(a, b):   # KL(a || b) from raw logits
    la, lb = torch.log_softmax(a.float(), -1), torch.log_softmax(b.float(), -1)
    return float((la.exp() * (la - lb)).sum())


try:
    m = ft.TPModel(mc, sessions=2, max_ctx=4096, kv_fmt="bf16", chunk=C, counts=counts)
    pf, d1, d2 = TPPrefill(m), TPDecoder(m), TPDecoder2(m)

    def prefill(s, ids):
        m.reset(s); lg = None
        for st in range(0, len(ids), C):
            ch = ids[st:st + C]
            lg = pf.prefill(s, st, ch + [0] * (C - len(ch)), len(ch))
        return lg

    if "1" in PARTS:
        P = json.load(open("/w/prompts_bench.json"))
        a, b = 2, 4
        NG = 96
        single = []
        for s, qi in enumerate((a, b)):
            lg = prefill(s, P[qi]["ids"]); o = [int(lg.argmax())]; lgs = [lg]
            for _ in range(NG - 1):
                lg = d1.step(s, o[-1]); lgs.append(lg); o.append(int(lg.argmax()))
            single.append((o, lgs))
        firsts = []
        for s, qi in enumerate((a, b)):
            firsts.append(int(prefill(s, P[qi]["ids"]).argmax()))
        d2.gather_states()
        outs = [[f] for f in firsts]; blg = [[], []]
        for _ in range(NG - 1):
            lg = d2.step([outs[0][-1], outs[1][-1]])
            for r in range(2):
                blg[r].append(lg[r]); outs[r].append(int(lg[r].argmax()))
        drift = []
        for r in range(2):
            so, sl = single[r]
            fd = next((i for i, (p, q) in enumerate(zip(outs[r], so)) if p != q), None)
            n = (fd if fd is not None else NG) - 1          # batched step i predicts token i+1; compare while inputs agree
            kls = [kl(sl[i + 1], blg[r][i]) for i in range(n)]
            d = dict(row=r, same=sum(int(p == q) for p, q in zip(outs[r], so)), first_diff=fd,
                     kl_mean=float(np.mean(kls)) if kls else None, kl_max=float(np.max(kls)) if kls else None)
            if fd is not None:
                x, y = sl[fd], blg[r][fd - 1]
                t2s, t2b = torch.topk(x, 2), torch.topk(y, 2)
                d.update(single_top2=[int(i) for i in t2s.indices], single_gap=float(t2s.values[0] - t2s.values[1]),
                         batched_top2=[int(i) for i in t2b.indices], batched_gap=float(t2b.values[0] - t2b.values[1]),
                         kl_at_diff=kl(x, y))
            drift.append(d)
        rep["drift"] = drift
        print("[gate] drift", json.dumps(drift), flush=True)

    if "2" in PARTS:
        g = torch.load("/out/ref_c1/golden.pt")[0]; ids = g["ids"].tolist(); NP = 64
        firsts = [prefill(s, ids[:NP]) for s in range(2)]
        d2.gather_states()
        res = [[], []]

        def cmp(r, t, lg):
            lr = torch.log_softmax(g["logits"][t].float(), -1); lq = torch.log_softmax(lg[: lr.shape[0]].float(), -1)
            res[r].append(((lr.exp() * (lr - lq)).sum().item(), int(lq.argmax() == lr.argmax())))
        for r in range(2):
            cmp(r, NP - 1, firsts[r])
        for t in range(NP, len(ids)):
            lg = d2.step([ids[t], ids[t]])
            for r in range(2):
                cmp(r, t, lg[r])
        rep["golden"] = [dict(row=r, kl_decode_mean=float(np.mean([x[0] for x in res[r][1:]])),
                              top1=float(np.mean([x[1] for x in res[r]])), n=len(res[r])) for r in range(2)]
        print("[gate] golden", json.dumps(rep["golden"]), flush=True)

    if "3" in PARTS:
        Q = json.load(open("/w/prompts_gsm60.json"))[:10]
        runs = []
        for i in range(0, 10, 2):
            pair = Q[i:i + 2]
            firsts = [int(prefill(s, q["ids"]).argmax()) for s, q in enumerate(pair)]
            d2.gather_states()
            outs = [[f] for f in firsts]; t0 = time.time(); steps = 0
            while any(len(o) < 1024 and o[-1] not in STOP for o in outs):
                lg = d2.step([outs[0][-1], outs[1][-1]]); steps += 1
                for r in range(2):
                    if len(outs[r]) < 1024 and outs[r][-1] not in STOP:
                        outs[r].append(int(lg[r].argmax()))
            dt = time.time() - t0
            for r, q in enumerate(pair):
                text = tokz.decode(outs[r], skip_special_tokens=False)
                nums = re.findall(r"-?\d[\d,]*\.?\d*", text.split("</think>")[-1].replace("$", ""))
                got = nums[-1].replace(",", "").rstrip(".") if nums else None
                ok = got is not None and abs(float(got) - float(str(q["ref"]).replace(",", ""))) < 1e-6
                runs.append(dict(idx=q["idx"], ref=q["ref"], got=got, ok=bool(ok), gen_tokens=len(outs[r]), text=text))
            print(f"[gate] gsm pair {i//2}: {[x['ok'] for x in runs[-2:]]} {steps} steps {2*steps/dt:.2f} tok/s aggregate", flush=True)
        rep["gsm10"] = dict(correct=sum(x["ok"] for x in runs), runs=runs)
        print("[gate] gsm10", rep["gsm10"]["correct"], "/ 10", flush=True)
    rep["tm_ms_total"] = {k: round(1e3 * v, 1) for k, v in d2.tm.items()}
    rep["d2_steps_tm_keys"] = list(d2.tm)
    print("[gate] tm total ms", rep["tm_ms_total"], flush=True)
    json.dump(rep, open(f"/out/tp_dec2_gate{os.environ.get('TAG', '')}.json", "w"), indent=1, ensure_ascii=False)
finally:
    mc.close()
print("GATE_DONE", flush=True)
