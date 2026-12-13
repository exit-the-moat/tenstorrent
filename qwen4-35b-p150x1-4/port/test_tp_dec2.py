# flash1: two sessions decoded together (M = 2) vs one at a time: same greedy text, and tok/s per session / aggregate.
import os, sys, time, json
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_tp as ft
from flash_tp_prefill import TPPrefill
from flash_tp_dec import TPDecoder
from flash_tp_dec2 import TPDecoder2
from tokenizers import Tokenizer

tokz = Tokenizer.from_file("/models/qwen38-flash-next/tokenizer.json")
P = json.load(open("/w/prompts_bench.json"))
pairs = [tuple(int(x) for x in q.split(",")) for q in os.environ.get("PAIR", "0,1").split(";")]
NGEN, C = int(os.environ.get("NGEN", "96")), 128
counts = np.load("/out/ref_c1/counts.npy")
mc = ft.MeshCtx(trace_mb=1024)
rep = dict(runs=[])
try:
    m = ft.TPModel(mc, sessions=2, max_ctx=int(os.environ.get("CTX", "4096")), kv_fmt=os.environ.get("KVF", "bf16"), chunk=C, counts=counts)
    pf, d1, d2 = TPPrefill(m), TPDecoder(m), TPDecoder2(m)
    for a, b in pairs:
        ref = []
        for s, qi in enumerate((a, b)):   # reference: one session at a time with the gated TPDecoder
            m.reset(s)
            ids = P[qi]["ids"]
            lg = pf.prefill(s, 0, ids + [0] * (C - len(ids)), len(ids))
            o = [int(lg.argmax())]
            t1 = time.time()
            for _ in range(NGEN - 1):
                o.append(int(d1.step(s, o[-1]).argmax()))
            ref.append((o, round((NGEN - 1) / (time.time() - t1), 2)))
        firsts = []
        for s, qi in enumerate((a, b)):
            m.reset(s)
            ids = P[qi]["ids"]
            lg = pf.prefill(s, 0, ids + [0] * (C - len(ids)), len(ids))
            firsts.append(int(lg.argmax()))
        d2.gather_states()
        outs = [[f] for f in firsts]
        steps = []
        t0 = time.time()
        for _ in range(NGEN - 1):
            ts = time.time()
            lg = d2.step([outs[0][-1], outs[1][-1]])
            steps.append(time.time() - ts)
            for r in range(2):
                outs[r].append(int(lg[r].argmax()))
        dt = time.time() - t0
        r = dict(prompts=[P[a]["prompt"], P[b]["prompt"]], step_ms_median=round(1e3 * float(np.median(steps[3:])), 1),
                 tok_s_per_session=round((NGEN - 1) / dt, 2), tok_s_aggregate=round(2 * (NGEN - 1) / dt, 2),
                 text=[tokz.decode(o) for o in outs],
                 single_tok_s=[x[1] for x in ref],
                 same_tokens=[sum(int(p == q) for p, q in zip(o, x[0])) for o, x in zip(outs, ref)],
                 first_diff=[next((i for i, (p, q) in enumerate(zip(o, x[0])) if p != q), None) for o, x in zip(outs, ref)])
        rep["runs"].append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "text"}), flush=True)
    rep["tm_per_step_ms"] = {k: round(1e3 * v / max(1, len(pairs) * (NGEN - 1)), 2) for k, v in d2.tm.items()}
    print("[d2] tm", rep["tm_per_step_ms"], flush=True)
    json.dump(rep, open(f"/out/tp_dec2_{pairs[0][0]}{pairs[0][1]}.json", "w"), indent=1, ensure_ascii=False)
finally:
    mc.close()
print("D2_DONE", flush=True)
