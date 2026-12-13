# flash1: traced TP/EP decode: golden check (86 tokens vs CPU BF16) + greedy generation timing on the bench prompts.
import os, sys, time, json
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_tp as ft
from flash_tp_dec import TPDecoder

g = torch.load("/out/ref_c1/golden.pt")[0]; ids = g["ids"].tolist()
counts = np.load("/out/ref_c1/counts.npy")
mc = ft.MeshCtx(trace_mb=int(os.environ.get("TRACE_MB", "768")))
rep = dict()
try:
    m = ft.TPModel(mc, sessions=int(os.environ.get("SESS", "1")), max_ctx=int(os.environ.get("CTX", "4096")),
                   kv_fmt=os.environ.get("KVF", "bf16"), counts=counts,
                   slots=int(os.environ["SLOTS"]) if "SLOTS" in os.environ else None)
    dec = TPDecoder(m)
    m.reset(0)
    kl, t1, steps = [], [], []
    for t, tok in enumerate(ids):
        ts = time.time(); lg = dec.step(0, tok); steps.append(time.time() - ts)
        lr = torch.log_softmax(g["logits"][t].float(), -1); lq = torch.log_softmax(lg[: lr.shape[0]], -1)
        kl.append((lr.exp() * (lr - lq)).sum().item()); t1.append(int(lq.argmax() == lr.argmax()))
    rep["golden"] = dict(kl_vs_ref=float(np.mean(kl)), top1_vs_ref=float(np.mean(t1)), step_ms_median=1e3 * float(np.median(steps[5:])))
    print("[tpd] golden", rep["golden"], flush=True)
    dec.tm = {}
    from tokenizers import Tokenizer
    tokz = Tokenizer.from_file("/models/qwen38-flash-next/tokenizer.json")
    runs = []
    for q in json.load(open("/w/prompts_bench.json")):
        m.reset(0)
        t0 = time.time()
        for tok in q["ids"]:
            lg = dec.step(0, tok)
        ttft = time.time() - t0
        out = [int(lg.argmax())]; st = []
        t1_ = time.time()
        while len(out) < int(os.environ.get("NGEN", "128")) and out[-1] not in (248044, 248046):
            ts = time.time(); lg = dec.step(0, out[-1]); st.append(time.time() - ts); out.append(int(lg.argmax()))
        dt = time.time() - t1_
        r = dict(prompt=q["prompt"], ttft_s=round(ttft, 2), gen=len(out), decode_tok_s=round((len(out) - 1) / dt, 2),
                 step_ms_median=round(1e3 * float(np.median(st)), 1), text=tokz.decode(out))
        runs.append(r); print(json.dumps(r, ensure_ascii=False)[:400], flush=True)
    rep["runs"] = runs
    ntok = sum(r["gen"] + 30 for r in runs)
    rep["host_ms_per_token"] = {k: round(1e3 * v / ntok, 2) for k, v in dec.tm.items()}
    rep["hit_rate"] = float(m.hits[:, 0].sum() / max(1, m.hits.sum()))
    rep["slots"], rep["dram_gb"], rep["dense_gb"] = m.slots, m.total_gb, m.dense_gb
    print("[tpd] tm", rep["host_ms_per_token"], "hit", rep["hit_rate"], flush=True)
    json.dump(rep, open(f"/out/tp_dec_{os.environ.get('TAG', 'v1')}.json", "w"), indent=1, ensure_ascii=False)
finally:
    mc.close()
print("TPD_DONE", flush=True)
