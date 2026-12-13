# flash1: TP/EP model, golden check (decode token by token vs the CPU BF16 reference) and decode timing.
import os, sys, time, json
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_tp as ft
N = int(os.environ.get("NTOK", "86"))
g = torch.load("/out/ref_c1/golden.pt")[0]; ids = g["ids"][:N].tolist()
counts = np.load("/out/ref_c1/counts.npy")
mc = ft.MeshCtx()
try:
    m = ft.TPModel(mc, sessions=1, max_ctx=int(os.environ.get("CTX", "4096")), kv_fmt=os.environ.get("KVF", "bf16"),
                   counts=counts, slots=int(os.environ["SLOTS"]) if "SLOTS" in os.environ else None)
    m.reset(0)
    kl = []; t1 = []; steps = []
    for t, tok in enumerate(ids):
        ts = time.time(); lg = m.decode(0, tok); steps.append(time.time() - ts)
        lr = torch.log_softmax(g["logits"][t].float(), -1); lq = torch.log_softmax(lg[: lr.shape[0]], -1)
        kl.append((lr.exp() * (lr - lq)).sum().item()); t1.append(int(lq.argmax() == lr.argmax()))
        if t < 3 or t % 20 == 0:
            print(f"[tp] t={t} {steps[-1]*1e3:.0f} ms kl {kl[-1]:.3f}", flush=True)
    out = dict(tokens=N, kl_vs_ref=float(np.mean(kl)), top1_vs_ref=float(np.mean(t1)), step_ms_median=1e3 * float(np.median(steps[5:])),
               hit_rate=float(m.hits[:, 0].sum() / max(1, m.hits.sum())), slots=m.slots, dram_gb=m.total_gb, dense_gb=m.dense_gb,
               tm={k: round(v / N * 1e3, 1) for k, v in m.tm.items()})
    print(json.dumps(out), flush=True)
    json.dump(out, open("/out/tp_golden.json", "w"), indent=1)
finally:
    mc.close()
print("TP_DONE", flush=True)
