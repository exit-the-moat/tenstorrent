# flash1: one pipeline stage on one card, checked against the CPU BF16 reference (golden seq 0). A stage that
# starts at L0 > 0 is fed the reference hyper state after layer L0-1, so each card can be validated on its own.
import os, sys, time, json
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_stage as fs

L0, L1 = int(os.environ.get("L0", "0")), int(os.environ.get("L1", "48"))
SLOTS = int(os.environ.get("SLOTS", "0")); N = int(os.environ.get("NTOK", "86"))
g = torch.load("/out/ref_c1/golden.pt")[0]
counts = np.load("/out/ref_c1/counts.npy")
ids = g["ids"][:N].tolist()
dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=int(os.environ.get("TRACE_MB", "0")) << 20)
SEG = os.environ.get("SEG", "0") == "1"
place = fs.static_placement(counts, L0, L1, SLOTS) if SLOTS else None
st = fs.Stage(dev, L0, L1, placement=place)
nl = L1 - L0
pcc = np.zeros(nl); rel = np.zeros(nl); steps = []; cpu = []; rd = []; ncpu = []
top1 = 0; kl = 0.0
for t, tok in enumerate(ids):
    hin = None if L0 == 0 else g["hidden"][L0 - 1, t].to(torch.bfloat16)
    ts = time.time()
    if SEG:
        out, per, tm = st.step_seg(token=tok, h_host=hin)
        per = [None] * (nl - 1) + [out.float() if L1 < 48 else None]
    else:
        out, per, tm = st.step(token=tok, h_host=hin, collect=True)
    steps.append(time.time() - ts); cpu.append(tm["cpu_exp"]); rd.append(tm["read"]); ncpu.append(tm["ncpu"])
    for j in range(nl):
        a = per[j]
        if a is None:
            continue
        b = g["hidden"][L0 + j, t].float()
        pcc[j] += torch.corrcoef(torch.stack([a, b]))[0, 1].item(); rel[j] += ((a - b).norm() / b.norm()).item()
    if L1 == 48:
        lr = torch.log_softmax(g["logits"][t].float(), -1); lq = torch.log_softmax(out[: lr.shape[0]], -1)
        kl += (lr.exp() * (lr - lq)).sum().item(); top1 += int(lq.argmax() == lr.argmax())
    if t < 2 or t % 20 == 0:
        print("[tm]", {k: round(v*1e3,1) if isinstance(v, float) else v for k, v in tm.items()}, flush=True) if t % 20 == 0 else None
        print(f"[st] t={t} {steps[-1]*1e3:.0f} ms cpu {tm['cpu_exp']*1e3:.1f} ms ({tm['ncpu']} experts) read {tm['read']*1e3:.1f} ms", flush=True)
n = len(ids)
w = steps[3:] if n > 6 else steps
out = dict(L0=L0, L1=L1, slots=SLOTS, tokens=n, resident=st.pool_experts, dram_dense_gb=st.dense_gb, dram_total_gb=st.total_gb,
           step_ms_median=1e3 * float(np.median(w)), cpu_ms_median=1e3 * float(np.median(cpu[3:] or cpu)),
           read_ms_median=1e3 * float(np.median(rd[3:] or rd)), cpu_experts_per_token=float(np.mean(ncpu)),
           hit_rate=float(st.hits[:, 0].sum() / max(1, st.hits.sum())),
           pcc_first_last=[round(pcc[0] / n, 5), round(pcc[-1] / n, 5)], rel_first_last=[round(rel[0] / n, 4), round(rel[-1] / n, 4)])
if L1 == 48:
    out.update(kl_vs_ref=kl / n, top1_vs_ref=top1 / n)
print(json.dumps(out), flush=True)
json.dump(dict(out, pcc=(pcc / n).round(5).tolist()), open(f"/out/stage_{L0}_{L1}_{SLOTS}{os.environ.get('TAG','')}.json", "w"), indent=1)
ttnn.close_device(dev)
print("STAGE_DONE", flush=True)
