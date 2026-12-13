# flash1: first correctness check of the card model against the CPU BF16 reference (golden seq 0, 86 tokens).
# Feeds the tokens one by one (decode-step path), compares the hyper state after every layer (PCC, rel L2) and the
# logits (top-1 vs reference argmax, KL), and times the steps.
import os, sys, time, json
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_card as fc

N = int(os.environ.get("NTOK", "86")); NL = int(os.environ.get("NL", "48"))
g = torch.load("/out/ref_c1/golden.pt")[0]
ids = g["ids"][:N].tolist()
dev = ttnn.open_device(device_id=0, l1_small_size=int(os.environ.get("L1S", "32768")), trace_region_size=0)
t0 = time.time()
m = fc.FlashModel(dev, layers=NL)
print(f"[g] loaded in {time.time()-t0:.0f}s", flush=True)
res = []
pcc_l = np.zeros(NL); rel_l = np.zeros(NL); cnt = 0
top1_ref = 0; top1_tok = 0; kl = 0.0
for t, tok in enumerate(ids):
    ts = time.time()
    lg, per, tm = m.step(tok, collect=True)
    dt = time.time() - ts
    for L in range(NL):
        a = per[L]; b = g["hidden"][L, t].float()
        pcc_l[L] += torch.corrcoef(torch.stack([a, b]))[0, 1].item()
        rel_l[L] += ((a - b).norm() / b.norm()).item()
    cnt += 1
    if NL == 48:
        lr = torch.log_softmax(g["logits"][t].float(), -1); lq = torch.log_softmax(lg[: lr.shape[0]], -1)
        kl += (lr.exp() * (lr - lq)).sum().item()
        top1_ref += int(lq.argmax() == lr.argmax())
        if t + 1 < len(ids):
            top1_tok += int(lq.argmax() == ids[t + 1])
    if t < 3 or t % 10 == 0 or t == len(ids) - 1:
        print(f"[g] t={t} step {dt*1e3:.0f} ms (host experts {tm['host_exp']*1e3:.0f} ms, ple {tm['ple']*1e3:.1f} ms) "
              f"pcc L0 {pcc_l[0]/cnt:.5f} L{NL-1} {pcc_l[NL-1]/cnt:.5f}", flush=True)
out = dict(tokens=cnt, pcc_per_layer=(pcc_l / cnt).round(5).tolist(), rel_l2_per_layer=(rel_l / cnt).round(4).tolist())
if NL == 48:
    out.update(kl_vs_ref=kl / cnt, top1_vs_ref=top1_ref / cnt, top1_vs_next_token=top1_tok / (cnt - 1))
print(json.dumps(out), flush=True)
json.dump(out, open(f"/out/golden_card_{NL}L{os.environ.get('TAG','')}.json", "w"), indent=1)
ttnn.close_device(dev)
print("GOLDEN_DONE", flush=True)
