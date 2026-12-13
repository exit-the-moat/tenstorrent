# flash1: QSA stage (all 48 layers on one card, auto-sized pools) vs the CPU BF16 reference on the golden sequence:
# chunked prefill of the first NP tokens, then token-by-token decode; KL / top-1 per position.
import os, sys, time, json
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_stage as fs
from flash_long import LongRunner

NP = int(os.environ.get("NP", "64")); C = int(os.environ.get("C", "128")); KVF = os.environ.get("KVF", "bf16")
g = torch.load("/out/ref_c1/golden.pt")[0]
ids = g["ids"].tolist()
counts = np.load("/out/ref_c1/counts.npy")
order = {L: [int(e) for e in np.argsort(-counts[L], kind="stable")] for L in range(48)}
dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=0)
st = fs.Stage(dev, 0, 48, placement=order, qsa=dict(sessions=2, max_ctx=int(os.environ.get("CTX", "4096")), kv_fmt=KVF, chunk=C),
              auto_slots=True, counts_warm=counts)
run = LongRunner(st)
S = 1
run.reset(S)
res = []
def cmp(t, lg):
    lr = torch.log_softmax(g["logits"][t].float(), -1); lq = torch.log_softmax(lg[: lr.shape[0]], -1)
    res.append(((lr.exp() * (lr - lq)).sum().item(), int(lq.argmax() == lr.argmax())))
t0 = time.time()
lg = run.prefill(S, 0, ids[:NP] + [0] * (C - NP), NP)
cmp(NP - 1, lg)
print(f"[long] prefill {NP} tokens {time.time()-t0:.1f}s", flush=True)
t0 = time.time()
for t in range(NP, len(ids)):
    lg = run.decode(S, ids[t])
    cmp(t, lg)
print(f"[long] decode {len(ids)-NP} tokens {time.time()-t0:.1f}s", flush=True)
kl = [r[0] for r in res]; t1 = [r[1] for r in res]
out = dict(np=NP, chunk=C, kv=KVF, kl_prefill_last=kl[0], kl_decode_mean=float(np.mean(kl[1:])), top1_all=float(np.mean(t1)),
           positions=len(res), hits=float(st.hits[:, 0].sum() / max(1, st.hits.sum())), tm={k: round(v, 2) for k, v in run.tm.items()},
           pool_slots=st.pools[0].S if st.pools else 0, dram_gb=st.total_gb)
print(json.dumps(out), flush=True)
ttnn.close_device(dev)
print("LONG_DONE")
