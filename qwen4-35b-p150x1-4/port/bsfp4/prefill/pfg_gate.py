"""bsfp4 PF3 gate: the full prefill with the grouped expert kernel (INK_PF_PFG path, bsfp4 layers) vs today's path on
the same real prompt (GSM60 prompts concatenated to PG_N tokens): last-token logits PCC + top-1, K / V caches of
sampled visits PCC (the first n rows), conv histories; then the time per prefill (median of PG_REP after a warm-up)
and the MoE sections (INK_PF_MOEPROF)."""
import json, os, sys, time, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
os.environ.setdefault("INK_PF_PFG", "1")   # CRoute writes the PFG outputs in both modes
import torch
import ttnn
from ink_open import dev_kw
from ink_tt import InklingTT
import ink_prefill
from ink_prefill import Prefill

N = int(os.environ.get("PG_N", "2048"))
REP = int(os.environ.get("PG_REP", "2"))
qs = json.load(open("/out/gsm60_ids.json"))
ids = []
while len(ids) < N:
    for q in qs:
        ids += q["ids"]
ids = ids[:N]
dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=400 << 20, **dev_kw())
m = InklingTT(dev)
m.capture()
pf = Prefill(m)
VS = [0, 5, 11, 23, 35, 47]


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


res = {}
for mode in (0, 1):
    ink_prefill.PFG = bool(mode)
    ts = []
    for r in range(REP + 1):
        m.reset()
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        lg = pf(ids)
        ttnn.synchronize_device(dev)
        ts.append(time.perf_counter() - t0)
    st = {"lg": torch.as_tensor(lg).float().reshape(-1) if not isinstance(lg, ttnn.Tensor) else ttnn.to_torch(lg).float().reshape(-1)}
    for v in VS:
        st[("K", v)] = ttnn.to_torch(m.K[v]).float()
        st[("V", v)] = ttnn.to_torch(m.V[v]).float()
    res[mode] = st
    t = statistics.median(ts[1:])
    print(f"PG mode {'PFG' if mode else 'today'}: prefill {N} tokens {t * 1e3:.0f} ms ({N / t:.0f} tok/s), runs {[round(x * 1e3) for x in ts]}", flush=True)
# the reference: the decode path token by token (the validated sequential path)
m.reset()
lg_d = None
for t_ in ids:
    lg_d = m.step(t_)
ttnn.synchronize_device(dev)
rd = {"lg": torch.as_tensor(lg_d).float().reshape(-1) if not isinstance(lg_d, ttnn.Tensor) else ttnn.to_torch(lg_d).float().reshape(-1)}
for v in VS:
    rd[("K", v)] = ttnn.to_torch(m.K[v]).float()
    rd[("V", v)] = ttnn.to_torch(m.V[v]).float()
for mode in (0, 1):
    x_ = res[mode]
    lgp = pcc(x_["lg"][:rd["lg"].numel()], rd["lg"][:x_["lg"].numel()])
    print(f"PG vs decode, mode {'PFG' if mode else 'today'}: logits PCC {lgp:.6f}; K / V PCC per visit "
          + ", ".join(f"{v}: {pcc(x_[('K', v)], rd[('K', v)]):.5f}/{pcc(x_[('V', v)], rd[('V', v)]):.5f}" for v in VS), flush=True)
a, b = res[0], res[1]
print(f"PG logits PCC {pcc(a['lg'], b['lg']):.6f}, top-1 {int(a['lg'].argmax())} vs {int(b['lg'].argmax())}", flush=True)
for v in VS:
    print(f"PG visit {v}: K PCC {pcc(a[('K', v)], b[('K', v)]):.6f}, V PCC {pcc(a[('V', v)], b[('V', v)]):.6f}", flush=True)
ttnn.close_device(dev)
print("PG_DONE", flush=True)
