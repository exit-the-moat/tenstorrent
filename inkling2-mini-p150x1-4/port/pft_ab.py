"""bsfp4: interleaved A/B of prefill configs in one process (host load on the shared CPU moves single runs by +-10 %).
AB_MODES: comma list of name=flags, flags 'T' (PrefillT, traced locals) and module flags (e.g. ARES) set on, others off;
e.g. AB_MODES="eager=,eagerA=ARES,tr=T,trA=T+ARES". AB_REP rounds after one warm-up round; median per mode, logits PCC
vs the first mode. Chunk INK_PF_CHUNK, N tokens AB_N."""
import json, os, sys, time, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
os.environ.setdefault("INK_PF_PFG", "1")
import torch
import ttnn
from ink_open import dev_kw, pf_trace_mb
from ink_tt import InklingTT
import ink_prefill
from ink_prefill import Prefill
from ink_pftrace import PrefillT

N = int(os.environ.get("AB_N", "8192"))
REP = int(os.environ.get("AB_REP", "3"))
FLAGS = ("ARES", "KVW", "PFG")
modes = []
for it in os.environ.get("AB_MODES", "eager=,tr=T").split(","):
    nm, fl = it.split("=", 1)
    modes.append((nm, set(f for f in fl.split("+") if f)))   # a flag VAR:val sets the environment variable VAR=val
qs = json.load(open("/out/gsm60_ids.json"))
if os.environ.get("INK_SCHEME", "1c") == "ep":   # EP mesh (ink2): cards from TT_VISIBLE_DEVICES, INK_TP cards
    from tpopen import open_mesh, close_mesh
    from ink_ep import InklingEP as _M
    dev = open_mesh()
else:
    from ink_tt import InklingTT as _M
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=int(os.environ.get("AB_TRMB", pf_trace_mb())) << 20, **dev_kw())
    close_mesh = ttnn.close_device
m = _M(dev)
m.capture()
base = {f: getattr(ink_prefill, f) for f in FLAGS}
def _mk(fl):   # T = traced (PrefillT), R = ink2 row split (PrefillRows; with T: PrefillRowsT)
    if "R" in fl:
        from ink_pfrows import PrefillRows
        from ink_pftrace import rows_class
        return rows_class()(m) if "T" in fl else PrefillRows(m)
    return PrefillT(m) if "T" in fl else Prefill(m)


# bsfp4: at most one traced mode per process, and it runs last: after a capture all free DRAM is trace scratch, so an
# eager instance that first allocates its persistent constants after the capture gets them overwritten by the next
# replay (garbage in the later rounds), and two traced instances alias each other (ink_pftrace memory rules).
assert os.environ.get("AB_MULTIT") == "1" or sum(1 for _, fl in modes if "T" in fl) <= 1, "pft_ab: one traced mode per process (run the others in their own process)"
modes = [mf for mf in modes if "T" not in mf[1]] + [mf for mf in modes if "T" in mf[1]]
pfs = {nm: _mk(fl) for nm, fl in modes}
ids = []
while len(ids) < N:
    for q in qs:
        ids += q["ids"]
ids = ids[:N]


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


ts = {nm: [] for nm, _ in modes}
lg = {}
for r in range(REP + 1):
    for nm, fl in modes:
        for f in FLAGS:
            if f in ("ARES",):
                setattr(ink_prefill, f, f in fl)
        os.environ["INK_PFT"] = "1"
        for f in fl:
            if ":" in f:
                k_, v_ = f.split(":", 1)
                os.environ[k_] = v_
        m.reset()
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = pfs[nm](ids)
        ttnn.synchronize_device(dev)
        ts[nm].append(time.perf_counter() - t0)
        lg[nm] = torch.as_tensor(out).float().reshape(-1)
    print(f"AB round {r}: " + ", ".join(f"{nm} {ts[nm][-1] * 1e3:.0f}" for nm, _ in modes), flush=True)
ref = lg[modes[0][0]]
if os.environ.get("AB_SAVE"):   # small: the last logits per mode, for a cross-setup comparison (1 card vs mesh)
    torch.save({k: v.clone() for k, v in lg.items()}, os.environ["AB_SAVE"])
if os.environ.get("AB_REF"):   # logits of another run (e.g. 1 card) to compare every mode against
    rr = torch.load(os.environ["AB_REF"])
    for nm_, v_ in rr.items():
        for nm, _ in modes:
            print(f"AB {nm} vs ref {nm_}: PCC {pcc(lg[nm], v_):.6f} max|d| {float((lg[nm] - v_).abs().max()):.3e} top-1 {int(lg[nm].argmax())} / {int(v_.argmax())}", flush=True)
for nm, _ in modes:
    t = statistics.median(ts[nm][1:])
    print(f"AB {nm}: {t * 1e3:.0f} ms ({N / t:.0f} tok/s) runs {[round(x * 1e3) for x in ts[nm]]}; logits PCC vs {modes[0][0]} "
          f"{pcc(lg[nm], ref):.6f} max|d| {float((lg[nm] - ref).abs().max()):.3e}, top-1 {int(lg[nm].argmax())}", flush=True)
close_mesh(dev)
print("AB_DONE", flush=True)
