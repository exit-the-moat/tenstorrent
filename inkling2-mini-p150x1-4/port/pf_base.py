"""ink2 prefill step 0.1: baseline TTFT / tok/s of the batched prefill (ink_prefill.Prefill) on 1 card or the mesh.
PB_N tokens (random ids, seed 0), PB_REP timed runs after PB_WARM warm-up runs (each from an empty cache: m.reset()).
TTFT = wall time of pf(ids) incl. the last-token logits on the host. usage: PB_N=8192 PB_REP=3 python pf_base.py"""
import os, sys, time, statistics
import traceback as _tb


def _die(t, e, tb):
    _tb.print_exception(t, e, tb); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)


sys.excepthook = _die
import torch, ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
from ink_open import dev_kw, pf_trace_mb
from ink_prefill import Prefill
N = int(os.environ.get("PB_N", "8192"))
REP = int(os.environ.get("PB_REP", "3"))
WARM = int(os.environ.get("PB_WARM", "1"))
SCHEME = os.environ.get("INK_SCHEME", "1c")
if SCHEME == "1c":
    from ink_tt import InklingTT as M_
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=pf_trace_mb() << 20, **dev_kw())
    close = ttnn.close_device
else:
    from tpopen import open_mesh, close_mesh as close
    from ink_ep import InklingEP as M_
    dev = open_mesh()
m = M_(dev)
m.capture()
ROWS_ = os.environ.get("INK_PF_ROWS", "1") == "1" and SCHEME != "1c"
if os.environ.get("PB_TRACED", "0") == "1":   # the bsfp4 PrefillT (traced local + bucketed global visits), over the row split on the mesh
    import ink_pftrace as PT_
    pf = (PT_.rows_class() if ROWS_ else PT_.PrefillT)(m)
else:
    pf = (__import__("ink_pfrows").PrefillRows if ROWS_ else Prefill)(m)
torch.manual_seed(0)
ids = torch.randint(1000, 150000, (N,)).tolist()
ts = []
for r in range(WARM + REP):
    m.reset()
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    lg = pf(ids)
    _ = torch.as_tensor(lg).reshape(-1)[:10].tolist()
    dt = time.perf_counter() - t0
    tag = "warm-up" if r < WARM else "timed"
    print(f"PB {tag} N={N}: TTFT {dt:.2f} s = {N / dt:.0f} tok/s", flush=True)
    if r >= WARM:
        ts.append(dt)
md = statistics.median(ts)
print(f"PB_RESULT N={N} scheme={SCHEME} chunk={os.environ.get('INK_PF_CHUNK', '512')}: TTFT median {md:.2f} s "
      f"({[round(x, 2) for x in ts]}) = {N / md:.0f} tok/s", flush=True)
close(dev)
os._exit(0)
