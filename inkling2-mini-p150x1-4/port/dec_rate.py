"""ink2: plain decode tok/s after a prefill of DR_N tokens (random ids), 1 card or EP; DR_G greedy steps (traced decode).
Also a capacity probe: INK_L sets the cache size (the model allocates it at init)."""
import os, sys, time, torch, ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
import ink_w as W
from ink_open import dev_kw
from ink_prefill import Prefill
SCHEME = os.environ.get("INK_SCHEME", "1c")
if SCHEME == "1c":
    from ink_tt import InklingTT as M_
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=int(os.environ.get("INK_TRACE_MB", "1200")) << 20, **dev_kw())
else:
    from tpopen import open_mesh
    from ink_ep import InklingEP as M_
    dev = open_mesh()
m = M_(dev)
m.capture()
pf = Prefill(m)
torch.manual_seed(0)
for N in [int(x) for x in os.environ.get("DR_N", "1024,8192").split(",")]:
    ids = torch.randint(1000, 150000, (N,)).tolist()
    m.reset()
    pf(ids[:-1])
    t = ids[-1]
    G = int(os.environ.get("DR_G", "128"))
    for i in range(8):   # warm
        t = int(torch.as_tensor(m.step(t)).reshape(-1)[:W.VOCAB].argmax())
    t0 = time.perf_counter()
    toks = []
    for i in range(G):
        t = int(torch.as_tensor(m.step(t)).reshape(-1)[:W.VOCAB].argmax())
        toks.append(t)
    dt = time.perf_counter() - t0
    print(f"DR tokens hash {hash(tuple(toks)) & 0xFFFFFFFF:08x} first {toks[:6]}", flush=True)
    print(f"DR {SCHEME} INK_L={os.environ.get('INK_L')} KV_BF8={os.environ.get('INK_KV_BF8', '1')}: context {N}: decode {G / dt:.1f} tok/s", flush=True)
os._exit(0)
