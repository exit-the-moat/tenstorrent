"""ink2 (28 Nov): long-context capacity + speed. The model is built with INK_L slots (allocated at init); for every prompt
length in CB_N (random ids, seed 0): traced prefill as the server (PrefillT on 1 card, rows_class on the mesh), TTFT =
prefill + argmax of its logits (the first token), then CB_G greedy traced decode steps (8 warm-up first) -> decode tok/s
at that length. Prints CB lines + a JSON line. usage: INK_L=... CB_N=1024,250000 python ctx_bench.py <tag>"""
import json, os, sys, time
import torch
import ttnn
TREE = os.environ.get("CB_TREE", os.path.dirname(os.path.abspath(__file__)))   # CB_TREE: run another tree (A/B)
sys.path.insert(0, TREE)
os.environ.setdefault("INK_KDIR", os.path.join(TREE, "kernels"))
import ink_w as W
from ink_open import dev_kw, pf_trace_mb
TAG = sys.argv[1] if len(sys.argv) > 1 else "cb"
SCHEME = os.environ.get("INK_SCHEME", "1c")
t_open = time.perf_counter()
if SCHEME == "1c":
    from ink_tt import InklingTT as M_
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=pf_trace_mb() << 20, **dev_kw())
else:
    from tpopen import open_mesh
    from ink_ep import InklingEP as M_
    dev = open_mesh()
m = M_(dev)
m.capture()
import ink_pftrace as PT_
pf = (PT_.rows_class() if SCHEME != "1c" else PT_.PrefillT)(m)
print(f"CB {TAG} tree {TREE} INK_L={os.environ.get('INK_L')} scheme {SCHEME}: model up + decode captured in {time.perf_counter() - t_open:.1f} s", flush=True)
G = int(os.environ.get("CB_G", "64"))
for N in [int(x) for x in os.environ.get("CB_WARM", "1024").split(",") if x]:   # warm-up prefill + decode (compiles), not timed
    m.reset()
    t = int(torch.as_tensor(pf(torch.randint(1000, 150000, (N,)).tolist())).reshape(-1)[:W.VOCAB].float().argmax())
    for i in range(4):
        t = int(torch.as_tensor(m.step(t)).reshape(-1)[:W.VOCAB].argmax())
    print(f"CB {TAG} warm-up {N} done", flush=True)
res = []
for N in [int(x) for x in os.environ.get("CB_N", "1024").split(",")]:
    torch.manual_seed(0)
    ids = torch.randint(1000, 150000, (N,)).tolist()
    m.reset()
    t0 = time.perf_counter()
    lg = pf(ids)
    t = int(torch.as_tensor(lg).reshape(-1)[:W.VOCAB].float().argmax())
    ttft = time.perf_counter() - t0
    for i in range(8):
        t = int(torch.as_tensor(m.step(t)).reshape(-1)[:W.VOCAB].argmax())
    toks = []
    t1 = time.perf_counter()
    for i in range(G):
        t = int(torch.as_tensor(m.step(t)).reshape(-1)[:W.VOCAB].argmax())
        toks.append(t)
    dt = time.perf_counter() - t1
    r = dict(tag=TAG, scheme=SCHEME, ink_l=int(os.environ.get("INK_L", "0")), n_prompt=N, ttft_s=round(ttft, 3),
             prefill_tok_s=round(N / ttft, 1), decode_tok_s=round(G / dt, 2), decode_ms=round(dt / G * 1000, 2),
             tokens_hash=f"{hash(tuple(toks)) & 0xFFFFFFFF:08x}", first=toks[:6])
    res.append(r)
    print(f"CB {TAG} context {N}: TTFT {ttft:.2f} s ({N / ttft:.0f} tok/s prefill), decode {G / dt:.2f} tok/s "
          f"({dt / G * 1000:.2f} ms) at {N + 8 + G} tokens, hash {r['tokens_hash']} first {toks[:6]}", flush=True)
if os.environ.get("CB_FREE", "1") == "1":   # DRAM left after the run: 64 MB blocks until the allocator refuses (then freed)
    held = []
    try:
        while True:
            held.append(ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32768, 1024]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG))
    except Exception:
        pass
    print(f"CB {TAG} DRAM free after the run: {len(held) * 64} MB (64 MB blocks; per card on the mesh)", flush=True)
    for t_ in held:
        ttnn.deallocate(t_)
    for r_ in res:
        r_["dram_free_mb"] = len(held) * 64
print("CBJSON " + json.dumps(res), flush=True)
print("CB_DONE", flush=True)
os._exit(0)
