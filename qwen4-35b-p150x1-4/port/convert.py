# flash1 step 2: expert converter. Writes the routed experts of Qwen3.8-Flash-Next as Tenstorrent tile bytes,
# one file per layer and matrix kind, expert-major (expert e at offset e * bytes_per_expert), 4 KB aligned per expert.
#   L{ll}.gu{4|8}.bin : gate_up^T [H=2560, 2I=1280] (columns = [gate | up]), bfp4_b / bfp8_b tiles
#   L{ll}.dn{4|8}.bin : down^T    [I=640,  H=2560], bfp4_b / bfp8_b tiles
# The same bytes are copied to the card slot pool and read by the CPU kernel (bfpmv.c).
# usage: convert.py OUT KINDS LAYERS   e.g. convert.py /out gu4,dn8,dn4 0-47   (several processes = several layer ranges)
import sys, os, json, time, hashlib
import numpy as np
from safetensors import safe_open
for _p in ("/w", "/w/model", "/opt/qwen4/model"):   # host run (python -I, no script dir) and container run
    if os.path.isdir(_p): sys.path.insert(0, _p)
import bfp

from flash_cfg import MD, E, H, I, NL      # model dir: FLASH_MODEL / Q4_WEIGHTS (flash_cfg)
from wload import ExpertSource
OUT, KINDS = sys.argv[1], sys.argv[2].split(",")
a, b = (int(x) for x in sys.argv[3].split("-"))
wm = json.load(open(MD + "/model.safetensors.index.json"))["weight_map"]
ALIGN = 4096
os.makedirs(OUT, exist_ok=True)

def tb(fmt): return 64 + (1024 if fmt == 8 else 512)
def nbytes(kind):
    fmt = int(kind[2:])
    K, N = (H, 2 * I) if kind.startswith("gu") else (I, H)
    raw = (K // 32) * (N // 32) * tb(fmt)
    return raw, (raw + ALIGN - 1) // ALIGN * ALIGN

for L in range(a, b + 1):
    t0 = time.time()
    names = {"gu": f"model.language_model.layers.{L}.mlp.experts.gate_up_proj",
             "dn": f"model.language_model.layers.{L}.mlp.experts.down_proj"}
    done = all(os.path.exists(f"{OUT}/L{L:02d}.{k}.bin") for k in KINDS)
    if done:
        print(f"L{L} exists, skip", flush=True); continue
    fhs = {k: open(f"{OUT}/L{L:02d}.{k}.bin.tmp", "wb") for k in KINDS}
    sha = {k: hashlib.sha256() for k in KINDS}
    with ExpertSource(MD, wm) as src:
        for e0 in range(0, E, 16):
            gu, dn = src.block("mtp" if L == NL else L, e0, min(16, E - e0))   # layer NL = the MTP layer (mtp.layers.0)   # [n,2I,H], [n,H,I] float32 (FP8 dequantised)
            for e in range(gu.shape[0]):
                for k in KINDS:
                    fmt = int(k[2:])
                    w = gu[e].T if k.startswith("gu") else dn[e].T
                    by = bfp.pack(w, fmt).tobytes()
                    raw, padded = nbytes(k)
                    assert len(by) == raw
                    by += b"\0" * (padded - raw)
                    fhs[k].write(by); sha[k].update(by)
    man = {}
    for k in KINDS:
        fhs[k].flush(); os.fsync(fhs[k].fileno()); fhs[k].close()
        os.rename(f"{OUT}/L{L:02d}.{k}.bin.tmp", f"{OUT}/L{L:02d}.{k}.bin")
        raw, padded = nbytes(k)
        man[k] = dict(file=f"L{L:02d}.{k}.bin", experts=E, bytes_per_expert=padded, raw_bytes=raw, sha256=sha[k].hexdigest())
    json.dump(man, open(f"{OUT}/L{L:02d}.manifest.json", "w"), indent=1)
    print(f"L{L} done {time.time()-t0:.0f}s", flush=True)
print("CONVERT_DONE", flush=True)
