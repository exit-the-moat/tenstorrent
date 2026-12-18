#!/usr/bin/env python3
"""img21 gate 1: the card DiT vs the CPU diffusers reference (ref_dit.py) on the same inputs.
Step 0 (fresh noise, t=1000), step 1 (Euler-updated latents) and a mid-schedule call; per-block PCC of the image rows
for the saved blocks and PCC / rel. RMSE of the velocity. Usage: pcc_dit.py <name> [cfg key=value ...]"""
import json, os, sys, time
import torch, ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qi21_tt import apply_cli_cfg, QI21, Cfg, open_dev, close_dev, to_t, to_t_sharded, model_paths

raw_args = sys.argv[1:]
model = "full"
if "--model" in raw_args:
    idx = raw_args.index("--model")
    model = raw_args[idx + 1]
    raw_args = raw_args[:idx] + raw_args[idx + 2:]
mp = model_paths(model)
name = raw_args[0]
kw = dict(a.split("=", 1) for a in raw_args[1:] if "=" in a)
cfg = apply_cli_cfg(Cfg(), list(kw.items()))
R = "/opt/ep3/qi21/ref"
I = torch.load(f"{R}/inputs_{name}_1920x1088.pt")
D = torch.load(f"{mp['ref_dir']}/dit_{name}_1920x1088.pt")
TS0 = D["timesteps"][0] if "timesteps" in D else I["timesteps"][0]

def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))
def rel(a, b):
    return float((a.float() - b.float()).norm() / (b.float().norm() + 1e-12))

dev = open_dev()
try:
    m = QI21(dev, mp["mdir"], cfg, cache_dir=mp["cache_dir"], cache_ro=mp["cache_ro"])
    t0 = time.time(); m.prefix(I["emb"]); ttnn.synchronize_device(dev); tp = time.time() - t0
    # prefix K/V vs reference (blocks 0 and 31): card K is [1,32,Pp,128] after norm+rope; ref [1,P,32,128]
    res = dict(model=mp["name"], name=name, cfg=cfg.__dict__, prefix_s=round(tp, 3))
    for i in (0, 31):
        kref, vref = D["kv"][i]
        kc = to_t(m.kv[i][0])[0, :, :m.P].permute(1, 0, 2)
        vc = to_t(m.kv[i][1])[0, :, :m.P].permute(1, 0, 2)
        res[f"prefix_k{i}"] = round(pcc(kc, kref[0]), 6); res[f"prefix_v{i}"] = round(pcc(vc, vref[0]), 6)
    m.set_image(68, 120)
    caps = {}
    m.tap = lambda i, x: caps.__setitem__(i, to_t_sharded(x, m.N, dim=2)[0, 0]) if i in (0, 1, 3, 7, 15, 23, 31) else None
    up = lambda l: m.upload_lat(l)
    for tag, lat, t, vref, bref in (("s0", D["lat0"], TS0, D["v0"], D["blocks0"]), ("s1", D["lat1"], D["t1"], D["v1"], D["blocks1"]),
                                    ("mid", D["lat1"], D["tm"], D["vm"], D["blocksm"])):
        caps.clear()
        ld = up(lat[0]); t1 = time.time(); v = m.step(ld, float(t)); ttnn.synchronize_device(dev); dt = time.time() - t1
        vc = to_t_sharded(v, m.N, dim=2)[0, 0]
        res[f"{tag}_v_pcc"] = round(pcc(vc, vref[0]), 6); res[f"{tag}_v_rel"] = round(rel(vc, vref[0]), 4); res[f"{tag}_s"] = round(dt, 3)
        res[f"{tag}_blocks"] = {i: round(pcc(caps[i], bref[i][0]), 6) for i in sorted(caps)}
        ttnn.deallocate(v); ttnn.deallocate(ld)
        print(tag, res[f"{tag}_v_pcc"], res[f"{tag}_v_rel"], dt, res[f"{tag}_blocks"], flush=True)
    print("RESULT", json.dumps(res), flush=True)
    with open("/mnt/nvme/qi21_work/pcc.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
finally:
    close_dev(dev)
print("DONE")
