#!/usr/bin/env python3
"""img21: time the prefix pass and denoising steps on the card (no reference needed). Usage: bench_step.py <name> [n] [cfg k=v ...]"""
import json, os, sys, time
import torch, ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qi21_tt import QI21, Cfg, open_dev, to_t

name = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
cfg = Cfg()
for k, v in (a.split("=", 1) for a in sys.argv[3:]):
    cur = getattr(cfg, k)
    setattr(cfg, k, (v == "1") if isinstance(cur, bool) else json.loads(v) if isinstance(cur, dict) else type(cur)(v))
I = torch.load(f"/opt/ep3/qi21/ref/inputs_{name}_1920x1088.pt")
dev = open_dev()
try:
    t0 = time.time(); m = QI21(dev, "/models/qwen-image-2.1", cfg); tl = time.time() - t0
    t0 = time.time(); m.prefix(I["emb"]); ttnn.synchronize_device(dev); tp = time.time() - t0
    m.set_image(68, 120)
    ld = ttnn.from_torch(I["latents"].reshape(1, 1, 8160, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    ts = []
    for i in range(n):
        t1 = time.time(); v = m.step(ld, float(I["timesteps"][i])); ttnn.synchronize_device(dev); ts.append(time.time() - t1); ttnn.deallocate(v)
        print(f"step {i}: {ts[-1]:.3f} s", flush=True)
    r = dict(name=name, cfg=cfg.__dict__, load_s=round(tl, 1), prefix_s=round(tp, 3), steps=[round(x, 3) for x in ts])
    print("RESULT", json.dumps(r), flush=True)
finally:
    ttnn.close_mesh_device(dev)
print("DONE")
