#!/usr/bin/env python3
"""img21: tracy device profile of one eager denoising step (signposts step_2 / step_3). Usage: python -m tracy -r -v -o <dir> prof_step.py [cfg k=v]"""
import json, os, sys, time
import torch, ttnn
from tracy import signpost
sys.path.insert(0, "/opt/ep3/qi21/model")
from qi21_tt import QI21, Cfg
cfg = Cfg()
for k, v in (a.split("=", 1) for a in sys.argv[1:]):
    cur = getattr(cfg, k)
    setattr(cfg, k, (v == "1") if isinstance(cur, bool) else json.loads(v) if isinstance(cur, dict) else type(cur)(v))
I = torch.load("/opt/ep3/qi21/ref/inputs_moat_1920x1088.pt")
from qi21_tt import open_dev
dev = open_dev()
m = QI21(dev, "/models/qwen-image-2.1", cfg); m.prefix(I["emb"]); m.set_image(68, 120); ttnn.synchronize_device(dev); ttnn.ReadDeviceProfiler(dev)
ld = ttnn.from_torch(I["latents"].reshape(1, 1, 8160, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
for i in range(4):
    signpost(f"step_{i}")
    v = m.step(ld, float(I["timesteps"][i])); ttnn.synchronize_device(dev); ttnn.deallocate(v); ttnn.ReadDeviceProfiler(dev)
signpost("step_4")
ttnn.close_mesh_device(dev)
print("DONE")
