#!/usr/bin/env python3
"""img21: traced step timing (device-bound): capture one step, replay the first n timesteps, wall time / n.
Usage: tbench.py <name> <n> [cfg k=v ...] -> RESULT json (s_per_step), appended to /mnt/nvme/qi21_work/tbench.jsonl"""
import json, os, sys, time
import torch, ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qi21_tt import apply_cli_cfg, QI21, Cfg, Sampler, open_dev
name, n = sys.argv[1], int(sys.argv[2])
cfg = apply_cli_cfg(Cfg(), [a.split("=", 1) for a in sys.argv[3:]])
I = torch.load(f"/opt/ep3/qi21/ref/inputs_{name}_1920x1088.pt")
dev = open_dev()
try:
    m = QI21(dev, "/models/qwen-image-2.1", cfg); smp = Sampler(m, traced=True)
    smp.set_schedule(I["timesteps"][:n], I["sigmas"].float()[:n + 1], 8160)
    res = []
    for rep in range(3):
        lt, tm = smp.run(I["latents"], I["emb"], 68, 120); res.append(tm["s_per_step"]); print(rep, tm, flush=True)
    r = dict(name=name, n=n, cfg=cfg.__dict__, s_per_step=res, best=min(res[1:]))
    print("RESULT", json.dumps(r), flush=True)
    open("/mnt/nvme/qi21_work/tbench.jsonl", "a").write(json.dumps(r) + "\n")
finally:
    ttnn.close_mesh_device(dev)
