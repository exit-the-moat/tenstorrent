#!/usr/bin/env python3
"""img21: prompt encoder on the card vs the CPU diffusers embeddings (ref_enc.py) for the 5 test prompts."""
import json, sys, time
import torch, ttnn
sys.path.insert(0, "/opt/ep3/qi21/model")
from enc_tt import EncTT
from qi21_tt import open_dev
P = json.load(open("/opt/ep3/qi21/prompts.json"))["prompts"]
dev = open_dev()
try:
    e = EncTT(dev, "/models/qwen-image-2.1")
    for rep in range(2):
        for name, p in P.items():
            ref = torch.load(f"/opt/ep3/qi21/ref/inputs_{name}_1920x1088.pt")["emb"].float()
            t0 = time.time(); h = e(p["prompt"]).float(); dt = time.time() - t0
            if h.shape != ref.shape:
                print(name, "SHAPE", tuple(h.shape), tuple(ref.shape), flush=True); continue
            pcc = float(torch.corrcoef(torch.stack([h.flatten(), ref.flatten()]))[0, 1])
            tok = torch.nn.functional.cosine_similarity(h[0], ref[0], dim=-1)
            rel = float((h - ref).norm() / ref.norm())
            print(f"rep{rep} {name}: P {h.shape[1]} pcc {pcc:.5f} rel {rel:.4f} min-token-cos {float(tok.min()):.4f} {dt:.2f}s", flush=True)
finally:
    ttnn.close_mesh_device(dev)
print("DONE")
