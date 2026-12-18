#!/usr/bin/env python3
"""img21: tracy device profile of the card VAE decode (full HD), signposts vae_2 / vae_3."""
import os, sys, time, torch, ttnn
from tracy import signpost
sys.path.insert(0, "/opt/ep3/qi21/model")
from ext.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
from vae_tt import VaeDecTT
from qi21_tt import open_dev
lat = torch.load(sys.argv[1]).float()
vae = AutoencoderKLQwenImage21.from_pretrained("/models/qwen-image-2.1", subfolder="vae", torch_dtype=torch.float32).eval()
z = lat.transpose(1, 2).reshape(1, 64, 68, 120) * torch.tensor(vae.config.latents_std).view(1, 64, 1, 1) + torch.tensor(vae.config.latents_mean).view(1, 64, 1, 1)
dev = open_dev()
m = VaeDecTT(dev, vae, slice_div=2)
for i in range(4):
    signpost(f"vae_{i}"); t0 = time.time(); m(z); ttnn.synchronize_device(dev); print(i, time.time() - t0, flush=True); ttnn.ReadDeviceProfiler(dev)
signpost("vae_4")
ttnn.close_mesh_device(dev)
