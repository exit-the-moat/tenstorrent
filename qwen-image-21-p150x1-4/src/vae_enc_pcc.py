#!/usr/bin/env python3
"""loa-qi21 gate: VAE encoder on the card vs the CPU fp32 diffusers encoder (latent mean, normalised) on real film refs."""
import sys, time, torch, ttnn
sys.path.insert(0, "/opt/ep3/qi21/edit")
from PIL import Image
from diffusers.image_processor import VaeImageProcessor
from ext.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
from qi21_tt import open_dev
from vae_enc_tt import VaeEncTT
from refs_tt import calc_dims
ip = VaeImageProcessor(vae_scale_factor=16, vae_latent_channels=64)
vae = AutoencoderKLQwenImage21.from_pretrained("/models/qwen-image-2.1", subfolder="vae", torch_dtype=torch.float32).eval()
R = int(sys.argv[1]); paths = sys.argv[2:]
dev = open_dev()
try:
    enc = VaeEncTT(dev, vae)
    for p in paths:
        img = Image.open(p).convert("RGBA"); iw, ih = calc_dims(R, *img.size)
        x = ip.preprocess(img, width=iw, height=ih).float()
        with torch.no_grad():
            t0 = time.time(); ref = vae.encode(x.unsqueeze(2)).latent_dist.mode()[:, :, 0]; tc = time.time() - t0
        for rep in range(2):
            t0 = time.time(); z = enc(x); tt_ = time.time() - t0
        pcc = float(torch.corrcoef(torch.stack([z.flatten(), ref.flatten()]))[0, 1]); rel = float((z - ref).norm() / ref.norm())
        print(f"{p.split('/')[-1]} {iw}x{ih}: pcc {pcc:.6f} rel {rel:.4f} card {tt_:.2f}s cpu {tc:.1f}s", flush=True)
finally:
    ttnn.close_mesh_device(dev)
print("DONE")
