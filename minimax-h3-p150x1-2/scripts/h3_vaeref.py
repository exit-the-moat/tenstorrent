"""CPU fp32 reference of the H3 ViT decoder on one tile (for the card PCC). Usage: h3_vaeref.py bundle latents out.pt"""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3_common import H3_DIR
torch.set_num_threads(8)
from diffusers import AutoencoderKLMiniMaxH3
b = torch.load(sys.argv[1]); L = torch.load(sys.argv[2])
vae = AutoencoderKLMiniMaxH3.from_pretrained(os.path.join(H3_DIR, "vae"), dtype=torch.float32).eval()
nlf, lh, lw = b["num_latent_frames"], b["latent_height"], b["latent_width"]
rows = L["latents"][b["num_condition_video_rows"]:].float()
z = rows.reshape(-1, nlf, lh // 2, lw // 2, 24, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(-1, 24, nlf, lh, lw)
mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1); std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
z = z * std + mean
t = z[:, :, 0:7, 0:16, 0:16]
with torch.no_grad():
    zz = vae.post_quant_conv(t)
    out = vae.decoder(zz)
torch.save({"z": zz, "out": out}, sys.argv[3]); print("VAEREF_DONE", tuple(zz.shape), tuple(out.shape))
