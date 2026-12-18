#!/usr/bin/env python3
"""img21: decode saved latents with the official diffusers AutoencoderKLQwenImage21 (host CPU, bf16), exactly as
QwenImage21Pipeline does after its loop, and save <base>.png (pipeline output) + <base>_1920x1080.png (centre crop, RGB).
Usage: vae_dec.py <latents.pt> [...]"""
import os, sys, time, torch
from diffusers import AutoencoderKLQwenImage21
from diffusers.image_processor import VaeImageProcessor
torch.set_num_threads(int(os.environ.get("NT", "8")))
vae = AutoencoderKLQwenImage21.from_pretrained("/opt/llm/hf/qwen-image-2.1", subfolder="vae", torch_dtype=torch.float32).eval()
ip = VaeImageProcessor(vae_scale_factor=16)
W, H = 1920, 1088
for p in sys.argv[1:]:
    t0 = time.time()
    lat = torch.load(p).float()                       # [1, N, 64]
    lat = lat.transpose(1, 2).reshape(1, 64, 1, H // 16, W // 16)
    mean = torch.tensor(vae.config.latents_mean).view(1, 64, 1, 1, 1).to(lat.dtype)
    std = torch.tensor(vae.config.latents_std).view(1, 64, 1, 1, 1).to(lat.dtype)
    with torch.no_grad():
        img = vae.decode(lat * std + mean, return_dict=False)[0][:, :, 0]
    pil = ip.postprocess(img, output_type="pil")[0]
    base = p[:-len(".latents.pt")]
    pil.save(base + ".png")
    rgb = pil.convert("RGB") if pil.mode != "RGBA" else pil  # keep alpha in the full file; crop composites over white
    if pil.mode == "RGBA":
        from PIL import Image
        bg = Image.new("RGB", pil.size, (255, 255, 255)); bg.paste(pil, mask=pil.getchannel("A")); rgb = bg
    off = (H - 1080) // 2
    rgb.crop((0, off, W, off + 1080)).save(base + "_1920x1080.png")
    print(f"{os.path.basename(base)} mode {pil.mode} {time.time()-t0:.1f}s", flush=True)
print("DONE")
