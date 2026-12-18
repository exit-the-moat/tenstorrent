#!/usr/bin/env python3
"""CPU reference, part 1: prompt embeddings (official diffusers QwenImage21Pipeline.encode_prompt, bf16) and the start
noise for every test prompt, plus the sigma schedule. Writes /opt/ep3/qi21/ref/inputs_<name>_<W>x<H>.pt."""
import json, os, sys, time, torch
from diffusers import QwenImage21Pipeline
from diffusers.utils.torch_utils import randn_tensor
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps
import numpy as np
torch.set_num_threads(int(os.environ.get("NT", "8")))
M = "/opt/llm/hf/qwen-image-2.1"; OUT = "/opt/ep3/qi21/ref"; os.makedirs(OUT, exist_ok=True)
W, H = int(os.environ.get("W", 1920)), int(os.environ.get("H", 1088)); STEPS = int(os.environ.get("STEPS", 40))
names = sys.argv[1:] or None
P = json.load(open("/opt/ep3/qi21/prompts.json"))["prompts"]
t0 = time.time()
pipe = QwenImage21Pipeline.from_pretrained(M, transformer=None, vae=None, torch_dtype=torch.bfloat16)
print(f"encoder loaded {time.time()-t0:.0f}s", flush=True)
for name, p in P.items():
    if names and name not in names: continue
    t1 = time.time()
    with torch.no_grad():
        emb, mask, ipm = pipe.encode_prompt(prompt=p["prompt"], device="cpu")
    lh, lw = 2 * (H // 32), 2 * (W // 32)
    g = torch.Generator("cpu").manual_seed(p["seed"])
    noise = randn_tensor((1, 1, 64, lh, lw), generator=g, device=torch.device("cpu"), dtype=torch.bfloat16)
    lat = noise.view(1, 64, lh * lw).transpose(1, 2).contiguous()
    sig = np.linspace(1.0, 1 / STEPS, STEPS)
    mu = calculate_shift(lat.shape[1], pipe.scheduler.config.get("base_image_seq_len", 256), pipe.scheduler.config.get("max_image_seq_len", 4096),
                         pipe.scheduler.config.get("base_shift", 0.5), pipe.scheduler.config.get("max_shift", 1.15))
    ts, _ = retrieve_timesteps(pipe.scheduler, STEPS, "cpu", sigmas=sig, mu=mu)
    d = dict(name=name, seed=p["seed"], prompt=p["prompt"], W=W, H=H, emb=emb, mask=mask, image_pad_mask=ipm, latents=lat,
             timesteps=ts.clone(), sigmas=pipe.scheduler.sigmas.clone(), mu=mu)
    torch.save(d, f"{OUT}/inputs_{name}_{W}x{H}.pt")
    print(f"{name}: tokens {emb.shape[1]} mask {None if mask is None else int(mask.sum())} ipm {None if ipm is None else tuple(ipm.shape)} "
          f"lat {tuple(lat.shape)} mu {mu:.4f} t0 {float(ts[0]):.2f} {time.time()-t1:.1f}s", flush=True)
print("DONE")
