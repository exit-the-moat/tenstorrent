import torch, numpy as np
from diffusers import FlowMatchEulerDiscreteScheduler
s = FlowMatchEulerDiscreteScheduler.from_pretrained("/models/qwen-image-2.1", subfolder="scheduler")
for case in ("r1", "r4"):
    d = torch.load(f"/mnt/nvme/qi21/edit/ref/{case}.pt", weights_only=False)
    c = s.config; N = d["latents"].shape[1]; steps = len(d["timesteps"])
    m = (c.max_shift - c.base_shift) / (c.max_image_seq_len - c.base_image_seq_len); mu = N * m + c.base_shift - m * c.base_image_seq_len
    s.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), mu=mu)
    print(case, N, mu, d["mu"], float((s.timesteps - d["timesteps"]).abs().max()), float((s.sigmas - d["sigmas"]).abs().max()))
