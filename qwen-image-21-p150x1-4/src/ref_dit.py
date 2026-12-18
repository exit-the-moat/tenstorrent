#!/usr/bin/env python3
"""CPU reference, part 2: the official diffusers QwenImage21Transformer2DModel (bf16, CPU) on the saved inputs of one prompt.
Step 0 = prefill ("extract", full joint sequence, block-causal), step 1 = cached decode on the Euler-updated latents,
plus a mid-schedule decode (same latents, timestep of step 20). Saves block outputs (image rows) of selected blocks
and the predictions. Usage: ref_dit.py <name> [W H]"""
import os, sys, time, torch
from diffusers import QwenImage21Transformer2DModel, FlowMatchEulerDiscreteScheduler
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache
torch.set_num_threads(int(os.environ.get("NT", "8")))
name = sys.argv[1]; W = int(sys.argv[2]) if len(sys.argv) > 2 else 1920; H = int(sys.argv[3]) if len(sys.argv) > 3 else 1088
R = "/opt/ep3/qi21/ref"; I = torch.load(f"{R}/inputs_{name}_{W}x{H}.pt")
SAVE = [0, 1, 3, 7, 15, 23, 31]
t0 = time.time()
tr = QwenImage21Transformer2DModel.from_pretrained("/opt/llm/hf/qwen-image-2.1", subfolder="transformer", torch_dtype=torch.bfloat16).eval()
# fp32 math (Zen 3 has no bf16 units): small layers fp32 for good, each block cast to fp32 while it runs (bf16 weights, fp32 compute)
for n_, mod_ in tr.named_children():
    if n_ != "transformer_blocks": mod_.float()
for b_ in tr.transformer_blocks:
    b_.register_forward_pre_hook(lambda m, a: (m.float(), None)[1])
    b_.register_forward_hook(lambda m, a, o: (m.to(torch.bfloat16), None)[1])
print(f"loaded {time.time()-t0:.0f}s", flush=True)
caps = {}
def hook(i):
    def f(m, a, k, out):
        if i in SAVE: caps[i] = out.detach().clone()
    return f
for i, b in enumerate(tr.transformer_blocks): b.register_forward_hook(hook(i), with_kwargs=True)
lh, lw = 2 * (H // 32), 2 * (W // 32)
img_shapes = [[(1, lh // 2 * 2 // 1 // 1 if False else H // 16, W // 16)]]
ipm = torch.cat([I["image_pad_mask"], I["image_pad_mask"].new_ones(1, I["latents"].shape[1] // 4)], dim=1)
ts = I["timesteps"]; sig = I["sigmas"]
cache = QwenImage21KVCache(len(tr.transformer_blocks))
def fwd(lat, t, mode):
    caps.clear(); t1 = time.time()
    with torch.no_grad():
        out = tr(hidden_states=lat.float(), timestep=(t.expand(1).to(torch.bfloat16) / 1000).float(), encoder_hidden_states=I["emb"].float(), encoder_hidden_states_mask=I["mask"],
                 img_shapes=img_shapes, img_mask=ipm, kv_cache=cache, kv_cache_mode=mode, return_dict=False)[0]
    print(f"{mode} t={float(t):.2f} {time.time()-t1:.0f}s", flush=True)
    return out[:, -lat.shape[1]:]
P = I["emb"].shape[1]
lat0 = I["latents"]
v0 = fwd(lat0, ts[0], "extract")
blocks0 = {i: c[:, P:].clone() for i, c in caps.items()}; text0 = {i: c[:, :P].clone() for i, c in caps.items() if i in (0, 31)}
lat1 = (lat0.float() + (sig[1] - sig[0]) * v0.float()).to(torch.bfloat16)
v1 = fwd(lat1, ts[1], "cached"); blocks1 = dict(caps)
vm = fwd(lat1, ts[20], "cached"); blocksm = dict(caps)
kv = {i: (cache.get_layer(i).get()) for i in (0, 31)}
torch.save(dict(name=name, P=P, lat0=lat0, v0=v0, blocks0=blocks0, text0=text0, lat1=lat1, v1=v1, blocks1=blocks1, t1=ts[1],
                vm=vm, blocksm=blocksm, tm=ts[20], kv=kv), f"{R}/dit_{name}_{W}x{H}.pt")
print("DONE", flush=True)
