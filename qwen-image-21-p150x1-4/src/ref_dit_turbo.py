#!/usr/bin/env python3
"""CPU FP32 reference for Qwen-Image-2.1-Turbo (8-step) on moat 1920x1088."""
import json, os, sys, time, torch
from diffusers import QwenImage21Transformer2DModel
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

torch.set_num_threads(int(os.environ.get("NT", "12")))
M = "/mnt/nvme/llm-hf/qwen-image-2.1-turbo"
OUT = "/mnt/nvme/qi21_work/ref_turbo"
os.makedirs(OUT, exist_ok=True)
R = "/opt/ep3/qi21/ref"
I = torch.load(f"{R}/inputs_moat_1920x1088.pt")
mi = json.load(open(f"{M}/model_index.json"))
sig = torch.tensor(mi["sample_sigmas"] + [0.0], dtype=torch.float32)
ts = torch.tensor([s * 1000.0 for s in mi["sample_sigmas"]], dtype=torch.float32)
SAVE = [0, 1, 3, 7, 15, 23, 31]

t0 = time.time()
tr = QwenImage21Transformer2DModel.from_pretrained(M, subfolder="transformer", torch_dtype=torch.bfloat16).eval()
for n_, mod_ in tr.named_children():
    if n_ != "transformer_blocks":
        mod_.float()
for b_ in tr.transformer_blocks:
    b_.register_forward_pre_hook(lambda m, a: (m.float(), None)[1])
    b_.register_forward_hook(lambda m, a, o: (m.to(torch.bfloat16), None)[1])
print(f"loaded turbo transformer in {time.time()-t0:.1f}s", flush=True)

caps = {}
def hook(i):
    def f(m, a, k, out):
        if i in SAVE:
            caps[i] = out.detach().clone()
    return f
for i, b in enumerate(tr.transformer_blocks):
    b.register_forward_hook(hook(i), with_kwargs=True)

W, H = 1920, 1088
img_shapes = [[(1, H // 16, W // 16)]]
ipm = torch.cat([I["image_pad_mask"], I["image_pad_mask"].new_ones(1, I["latents"].shape[1] // 4)], dim=1)
cache = QwenImage21KVCache(len(tr.transformer_blocks))

def fwd(lat, t, mode):
    caps.clear()
    t1 = time.time()
    with torch.no_grad():
        out = tr(
            hidden_states=lat.float(),
            timestep=(t.expand(1).to(torch.bfloat16) / 1000).float(),
            encoder_hidden_states=I["emb"].float(),
            encoder_hidden_states_mask=I["mask"],
            img_shapes=img_shapes,
            img_mask=ipm,
            kv_cache=cache,
            kv_cache_mode=mode,
            return_dict=False,
        )[0]
    print(f"{mode} t={float(t):.2f} {time.time()-t1:.1f}s", flush=True)
    return out[:, -lat.shape[1]:]

P = I["emb"].shape[1]
lat0 = I["latents"]
v0 = fwd(lat0, ts[0], "extract")
blocks0 = {i: c[:, P:].clone() for i, c in caps.items()}
text0 = {i: c[:, :P].clone() for i, c in caps.items() if i in (0, 31)}
lat1 = (lat0.float() + (sig[1] - sig[0]) * v0.float()).to(torch.bfloat16)
v1 = fwd(lat1, ts[1], "cached")
blocks1 = dict(caps)
vm = fwd(lat1, ts[4], "cached")
blocksm = dict(caps)
kv = {i: (cache.get_layer(i).get()) for i in (0, 31)}
torch.save(
    dict(
        name="moat", P=P, lat0=lat0, v0=v0, blocks0=blocks0, text0=text0,
        lat1=lat1, v1=v1, blocks1=blocks1, t1=ts[1],
        vm=vm, blocksm=blocksm, tm=ts[4], kv=kv,
        timesteps=ts, sigmas=sig,
    ),
    f"{OUT}/dit_moat_1920x1088.pt",
)
print("REF_TURBO_DIT_DONE", flush=True)
