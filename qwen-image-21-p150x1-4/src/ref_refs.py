#!/usr/bin/env python3
"""loa-qi21: CPU reference for REFERENCE-IMAGE conditioning (official diffusers QwenImage21Pipeline, host venv
/opt/ep3/qi21/venv). For one case (prompt + N condition images) it saves everything the card path has to match:
processor inputs, the vision tower outputs (merged + deepstack, per image), the mRoPE position ids, the prompt embeddings
(+ image_pad_mask), the VAE latents of the condition images, the start noise and schedule, and the DiT step-0 velocity
("extract" over [condition latents ; noise]) and a step-1 cached velocity.
Usage: ref_refs.py <case> [<case> ...]   (cases in cases.json next to this file) -> /opt/ep3/qi21/edit/ref/<case>.pt
Text encoder bf16 (as ref_enc.py), VAE fp32, transformer bf16 weights with fp32 math (as ref_dit.py)."""
import json, os, sys, time
import numpy as np, torch
from PIL import Image
from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel
from diffusers.utils.torch_utils import randn_tensor
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps, calculate_dimensions
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache
torch.set_num_threads(int(os.environ.get("NT", "8")))
M = "/opt/llm/hf/qwen-image-2.1"; OUT = "/mnt/nvme/qi21/edit/ref"; os.makedirs(OUT, exist_ok=True)
C = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases.json")))
cases = sys.argv[1:]
DIT = os.environ.get("DIT", "1") == "1"

t0 = time.time()
pipe = QwenImage21Pipeline.from_pretrained(M, transformer=None, torch_dtype=torch.bfloat16)
pipe.vae.to(torch.float32)
print(f"pipeline loaded {time.time()-t0:.0f}s", flush=True)
cap = {}
def pre_hook(mod, args, kwargs):
    cap.update({k: v for k, v in kwargs.items() if k in ("input_ids", "pixel_values", "image_grid_thw", "mm_token_type_ids", "attention_mask")})
pipe.text_encoder.register_forward_pre_hook(pre_hook, with_kwargs=True)

res = {}
for case in cases:
    c = C[case]; t1 = time.time()
    imgs = [Image.open(p) for p in c["images"]]
    R = c.get("ref_resolution", 1024); W, H = c["width"], c["height"]; steps = c.get("steps", 40)
    # == pipeline __call__ step 1 (one resize feeds the text encoder and the VAE)
    input_images, vae_images, sizes = [], [], []
    for img in imgs:
        if img.mode != "RGBA": img = img.convert("RGBA")
        iw, ih, _ = calculate_dimensions(R * R, img.size[0] / img.size[1])
        sizes.append((iw, ih))
        input_images.append(pipe.image_processor.resize(img, width=iw, height=ih))
        vae_images.append(pipe.image_processor.preprocess(img, width=iw, height=ih).unsqueeze(2))
    cap.clear()
    with torch.no_grad():
        emb, emask, ipm = pipe.encode_prompt(prompt=c["prompt"], image=input_images, device="cpu")
        ids = cap["input_ids"]; thw = cap["image_grid_thw"]; mm = cap.get("mm_token_type_ids")
        if mm is None: mm = (ids == pipe.text_encoder.config.image_token_id).int()
        pos, _ = pipe.text_encoder.model.get_rope_index(ids, mm, image_grid_thw=thw)
        vis = pipe.text_encoder.model.get_image_features(cap["pixel_values"], thw, return_dict=True)
        vis_merged = [v.float() for v in vis.pooler_output]
        vis_deep = [[d.float() for d in feat] for feat in vis.deepstack_features]   # [layer][image]
        te = time.time() - t1
        # == step 3: latents (condition images through the VAE encoder, argmax), noise
        lh, lw = 2 * (H // 32), 2 * (W // 32)
        g = torch.Generator("cpu").manual_seed(c.get("seed", 0))
        lat, _ = pipe.prepare_latents(None, 1, 64, H, W, torch.bfloat16, torch.device("cpu"), g)
        rl = []
        for vi in vae_images:   # VAE encoder in fp32 (the bf16 pipeline runs it in bf16), latents then bf16 like the pipeline's
            e = pipe._encode_vae_image(vi.float(), None)
            rl.append(pipe._pack_latents(e, 1, 64, e.shape[3], e.shape[4]))
        ref_lat = torch.cat(rl, dim=1).to(torch.bfloat16)
    img_shapes = [[*[(1, ih // 16, iw // 16) for iw, ih in sizes], (1, H // 16, W // 16)]]
    sig = np.linspace(1.0, 1 / steps, steps)
    mu = calculate_shift(lat.shape[1], pipe.scheduler.config.get("base_image_seq_len", 256), pipe.scheduler.config.get("max_image_seq_len", 4096),
                         pipe.scheduler.config.get("base_shift", 0.5), pipe.scheduler.config.get("max_shift", 1.15))
    ts, _ = retrieve_timesteps(pipe.scheduler, steps, "cpu", sigmas=sig, mu=mu)
    ipm_full = torch.cat([ipm, ipm.new_ones(1, lat.shape[1] // 4)], dim=1)
    d = dict(case=case, prompt=c["prompt"], images=c["images"], sizes=sizes, W=W, H=H, seed=c.get("seed", 0), input_ids=ids, image_grid_thw=thw,
             mm_token_type_ids=mm, position_ids=pos, emb=emb, emb_mask=emask, image_pad_mask=ipm, ipm_full=ipm_full, vis_merged=vis_merged,
             vis_deep=vis_deep, ref_lat=ref_lat, latents=lat, img_shapes=img_shapes, timesteps=ts.clone(), sigmas=pipe.scheduler.sigmas.clone(),
             mu=mu, input_images=[np.asarray(i) for i in input_images], enc_s=te)
    torch.save(d, f"{OUT}/{case}.pt")
    res[case] = d
    print(f"{case}: refs {len(imgs)} sizes {sizes} ids {ids.shape[1]} emb {tuple(emb.shape)} img slots {int(ipm.sum())} ref_lat {tuple(ref_lat.shape)} "
          f"lat {tuple(lat.shape)} mu {mu:.4f} enc {te:.0f}s total {time.time()-t1:.0f}s", flush=True)

if DIT:
    del pipe.text_encoder; pipe.text_encoder = None
    import gc; gc.collect()
    tr = QwenImage21Transformer2DModel.from_pretrained(M, subfolder="transformer", torch_dtype=torch.bfloat16).eval()
    for n_, mod_ in tr.named_children():
        if n_ != "transformer_blocks": mod_.float()
    for b_ in tr.transformer_blocks:
        b_.register_forward_pre_hook(lambda m, a: (m.float(), None)[1])
        b_.register_forward_hook(lambda m, a, o: (m.to(torch.bfloat16), None)[1])
    caps = {}
    SAVE = [0, 1, 15, 31]
    for i, b in enumerate(tr.transformer_blocks):
        b.register_forward_hook((lambda i: lambda m, a, k, out: caps.__setitem__(i, out.detach().clone()) if i in SAVE else None)(i), with_kwargs=True)
    for case, d in res.items():
        cache = QwenImage21KVCache(len(tr.transformer_blocks))
        def fwd(lat, t, mode):
            caps.clear(); t1 = time.time()
            x = torch.cat([d["ref_lat"], lat], dim=1)
            with torch.no_grad():
                out = tr(hidden_states=x.float(), timestep=(t.expand(1).to(torch.bfloat16) / 1000).float(), encoder_hidden_states=d["emb"].float(),
                         encoder_hidden_states_mask=d["emb_mask"], img_shapes=d["img_shapes"], img_mask=d["ipm_full"], kv_cache=cache, kv_cache_mode=mode,
                         return_dict=False)[0]
            print(f"{case} {mode} t={float(t):.2f} {time.time()-t1:.0f}s", flush=True)
            return out[:, -lat.shape[1]:]
        ts, sig = d["timesteps"], d["sigmas"]
        v0 = fwd(d["latents"], ts[0], "extract")
        N = d["latents"].shape[1]
        blocks0 = {i: c_[:, -N:].clone() for i, c_ in caps.items()}
        prefix0 = {i: c_[:, :-N].clone() for i, c_ in caps.items() if i in (0, 31)}
        lat1 = (d["latents"].float() + (sig[1] - sig[0]) * v0.float()).to(torch.bfloat16)
        v1 = fwd(lat1, ts[1], "cached")
        kv = {i: cache.get_layer(i).get() for i in (0, 31)}
        d.update(v0=v0, blocks0=blocks0, prefix0=prefix0, lat1=lat1, v1=v1, kv=kv)
        torch.save(d, f"{OUT}/{case}.pt")
print("DONE", flush=True)
