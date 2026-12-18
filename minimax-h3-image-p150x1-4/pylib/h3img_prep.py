# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3-Image host request preparation (T2I and multi-reference Edit).

Exact pure-PyTorch + transformers implementation of diffusers MiniMaxH3ImageModularPipeline:
  - Canvas resolution (`min_generation_area`, default 2048*2048; pass 1024 for exact small sizes)
  - Edit reference resizing (`bound_short_edge`: VAE 1024..2048, Vision 1024..1024, EXIF transpose)
  - Qwen3-VL text+vision encoding (layer 50 hidden state): supports Blackhole card (`--te-card`, `--vit-card`) or CPU
  - Image VAE reference encoding (for Edit): supports Blackhole card (`--venc-card`) or CPU fp32
  - Exact fp64 3-axis MM-RoPE packed layout (`[text | reference images | generated image]`)
  - Exact CPU noise draw + `t=0.999` reference noise mixing (float32)

Usage:
  python3 h3img_prep.py --prompt-file p.txt --width 4096 --height 4096 --seed 0 --out bundle.pt [--te-card]
  python3 h3img_prep.py --prompt-file p.txt --refs ref1.png --width 4096 --height 4096 --seed 0 --out bundle.pt \
                        [--te-card] [--vit-card] [--venc-card]
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import PIL.Image
from PIL import ImageOps
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3img_common import (  # noqa: E402
    FIXED_VALS, H3IMG_DIR, H3_TE_DIR, IMAGE_TAG, PIXEL_MEAN, PIXEL_STD,
    REFERENCE_NOISE_AUG, SIGMAS, TEXT_TAG, TIMESTEPS, StWeights, load_module,
)

ROPE_SPATIAL_SCALE = 32
PATCH_SIZE = (1, 2, 2)
VAE_RATIO = 16
CANVAS_MULTIPLE = 32
LATENT_CH = 24
MAX_SEQ_LEN = 4096


def get_image_canvas_size(height: int, width: int, min_generation_area: int, multiple: int = CANVAS_MULTIPLE):
    scale = max(1.0, math.sqrt(min_generation_area / (width * height)))
    return (
        max(multiple, round(height * scale / multiple) * multiple),
        max(multiple, round(width * scale / multiple) * multiple),
    )


def bound_short_edge(width: int, height: int, min_short_edge: int, max_short_edge: int, multiple: int = CANVAS_MULTIPLE):
    short_edge = min(width, height)
    if min_short_edge <= short_edge <= max_short_edge:
        return width, height
    scale = (min_short_edge if short_edge < min_short_edge else max_short_edge) / short_edge
    return (
        max(multiple, round(width * scale / multiple) * multiple),
        max(multiple, round(height * scale / multiple) * multiple),
    )


def patchify_latents(latents: torch.Tensor, patch_size=PATCH_SIZE) -> torch.Tensor:
    """(B, C, T, H, W) -> (B * num_patches, C * pt * ph * pw)."""
    pt, ph, pw = patch_size
    B, C, T, H, W = latents.shape
    latents = latents.reshape(B, C, T // pt, pt, H // ph, ph, W // pw, pw)
    latents = latents.permute(0, 2, 4, 6, 1, 3, 5, 7)
    return latents.reshape(-1, C * pt * ph * pw).contiguous()


def _spatial_position_grid(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    grid = np.linspace(left, left + ratio, dim // patch, endpoint=False) * ROPE_SPATIAL_SCALE
    return torch.from_numpy(grid).to(torch.float64)


def _frame_position_grid(latent_height: int, latent_width: int, patch_h: int = 2, patch_w: int = 2):
    sqrt_area = np.sqrt(latent_height * latent_width)
    hg = _spatial_position_grid(latent_height, patch_h, sqrt_area)
    wg = _spatial_position_grid(latent_width, patch_w, sqrt_area)
    grids = torch.meshgrid(hg, wg, indexing="ij")
    return torch.stack([g.reshape(-1) for g in grids], dim=-1)


def build_image_packed_sequence(text_token_tags, reference_grids, latent_height, latent_width):
    _, ph, pw = PATCH_SIZE
    num_text = int(text_token_tags.shape[0])
    num_ref = sum((h // ph) * (w // pw) for h, w in reference_grids)
    num_tgt = (latent_height // ph) * (latent_width // pw)
    seq_len = num_text + num_ref + num_tgt

    pos = torch.zeros(seq_len, 3, dtype=torch.float64)
    pos[:num_text, 0] = torch.arange(num_text, dtype=torch.float64)
    cursor = num_text
    rot_t = float(num_text)
    for h, w in reference_grids:
        n = (h // ph) * (w // pw)
        pos[cursor:cursor + n, 0] = rot_t
        pos[cursor:cursor + n, 1:] = _frame_position_grid(h, w, ph, pw)
        cursor += n
        rot_t += 1.0
    pos[cursor:, 0] = rot_t
    pos[cursor:, 1:] = _frame_position_grid(latent_height, latent_width, ph, pw)

    text_indices = torch.arange(num_text, dtype=torch.long)
    image_indices = torch.arange(num_text, seq_len, dtype=torch.long)
    token_tags = torch.empty(seq_len, dtype=torch.long)
    token_tags[text_indices] = text_token_tags.to(torch.long)
    token_tags[image_indices] = IMAGE_TAG
    return pos, token_tags, image_indices, text_indices, num_ref


def _split_tiles(length: int, tile_size: int = 256, min_overlap: int = 64, ratio: int = 16):
    if tile_size >= length:
        return [0], [length], []
    num_tiles = math.ceil(length / tile_size)
    while tile_size * num_tiles - min_overlap * (num_tiles - 1) - length < 0:
        num_tiles += 1
    overlaps = [min_overlap] * (num_tiles - 1)
    remaining = tile_size * num_tiles - sum(overlaps) - length
    for i in range(remaining // ratio):
        overlaps[i % (num_tiles - 1)] += ratio
    starts = [0]
    for i in range(num_tiles - 1):
        starts.append(starts[-1] + tile_size - overlaps[i])
    return starts, [tile_size] * num_tiles, overlaps


def _blend(a: torch.Tensor, b: torch.Tensor, blend_extent: int, dim: int) -> torch.Tensor:
    blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
    positions = torch.arange(blend_extent, device=b.device, dtype=b.dtype)
    shape = [1] * a.ndim
    shape[dim] = blend_extent
    wa = (1.0 - positions / blend_extent).view(shape)
    wb = (positions / blend_extent).view(shape)
    sa = [slice(None)] * a.ndim
    sa[dim] = slice(-blend_extent, None)
    sb = [slice(None)] * b.ndim
    sb[dim] = slice(0, blend_extent)
    blended = a[tuple(sa)] * wa + b[tuple(sb)] * wb
    if blend_extent == b.shape[dim]:
        return blended
    sr = [slice(None)] * b.ndim
    sr[dim] = slice(blend_extent, None)
    return torch.cat([blended, b[tuple(sr)]], dim=dim)


def _stitch_tiles(tiles, h_ov, w_ov):
    rows = []
    for i, row in enumerate(tiles):
        r = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = _blend(tiles[i - 1][j], tile, h_ov[i - 1], dim=-2)
            if j > 0:
                tile = _blend(row[j - 1], tile, w_ov[j - 1], dim=-1)
            if i < len(tiles) - 1:
                tile = tile[..., : -h_ov[i], :]
            if j < len(row) - 1:
                tile = tile[..., :, : -w_ov[j]]
            r.append(tile)
        rows.append(torch.cat(r, dim=-1))
    return torch.cat(rows, dim=-2)


def run_card_job(script_path: str, card: str, args_list: list[str], tag: str):
    """Run a single-card container job via /opt/h3img/scripts/run_card.sh."""
    cmd = ["/opt/h3img/scripts/run_card.sh", card, script_path, tag] + args_list
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"card job {tag} failed (rc={r.returncode}):\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r.stdout


def encode_text_and_vision(prompt: str, vision_images: list, te_card: bool, vit_card: bool, card: str, te_dtype=torch.float32):
    """Encode prompt (+ optional vision images) with Qwen3-VL-32B, returning (prompt_embeds [1, L, 5120], text_token_tags [L])."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    from transformers.models.qwen3_vl import modeling_qwen3_vl as mq

    t0 = time.time()
    tokenizer = Qwen2TokenizerFast.from_pretrained(os.path.join(H3IMG_DIR, "tokenizer"))
    processor = Qwen3VLProcessor.from_pretrained(os.path.join(H3IMG_DIR, "processor"))

    vision_kwargs = {}
    if vision_images:
        vision = processor.image_processor(images=vision_images, return_tensors="pt")
        merge_size = processor.image_processor.merge_size ** 2
        token_ids, token_tags = [], []
        for idx, grid in enumerate(vision["image_grid_thw"]):
            label_ids = tokenizer(f"Picture {idx + 1}: ", add_special_tokens=False)["input_ids"][:MAX_SEQ_LEN]
            vision_ids = (
                [tokenizer.convert_tokens_to_ids("<|vision_start|>")]
                + [tokenizer.convert_tokens_to_ids("<|image_pad|>")] * (int(grid.prod()) // merge_size)
                + [tokenizer.convert_tokens_to_ids("<|vision_end|>")]
            )
            token_ids += label_ids + vision_ids
            token_tags += [TEXT_TAG] * len(label_ids) + [IMAGE_TAG] * len(vision_ids)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"][:MAX_SEQ_LEN]
        token_ids += prompt_ids
        token_tags += [TEXT_TAG] * len(prompt_ids)
        vision_kwargs = {"pixel_values": vision["pixel_values"], "image_grid_thw": vision["image_grid_thw"]}
        text_token_tags = torch.tensor(token_tags, dtype=torch.long)
    else:
        token_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"][:MAX_SEQ_LEN]
        text_token_tags = torch.full((len(token_ids),), TEXT_TAG, dtype=torch.long)

    # Build lightweight Qwen3-VL shell (embeddings + optional vision + layer-streamed or card LM)
    cfg = AutoConfig.from_pretrained(H3_TE_DIR)
    cfg.text_config.num_hidden_layers = 51
    cfg._attn_implementation = "sdpa"
    cfg.text_config._attn_implementation = "sdpa"
    cfg.vision_config._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        te = Qwen3VLForConditionalGeneration(cfg)
    te.eval()
    W = StWeights("", root=H3_TE_DIR)
    lm = te.model.language_model
    load_module(lm.embed_tokens, W.prefix("model.language_model.embed_tokens.", te_dtype))
    load_module(lm.norm, W.prefix("model.language_model.norm.", te_dtype))
    if vision_images:
        load_module(te.model.visual, W.prefix("model.visual.", te_dtype), strict=False)

    stats = {"tokens": len(token_ids), "te_card": te_card, "vit_card": vit_card}
    ipc = "/dev/shm/h3img"
    os.makedirs(ipc, exist_ok=True)
    pid = os.getpid()

    if vision_images and vit_card:
        vis = te.model.visual
        def vit_fwd(hidden_states, grid_thw, **kwargs):
            interp_indices, interp_weights = mq.get_vision_interpolation_indices_and_weights(
                grid_thw, num_grid_per_side=vis.num_grid_per_side, mode=vis.interpolation_mode,
                align_corners=vis.interpolation_align_corners, spatial_merge_size=vis.config.spatial_merge_size,
                kwargs=kwargs)
            position_ids = mq.get_vision_position_ids(grid_thw, vis.spatial_merge_size, kwargs=kwargs)
            cu_seqlens, _ = mq.get_vision_attention_seqlens(grid_thw, vis.config, kwargs=kwargs)
            h = vis.patch_embed(hidden_states)
            pos = (vis.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)
            h = h + pos.to(h.dtype)
            cos, sin = vis.rotary_pos_emb(h, position_ids)
            h = h.reshape(h.shape[0], -1)
            req, resp = f"{ipc}/vit_{pid}_req.pt", f"{ipc}/vit_{pid}_resp.pt"
            torch.save({"h": h.float(), "cos": cos.reshape(h.shape[0], -1).float(),
                        "sin": sin.reshape(h.shape[0], -1).float(), "cu": cu_seqlens.cpu()}, req)
            t_v = time.time()
            run_card_job("/opt/h3img/pylib/h3_vit_tt.py", card, [req, resp], f"vit_{pid}")
            stats["vit_job_s"] = time.time() - t_v
            R = torch.load(resp)
            os.remove(req)
            os.remove(resp)
            stats["vit_load_s"] = R["load_s"]
            stats["vit_run_s"] = R["run_s"]
            out = R["out"]
            dt = next(vis.merger.parameters()).dtype
            deep = [vis.deepstack_merger_list[j](out[li].to(dt)) for j, li in enumerate(vis.deepstack_visual_indexes)]
            last = out[max(out)].to(dt)
            merged = vis.merger(last)
            return mq.BaseModelOutputWithDeepstackFeatures(last_hidden_state=last, pooler_output=merged, deepstack_features=deep)
        vis.forward = vit_fwd

    if te_card:
        from transformers.modeling_outputs import BaseModelOutputWithPast
        def lm_fwd(input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                   use_cache=None, visual_pos_masks=None, deepstack_visual_embeds=None, **kw):
            if inputs_embeds is None:
                inputs_embeds = lm.embed_tokens(input_ids)
            L = inputs_embeds.shape[1]
            if position_ids is None:
                position_ids = torch.arange(L).view(1, 1, -1).expand(4, 1, -1)
            elif position_ids.ndim == 2:
                position_ids = position_ids[None].expand(4, position_ids.shape[0], -1)
            if position_ids.ndim == 3 and position_ids.shape[0] == 4:
                position_ids = position_ids[1:]
            cos, sin = lm.rotary_emb(inputs_embeds, position_ids)
            ds = []
            if deepstack_visual_embeds is not None:
                for e in deepstack_visual_embeds:
                    d = torch.zeros(L, inputs_embeds.shape[-1])
                    d[visual_pos_masks[0]] = e.float()
                    ds.append(d)
            req, resp = f"{ipc}/te_{pid}_req.pt", f"{ipc}/te_{pid}_resp.pt"
            torch.save({"h": inputs_embeds[0].float(), "cos": cos[0].float(), "sin": sin[0].float(), "deepstack": ds}, req)
            t_c = time.time()
            run_card_job("/opt/h3img/pylib/h3_te_tt.py", card, [req, resp, "--cache", "/mnt/nvme/h3/cache/te"], f"te_{pid}")
            stats["te_job_s"] = time.time() - t_c
            R = torch.load(resp)
            os.remove(req)
            os.remove(resp)
            stats["te_load_s"] = R["load_s"]
            stats["te_run_s"] = R["run_s"]
            h50 = R["h50"][None].to(inputs_embeds.dtype)
            hs = tuple([None] * 50 + [h50])
            return BaseModelOutputWithPast(last_hidden_state=h50, hidden_states=hs)
        lm.forward = lm_fwd
    else:
        def pre(i):
            def hook(mod, args, kwargs=None):
                load_module(mod, W.prefix(f"model.language_model.layers.{i}.", te_dtype))
            return hook
        def post(i):
            def hook(mod, args, out):
                mod.to("meta")
                if i % 10 == 0 or i == 50:
                    print(f"[te-cpu] layer {i}/50 ({time.time() - t0:.1f}s)", flush=True)
                return out
            return hook
        for i, layer in enumerate(lm.layers):
            layer.register_forward_pre_hook(pre(i))
            layer.register_forward_hook(post(i))

    input_ids = torch.tensor([token_ids], dtype=torch.long)
    mm_token_type_ids = torch.tensor(processor.create_mm_token_type_ids([token_ids]), dtype=torch.long)
    vk = {k: (v.to(te_dtype) if k.startswith("pixel_") else v) for k, v in vision_kwargs.items()}
    with torch.no_grad():
        outputs = te(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            mm_token_type_ids=mm_token_type_ids,
            use_cache=False,
            output_hidden_states=True,
            logits_to_keep=1,
            **vk,
        )
    prompt_embeds = outputs.hidden_states[50].to(torch.bfloat16).contiguous()
    stats["te_total_s"] = time.time() - t0
    W.drop_cache()
    return prompt_embeds, text_token_tags, stats


def encode_references_vae(ref_images: list, gen: torch.Generator, venc_card: bool, card: str):
    """Encode Edit reference PIL images through AutoencoderKLMiniMaxH3Image encoder."""
    vcfg = json.load(open(os.path.join(H3IMG_DIR, "vae_diffusers", "config.json")))
    latents_mean = torch.tensor(vcfg["latents_mean"], dtype=torch.float32).view(1, -1, 1, 1)
    latents_std = torch.tensor(vcfg["latents_std"], dtype=torch.float32).view(1, -1, 1, 1)
    pixel_mean = torch.tensor(PIXEL_MEAN, dtype=torch.float32).view(1, -1, 1, 1)
    pixel_std = torch.tensor(PIXEL_STD, dtype=torch.float32).view(1, -1, 1, 1)

    W = StWeights("vae_diffusers")
    qc_w = W.get("quant_conv.weight").float()  # [48, 48, 1, 1, 1]
    qc_b = W.get("quant_conv.bias").float()
    ipc = "/dev/shm/h3img"
    os.makedirs(ipc, exist_ok=True)
    pid = os.getpid()

    cpu_enc = None
    if not venc_card:
        from h3img_ref import build_cpu_vae_encoder
        cpu_enc = build_cpu_vae_encoder(W)

    ref_latents = []
    t0 = time.time()
    for idx, img in enumerate(ref_images):
        px = torch.from_numpy(np.array(img)).permute(2, 0, 1)[None]
        px = px[..., : px.shape[-2] // VAE_RATIO * VAE_RATIO, : px.shape[-1] // VAE_RATIO * VAE_RATIO]
        px = (px.float().div(255.0) - pixel_mean) / pixel_std
        H, Wd = px.shape[-2], px.shape[-1]
        yi, yl, yo = _split_tiles(H, 256, 64, VAE_RATIO)
        xi, xl, xo = _split_tiles(Wd, 256, 64, VAE_RATIO)
        tiles, pos = [], []
        for a, (ip, il) in enumerate(zip(yi, yl)):
            for b, (jp, jl) in enumerate(zip(xi, xl)):
                tiles.append(px[0, :, ip:ip + il, jp:jp + jl])
                pos.append((a, b))
        if venc_card:
            req, resp = f"{ipc}/venc_{pid}_{idx}_req.pt", f"{ipc}/venc_{pid}_{idx}_resp.pt"
            torch.save({"tiles": torch.stack(tiles)}, req)
            run_card_job("/opt/h3img/pylib/h3img_venc_tt.py", card, [req, resp], f"venc_{pid}_{idx}")
            out = torch.load(resp)["out"]  # [N, 48, h/16, w/16] fp32
            os.remove(req)
            os.remove(resp)
        else:
            with torch.no_grad():
                out = torch.cat([cpu_enc(t[None, :, None])[:, :, -1] for t in tiles], dim=0)
        rows = [[None] * len(xi) for _ in yi]
        for (a, b), o in zip(pos, out):
            # quant_conv is 1x1x1 conv3d
            q = F.conv3d(o[None, :, None], qc_w, qc_b)[:, :, -1]
            rows[a][b] = q
        moments = _stitch_tiles(rows, [o // VAE_RATIO for o in yo], [o // VAE_RATIO for o in xo])
        mean, logvar = moments.chunk(2, dim=1)
        logvar = torch.clamp(logvar, -30.0, 20.0)
        std = torch.exp(0.5 * logvar)
        sample = mean + std * torch.randn(mean.shape, generator=gen, dtype=torch.float32)
        lat = sample.to(torch.float16).float()
        lat = lat[..., : lat.shape[-2] // 2 * 2, : lat.shape[-1] // 2 * 2]
        ref_latents.append((lat - latents_mean) / latents_std)
    return ref_latents, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--width", type=int, default=4096)
    ap.add_argument("--height", type=int, default=4096)
    ap.add_argument("--min-area", type=int, default=2048 * 2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--refs", default=None, help="comma-separated reference image paths for Edit")
    ap.add_argument("--out", required=True)
    ap.add_argument("--card", default="0", help="card index for TE/ViT/Venc card jobs")
    ap.add_argument("--te-card", action="store_true")
    ap.add_argument("--vit-card", action="store_true")
    ap.add_argument("--venc-card", action="store_true")
    ap.add_argument("--embeds", default=None, help="reuse prompt_embeds + text_token_tags from an earlier bundle")
    ap.add_argument("--te-dtype", default="fp32")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("H3_THREADS", "16")))

    prompt = args.prompt if args.prompt is not None else open(args.prompt_file).read().strip()
    t0 = time.time()

    # 1. Canvas resolution
    out_h, out_w = args.height, args.width
    canvas_h, canvas_w = get_image_canvas_size(out_h, out_w, args.min_area, CANVAS_MULTIPLE)
    lat_h, lat_w = canvas_h // VAE_RATIO, canvas_w // VAE_RATIO

    # 2. Optional reference images (Edit)
    ref_images, vision_images = [], []
    if args.refs:
        for p in args.refs.split(","):
            im = ImageOps.exif_transpose(PIL.Image.open(p.strip())).convert("RGB")
            rsz = bound_short_edge(*im.size, 1024, 2048, CANVAS_MULTIPLE)
            ref_images.append(im if im.size == rsz else im.resize(rsz, PIL.Image.Resampling.LANCZOS))
            vsz = bound_short_edge(*im.size, 1024, 1024, CANVAS_MULTIPLE)
            vision_images.append(im if im.size == vsz else im.resize(vsz, PIL.Image.Resampling.LANCZOS))

    # 3. Text (+ vision) encoder
    if args.embeds:
        eb = torch.load(args.embeds)
        prompt_embeds = eb["prompt_embeds"]
        text_token_tags = eb["text_token_tags"]
        te_stats = {"reused_from": args.embeds}
    else:
        te_dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.te_dtype]
        prompt_embeds, text_token_tags, te_stats = encode_text_and_vision(
            prompt, vision_images, args.te_card, args.vit_card, args.card, te_dtype=te_dt
        )

    # 4. Generator (exact diffusers draw order: VAE posterior sample -> target noise -> ref noise)
    gen = torch.Generator("cpu").manual_seed(args.seed)
    ref_latents = []
    venc_s = 0.0
    if ref_images:
        ref_latents, venc_s = encode_references_vae(ref_images, gen, args.venc_card, args.card)

    # 5. Packed sequence layout
    ref_grids = [tuple(r.shape[-2:]) for r in ref_latents]
    pos_ids, token_tags, image_indices, text_indices, num_ref_rows = build_image_packed_sequence(
        text_token_tags, ref_grids, lat_h, lat_w
    )

    # 6. Initial noise draw & reference noise_aug mixing
    tgt_noise = torch.randn((1, LATENT_CH, 1, lat_h, lat_w), generator=gen, dtype=torch.float32)
    latents = patchify_latents(tgt_noise)
    if ref_latents:
        t_ref = torch.tensor(REFERENCE_NOISE_AUG, dtype=torch.float32)
        cond_rows = []
        for rl in ref_latents:
            rn = torch.randn(rl.shape, generator=gen, dtype=torch.float32)
            noised = t_ref * rl.float() + (1.0 - t_ref) * rn
            cond_rows.append(patchify_latents(noised[:, :, None]))
        latents = torch.cat([torch.cat(cond_rows, dim=0), latents], dim=0)

    # 7. Fixed 6-step row_timestep_plan (indices into FIXED_VALS[0..6])
    seq_len = int(image_indices.numel() + text_indices.numel())
    plan = []
    for step_idx in range(len(TIMESTEPS)):
        # In FIXED_VALS: index step_idx is TIMESTEPS[step_idx], index 6 is REFERENCE_NOISE_AUG (0.999)
        row_vidx = torch.full((seq_len,), step_idx, dtype=torch.long)
        if num_ref_rows > 0:
            row_vidx[image_indices[:num_ref_rows]] = 6
        plan.append(row_vidx)

    # 8. Pre-apply context_embedder + cond proj_in from cached io_small.pt (if present)
    io_path = "/mnt/nvme/h3img/cache/io_small.pt"
    text_emb = None
    cond_emb = None
    if os.path.exists(io_path):
        io = torch.load(io_path)
        with torch.no_grad():
            text_emb = F.linear(prompt_embeds[0].to(io["ctx_w"].dtype), io["ctx_w"], io["ctx_b"]).to(torch.bfloat16)
            if num_ref_rows > 0:
                cond_emb = F.linear(latents[:num_ref_rows].float(), io["pin_w"], io["pin_b"]).to(torch.bfloat16)

    bundle = dict(
        prompt=prompt,
        seed=args.seed,
        refs=args.refs,
        workflow="edit" if ref_images else "t2i",
        height=canvas_h,
        width=canvas_w,
        output_height=out_h,
        output_width=out_w,
        latent_height=lat_h,
        latent_width=lat_w,
        prompt_embeds=prompt_embeds,
        text_token_tags=text_token_tags,
        text_emb=text_emb,
        cond_emb=cond_emb,
        latents=latents,  # [num_ref_rows + num_tgt_rows, 96] fp32
        num_reference_rows=num_ref_rows,
        token_tags=token_tags,
        position_ids=pos_ids,
        image_indices=image_indices,
        text_indices=text_indices,
        plan=plan,  # list of 6 tensors [seq_len] indexing FIXED_VALS (0..5 = step, 6 = 0.999)
        sigmas=SIGMAS.clone(),
        timesteps=TIMESTEPS.clone(),
        te_stats=te_stats,
        venc_s=venc_s,
        prep_s=time.time() - t0,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(bundle, args.out)
    print(f"PREP_DONE {args.out} workflow={bundle['workflow']} canvas={canvas_w}x{canvas_h} "
          f"Nv={latents.shape[0] - num_ref_rows} Nref={num_ref_rows} Ntxt={text_indices.numel()} "
          f"S={seq_len} prep_s={bundle['prep_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
