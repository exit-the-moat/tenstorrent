"""Layer-streamed Qwen3-VL-32B conditioner for MiniMax H3 on the host CPU.

Only the first 51 decoder layers are built (H3 reads hidden_states[50], the pre-norm output of layer 50; 51 layers
keep that state pre-norm). Every decoder layer is materialised from the safetensors just before it runs (fp32 by
default) and dropped back to meta after, so the peak RAM is the embeddings + one layer (~6 GB) instead of 67 GB.
"""
import os
import time

import torch
from accelerate import init_empty_weights
from transformers import AutoConfig, Qwen3VLForConditionalGeneration

from h3_common import StWeights, load_module

TE_LAYERS = 51


def build_streamed_te(dtype=torch.float32, with_visual=False, verbose=True):
    cfg = AutoConfig.from_pretrained(os.path.join(os.environ.get("H3_DIR", "/opt/llm/hf/minimax-h3"), "text_encoder"))
    cfg.text_config.num_hidden_layers = TE_LAYERS
    cfg._attn_implementation = "sdpa"
    cfg.text_config._attn_implementation = "sdpa"
    cfg.vision_config._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        te = Qwen3VLForConditionalGeneration(cfg)
    te.eval()
    W = StWeights("text_encoder")
    lm = te.model.language_model
    load_module(lm.embed_tokens, W.prefix("model.language_model.embed_tokens.", dtype))
    load_module(lm.norm, W.prefix("model.language_model.norm.", dtype))
    if with_visual:
        load_module(te.model.visual, W.prefix("model.visual.", dtype), strict=False)
    # lm_head stays on meta (never used)
    stats = {"layer_s": 0.0, "load_s": 0.0}

    def pre(i):
        def hook(mod, args, kwargs=None):
            t0 = time.time()
            load_module(mod, W.prefix(f"model.language_model.layers.{i}.", dtype))
            stats["load_s"] += time.time() - t0
            stats["t0"] = time.time()
        return hook

    def post(i):
        def hook(mod, args, out):
            stats["layer_s"] += time.time() - stats["t0"]
            mod.to("meta")
            if verbose and (i % 10 == 0 or i == TE_LAYERS - 1):
                print(f"[te] layer {i} done, load {stats['load_s']:.1f}s compute {stats['layer_s']:.1f}s", flush=True)
            return out
        return hook

    for i, layer in enumerate(lm.layers):
        layer.register_forward_pre_hook(pre(i))
        layer.register_forward_hook(post(i))
    te._h3_stats = stats
    te._h3_weights = W
    return te


def attach_card_te(te, workdir="/mnt/nvme/h3/w", tag="te"):
    """Card mode: replace the language model forward by one card job (h3_te_tt.py) that runs layers 0..49.
    Embeddings, vision tower, M-RoPE tables and deepstack features stay on the host (HF code)."""
    import subprocess
    from transformers.modeling_outputs import BaseModelOutputWithPast

    lm = te.model.language_model

    def fwd(input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None, use_cache=None,
            visual_pos_masks=None, deepstack_visual_embeds=None, **kw):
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
        os.makedirs("/dev/shm/h3", exist_ok=True)
        req = os.path.join("/dev/shm/h3", f"{tag}_req.pt")
        resp = os.path.join("/dev/shm/h3", f"{tag}_resp.pt")
        if os.path.exists(resp):
            os.remove(resp)
        torch.save({"h": inputs_embeds[0].float(), "cos": cos[0].float(), "sin": sin[0].float(), "deepstack": ds}, req)
        t0 = time.time()
        env = dict(os.environ, SCRIPT="/mnt/nvme/h3/pylib/h3_te_tt.py")
        r = subprocess.run([os.path.join(workdir, "job.sh"), tag, "3600", "--", req, resp], cwd=workdir, env=env,
                           capture_output=True, text=True)
        te._h3_stats["card_job_s"] = time.time() - t0
        if not os.path.exists(resp):
            raise RuntimeError("card TE failed: " + r.stdout[-2000:] + r.stderr[-2000:])
        R = torch.load(resp)
        te._h3_stats.update(card_load_s=R["load_s"], card_run_s=R["run_s"])
        h50 = R["h50"][None].to(inputs_embeds.dtype)
        hs = tuple([None] * 50 + [h50])
        return BaseModelOutputWithPast(last_hidden_state=h50, hidden_states=hs)

    lm.forward = fwd
    return te


def attach_card_vision(te, workdir="/mnt/nvme/h3/w", ipc="/dev/shm/h3", tag="vit"):
    """Card mode for the Qwen3-VL vision tower: the 27 blocks run on the card (h3_vit_tt.py, one job); patch embed,
    position embedding, rotary tables, cu_seqlens and the patch mergers stay on the host (HF code)."""
    import subprocess
    from transformers.models.qwen3_vl import modeling_qwen3_vl as mq

    vis = te.model.visual
    os.makedirs(ipc, exist_ok=True)

    def fwd(hidden_states, grid_thw, **kwargs):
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
        req, resp = os.path.join(ipc, f"{tag}_req.pt"), os.path.join(ipc, f"{tag}_resp.pt")
        if os.path.exists(resp):
            os.remove(resp)
        torch.save({"h": h.float(), "cos": cos.reshape(h.shape[0], -1).float(), "sin": sin.reshape(h.shape[0], -1).float(),
                    "cu": cu_seqlens.cpu()}, req)
        t0 = time.time()
        env = dict(os.environ, SCRIPT="/mnt/nvme/h3/pylib/h3_vit_tt.py")
        r = subprocess.run([os.path.join(workdir, "job.sh"), tag, "3600", "--", req, resp], cwd=workdir, env=env,
                           capture_output=True, text=True)
        te._h3_stats["vit_job_s"] = time.time() - t0
        if not os.path.exists(resp):
            raise RuntimeError("card vision tower failed: " + r.stdout[-2000:] + r.stderr[-2000:])
        R = torch.load(resp)
        os.remove(req)
        te._h3_stats.update(vit_load_s=R["load_s"], vit_run_s=R["run_s"])
        out = R["out"]
        dt = next(vis.merger.parameters()).dtype
        deep = [vis.deepstack_merger_list[j](out[li].to(dt)) for j, li in enumerate(vis.deepstack_visual_indexes)]
        last = out[max(out)].to(dt)
        merged = vis.merger(last)
        return mq.BaseModelOutputWithDeepstackFeatures(last_hidden_state=last, pooler_output=merged,
                                                       deepstack_features=deep)

    vis.forward = fwd
    return te


def attach_card_vae_encoder(vae, workdir="/mnt/nvme/h3/w", ipc="/dev/shm/h3", tag="venc"):
    """Card mode for the single-frame reference VAE encode: diffusers' tiling/stitching and quant_conv stay on the
    host; all tiles of one image go to the card in one job (h3_venc_tt.py)."""
    import subprocess
    os.makedirs(ipc, exist_ok=True)
    orig = vae._encode_clip
    stats = {"jobs": 0, "tiles": 0, "job_s": 0.0, "run_s": 0.0}
    vae._h3_venc_stats = stats

    def enc_clip(x):
        if x.shape[2] != 1 or not vae.use_tiling:
            return orig(x)
        H, Wd = x.shape[-2], x.shape[-1]
        yi, yl, yo = vae._split_tiles(H, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height)
        xi, xl, xo = vae._split_tiles(Wd, vae.tile_sample_min_width, vae.tile_sample_min_overlap_width)
        tiles, pos = [], []
        for a, (ip, il) in enumerate(zip(yi, yl)):
            for b, (jp, jl) in enumerate(zip(xi, xl)):
                tiles.append(x[0, :, 0, ip:ip + il, jp:jp + jl].float())
                pos.append((a, b))
        shapes = {tuple(t.shape) for t in tiles}
        if len(shapes) != 1:
            return orig(x)
        req, resp = os.path.join(ipc, f"{tag}_req.pt"), os.path.join(ipc, f"{tag}_resp.pt")
        if os.path.exists(resp):
            os.remove(resp)
        torch.save({"tiles": torch.stack(tiles)}, req)
        t0 = time.time()
        env = dict(os.environ, SCRIPT="/mnt/nvme/h3/pylib/h3_venc_tt.py")
        r = subprocess.run([os.path.join(workdir, "job.sh"), tag, "3600", "--", req, resp], cwd=workdir, env=env,
                           capture_output=True, text=True)
        stats["job_s"] += time.time() - t0
        if not os.path.exists(resp):
            raise RuntimeError("card VAE encoder failed: " + r.stdout[-2000:] + r.stderr[-2000:])
        R = torch.load(resp)
        os.remove(req)
        stats["jobs"] += 1
        stats["tiles"] += len(tiles)
        stats["run_s"] += R["run_s"]
        out = R["out"].to(next(vae.quant_conv.parameters()).dtype)
        rows = [[None] * len(xi) for _ in yi]
        for (a, b), o in zip(pos, out):
            rows[a][b] = vae.quant_conv(o[None, :, None])
        ly = [ov // vae.spatial_compression_ratio for ov in yo]
        lx = [ov // vae.spatial_compression_ratio for ov in xo]
        return vae._stitch_tiles(rows, ly, lx)

    vae._encode_clip = enc_clip
    return vae
