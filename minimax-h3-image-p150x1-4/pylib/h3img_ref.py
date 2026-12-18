# SPDX-License-Identifier: Apache-2.0
"""Exact block-streamed CPU reference for MiniMax-H3-Image DiT + 2D ViT Image VAE (for PCC gates).

Streams one block at a time from transformer_diffusers (peaks ~4 GB RAM instead of 66 GB) and dumps:
  - Per-block inputs/outputs (`in{k}`, `out{k}`) for selected blocks
  - Step-0 exact velocity (`v`)
  - Exact CPU FP32 VAE decode for a single 256x256 tile (`--vae-tile`)

Usage:
  python3 h3img_ref.py dit --bundle small.pt --out refdump.pt [--step 0] [--blocks 50] [--dump-blocks 0,1,2,25,49]
  python3 h3img_ref.py vae-tile --out vaeref.pt [--seed 0]
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3img_adaln_cache import get_timestep_embedding  # noqa: E402
from h3img_common import FIXED_VALS, H3IMG_DIR, MODALITY_NUM, StWeights  # noqa: E402


def _rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-5) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y.to(dt)


def _apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rot = cos.shape[-1]
    xr, xp = x[..., :rot], x[..., rot:]
    c = cos.to(x.dtype)[None, :, None, :]
    s = sin.to(x.dtype)[None, :, None, :]
    x1, x2 = xr.chunk(2, dim=-1)
    xrot = torch.cat((-x2, x1), dim=-1)
    return torch.cat((xr * c + xrot * s, xp), dim=-1).contiguous()


def _dit_rope(position_ids: torch.Tensor, rope_freq_dim: int = 16, theta: float = 10000.0):
    inv = 1.0 / (theta ** (torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32) / (2 * rope_freq_dim)))
    pos = position_ids.to(torch.float32)
    f = pos.unsqueeze(-1) * inv.view(1, 1, -1)
    ft, fh, fw = f.unbind(dim=1)
    f = torch.cat((ft, fh, fw), dim=-1)
    f = torch.cat((f, f), dim=-1)
    return f.cos(), f.sin()


def _swiglu(x: torch.Tensor, w_proj: torch.Tensor, b_proj: torch.Tensor | None = None) -> torch.Tensor:
    y = F.linear(x, w_proj, b_proj)
    # diffusers FeedForward activation_fn="swiglu" -> GEGLU/SwiGLU: SwiGLU splits (x, gate) and returns x * silu(gate)
    # Let's match diffusers SwiGLU exact split: x1, x2 = y.chunk(2, dim=-1); return x1 * F.silu(x2)
    x1, x2 = y.chunk(2, dim=-1)
    return x1 * F.silu(x2)


def _attn_block(h: torch.Tensor, W: StWeights, prefix: str, rope, nh: int = 56, hd: int = 128,
                eps: float = 1e-5, dtype: torch.dtype = torch.float32):
    q = F.linear(h, W.get(prefix + "attn.to_q.weight").to(dtype)).unflatten(-1, (nh, hd))
    k = F.linear(h, W.get(prefix + "attn.to_k.weight").to(dtype)).unflatten(-1, (nh, hd))
    v = F.linear(h, W.get(prefix + "attn.to_v.weight").to(dtype)).unflatten(-1, (nh, hd))
    q = _rms_norm(q, W.get(prefix + "attn.norm_q.weight").to(dtype), eps)
    k = _rms_norm(k, W.get(prefix + "attn.norm_k.weight").to(dtype), eps)
    if rope is not None:
        q = _apply_rotary_emb(q, *rope)
        k = _apply_rotary_emb(k, *rope)
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=False)
    o = o.transpose(1, 2).flatten(2, 3)
    return F.linear(o, W.get(prefix + "attn.to_out.0.weight").to(dtype))


def run_dit_ref(bundle_path: str, out_path: str, step: int = 0, nblocks: int = 50,
                dump_blocks=(0, 1, 2, 25, 49), dtype=torch.float32):
    t0 = time.time()
    b = torch.load(bundle_path)
    W = StWeights("transformer_diffusers")

    pos_ids = b["position_ids"]
    rope = _dit_rope(pos_ids)
    seq_len = pos_ids.shape[0]

    # 1. Input projections
    img_emb = F.linear(b["latents"][None].float(), W.get("proj_in.weight").float(), W.get("proj_in.bias").float())
    txt_emb = F.linear(b["prompt_embeds"].to(dtype), W.get("context_embedder.weight").to(dtype),
                       W.get("context_embedder.bias").to(dtype))
    # 2. Token refiner (2 blocks + final_norm)
    for r in range(2):
        p = f"token_refiner.refiner_blocks.{r}."
        n1 = _rms_norm(txt_emb, W.get(p + "norm1.weight").to(dtype))
        txt_emb = txt_emb + _attn_block(n1, W, p, None, dtype=dtype)
        n2 = _rms_norm(txt_emb, W.get(p + "norm2.weight").to(dtype))
        f1 = _swiglu(n2, W.get(p + "ff.net.0.proj.weight").to(dtype))
        txt_emb = txt_emb + F.linear(f1, W.get(p + "ff.net.2.weight").to(dtype))
    txt_emb = _rms_norm(txt_emb, W.get("token_refiner.final_norm.weight").to(dtype))

    h = torch.zeros((1, seq_len, 5376), dtype=dtype)
    h.index_copy_(1, b["text_indices"], txt_emb)
    h.index_copy_(1, b["image_indices"], img_emb.to(dtype))

    # 3. Timesteps
    row_vidx = b["plan"][step]
    uniq_v, tidx = torch.unique(row_vidx, sorted=True, return_inverse=True)
    ts = FIXED_VALS[uniq_v]
    t_sin = get_timestep_embedding(ts, 256)
    temb = F.linear(
        F.silu(F.linear(t_sin, W.get("time_embedder.linear_1.weight").float(), W.get("time_embedder.linear_1.bias").float())),
        W.get("time_embedder.linear_2.weight").float(), W.get("time_embedder.linear_2.bias").float()
    )
    adaln_idx = tidx * MODALITY_NUM + b["token_tags"]

    dump = {"step": step, "dtype": str(dtype), "txt_refined": txt_emb.float().clone()}
    dump_set = set(dump_blocks)

    # 4. 50 blocks streamed
    for k in range(nblocks):
        if k in dump_set:
            dump[f"in{k}"] = h.float().clone()
        p = f"transformer_blocks.{k}."
        aw = W.get(p + "adaln_proj.linear.weight").to(dtype)
        ab = W.get(p + "adaln_proj.linear.bias").to(dtype)
        mods = F.linear(F.silu(temb).to(dtype), aw, ab).view(-1, 6 * 5376).chunk(6, dim=-1)
        sh1, sc1, g1, sh2, sc2, g2 = mods

        res = h
        hn = _rms_norm(h, W.get(p + "norm1.weight").to(dtype))
        hn = hn * (1.0 + sc1.index_select(0, adaln_idx)) + sh1.index_select(0, adaln_idx)
        h = res + g1.index_select(0, adaln_idx) * _attn_block(hn, W, p, rope, dtype=dtype)

        res = h
        hn = _rms_norm(h, W.get(p + "norm2.weight").to(dtype))
        hn = hn * (1.0 + sc2.index_select(0, adaln_idx)) + sh2.index_select(0, adaln_idx)
        f1 = _swiglu(hn, W.get(p + "ff.net.0.proj.weight").to(dtype))
        h = res + g2.index_select(0, adaln_idx) * F.linear(f1, W.get(p + "ff.net.2.weight").to(dtype))

        if k in dump_set:
            dump[f"out{k}"] = h.float().clone()
        if (k + 1) % 10 == 0 or k in dump_set:
            print(f"[ref-dit] block {k + 1}/{nblocks} ({time.time() - t0:.1f}s)", flush=True)

    # 5. norm_out + pdd_proj_out[step]
    no_w = W.get("norm_out.linear.weight").to(dtype)
    no_b = W.get("norm_out.linear.bias").to(dtype)
    nsh, nsc = F.linear(F.silu(temb).to(dtype), no_w, no_b).chunk(2, dim=-1)
    h = _rms_norm(h, W.get("norm_out.norm.weight").to(dtype))
    h = h * (1.0 + nsc.index_select(0, tidx)) + nsh.index_select(0, tidx)
    pw = W.get(f"pdd_proj_out.{step}.weight").float()
    pb = W.get(f"pdd_proj_out.{step}.bias").float()
    v = F.linear(h.float(), pw, pb).index_select(1, b["image_indices"])[0]
    dump["v"] = v.float()
    dump["latents"] = b["latents"].float()
    W.drop_cache()
    torch.save(dump, out_path)
    print(f"REF_DIT_DONE {out_path} v={tuple(v.shape)} in {time.time() - t0:.1f}s", flush=True)


def run_vae_tile_ref(out_path: str, seed: int = 0):
    """Exact CPU FP32 reference for one 16x16 latent tile -> 256x256 RGB tile of AutoencoderKLMiniMaxH3Image."""
    t0 = time.time()
    W = StWeights("vae_diffusers")
    gen = torch.Generator("cpu").manual_seed(seed)
    z = torch.randn((1, 24, 16, 16), generator=gen, dtype=torch.float32)

    # post_quant_conv (Conv2d 24->24 k=1)
    h = F.conv2d(z, W.get("post_quant_conv.weight").float(), W.get("post_quant_conv.bias").float())
    h = h.permute(0, 2, 3, 1).reshape(1, 256, 24)
    h = F.linear(h, W.get("decoder.proj_in.weight").float(), W.get("decoder.proj_in.bias").float())
    reg = W.get("decoder.register_tokens").float()
    cls = torch.zeros_like(h[:, :1, :])
    h = torch.cat([h, reg, cls], dim=1)  # [1, 261, 1024]

    # 2-axis RoPE (dim=32, num_axes=2, theta=100.0)
    inv_freq = 1.0 / (100.0 ** torch.arange(0, 1, 4.0 / 32.0, dtype=torch.float32))
    grids = [2.0 * (torch.arange(0.5, 16, dtype=torch.float32) / 16) - 1.0 for _ in (16, 16)]
    pos = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 1).unsqueeze(0)
    pos = torch.cat([pos, torch.zeros((1, 5, 2), dtype=torch.float32)], dim=1)
    ang = 2.0 * math.pi * pos[:, :, :, None] * inv_freq[None, None, None, :]
    ang = ang.flatten(2, 3).tile(2).unsqueeze(2)  # [1, 261, 1, 32]
    cos, sin = ang.cos(), ang.sin()

    for i in range(24):
        p = f"decoder.transformer_blocks.{i}."
        hn = _rms_norm(h, W.get(p + "norm1.weight").float(), 1e-5)
        q = F.linear(hn, W.get(p + "attn.to_q.weight").float(), W.get(p + "attn.to_q.bias").float()).unflatten(2, (16, 64))
        k = F.linear(hn, W.get(p + "attn.to_k.weight").float(), W.get(p + "attn.to_k.bias").float()).unflatten(2, (16, 64))
        v = F.linear(hn, W.get(p + "attn.to_v.weight").float(), W.get(p + "attn.to_v.bias").float()).unflatten(2, (16, 64))
        q = _rms_norm(q, None, 1e-5)
        k = _rms_norm(k, None, 1e-5)
        # Rotate first 32 channels
        qr, qp = q[..., :32], q[..., 32:]
        kr, kp = k[..., :32], k[..., 32:]
        q1, q2 = qr.chunk(2, dim=-1)
        k1, k2 = kr.chunk(2, dim=-1)
        q = torch.cat([qr * cos + torch.cat([-q2, q1], dim=-1) * sin, qp], dim=-1)
        k = torch.cat([kr * cos + torch.cat([-k2, k1], dim=-1) * sin, kp], dim=-1)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).flatten(2, 3)
        o = F.linear(o, W.get(p + "attn.to_out.0.weight").float(), W.get(p + "attn.to_out.0.bias").float())
        h = h + o * W.get(p + "scale1").float()

        hn = _rms_norm(h, W.get(p + "norm2.weight").float(), 1e-5)
        f = _swiglu(hn, W.get(p + "ff.net.0.proj.weight").float(), W.get(p + "ff.net.0.proj.bias").float())
        f = F.linear(f, W.get(p + "ff.net.2.weight").float(), W.get(p + "ff.net.2.bias").float())
        h = h + f * W.get(p + "scale2").float()

    h = F.layer_norm(h, (1024,), W.get("decoder.norm_out.weight").float(), W.get("decoder.norm_out.bias").float(), 1e-5)
    h = F.linear(h, W.get("decoder.proj_out.weight").float(), W.get("decoder.proj_out.bias").float())
    h = h[:, :256, :].view(1, 16, 16, 3, 16, 16).permute(0, 3, 1, 4, 2, 5).contiguous().reshape(1, 3, 256, 256)
    torch.save({"z": z, "rgb": h}, out_path)
    print(f"REF_VAE_TILE_DONE {out_path} rgb={tuple(h.shape)} in {time.time() - t0:.1f}s", flush=True)


def build_cpu_vae_encoder(W: StWeights):
    """Exact CPU FP32 causal 3D CNN encoder (for single-frame Edit references when not using --venc-card)."""
    class CausalConv3d(nn.Module):
        def __init__(self, w, b, stride=(1, 1, 1), sp=0, tp=0):
            super().__init__()
            self.w, self.b, self.stride, self.sp, self.tp = w, b, stride, sp, tp
        def forward(self, x):
            if self.sp > 0:
                x = F.pad(x, (self.sp, self.sp, self.sp, self.sp, 0, 0), mode="reflect")
            if self.tp > 0:
                x = F.pad(x, (0, 0, 0, 0, self.tp, 0), mode="constant")
            return F.conv3d(x, self.w, self.b, stride=self.stride)

    def gn(x, w, b):
        B, C, T, H, Wd = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(B * T, C, 1, H, Wd)
        x = F.group_norm(x, 32, w, b, 1e-6)
        return x.view(B, T, C, H, Wd).permute(0, 2, 1, 3, 4).contiguous()

    g = lambda k: W.get("encoder." + k).float()
    ch = (128, 256, 256, 512, 512, 1024)
    sd = (2, 2, 2, 2, 1, 1)
    td = (1, 2, 2, 1, 1, 1)

    def enc_fn(x):
        x = CausalConv3d(g("conv_in.weight"), g("conv_in.bias"), sp=1, tp=2)(x)
        cin = ch[0]
        for i, co in enumerate(ch):
            for j in range(2):
                p = f"down_blocks.{i}.resnets.{j}."
                ci = cin if j == 0 else co
                res = x
                x = F.silu(gn(x, g(p + "norm1.weight"), g(p + "norm1.bias")))
                x = CausalConv3d(g(p + "conv1.weight"), g(p + "conv1.bias"), sp=1, tp=2)(x)
                x = F.silu(gn(x, g(p + "norm2.weight"), g(p + "norm2.bias")))
                x = CausalConv3d(g(p + "conv2.weight"), g(p + "conv2.bias"), sp=1, tp=2)(x)
                if ci != co:
                    res = CausalConv3d(g(p + "conv_shortcut.weight"), g(p + "conv_shortcut.bias"))(res)
                x = res + x
            if sd[i] * td[i] > 1:
                p = f"down_blocks.{i}.downsamplers.0.conv."
                if sd[i] == 2:
                    x = F.pad(x, (0, 1, 0, 1, 0, 0), mode="reflect")
                x = CausalConv3d(g(p + "weight"), g(p + "bias"), stride=(td[i], sd[i], sd[i]), tp=2)(x)
            cin = co
        x = F.silu(gn(x, g("norm_out.weight"), g("norm_out.bias")))
        return CausalConv3d(g("conv_out.weight"), g("conv_out.bias"), sp=1, tp=2)(x)
    return enc_fn


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dit")
    d.add_argument("--bundle", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--step", type=int, default=0)
    d.add_argument("--blocks", type=int, default=50)
    d.add_argument("--dump-blocks", default="0,1,2,25,49")
    d.add_argument("--dtype", default="fp32")
    v = sub.add_parser("vae-tile")
    v.add_argument("--out", required=True)
    v.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("H3_THREADS", "16")))
    if args.cmd == "dit":
        dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
        db = [int(x) for x in args.dump_blocks.split(",") if x.strip()]
        run_dit_ref(args.bundle, args.out, step=args.step, nblocks=args.blocks, dump_blocks=db, dtype=dt)
    else:
        run_vae_tile_ref(args.out, seed=args.seed)


if __name__ == "__main__":
    main()
