# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3-Image 2D ViT VAE Decoder on 1/2/4 Blackhole p150a cards.

Architecture (AutoencoderKLMiniMaxH3Image.decoder):
  - 24 ViT blocks, 16 heads x 64 dim (DIM=1024), SwiGLU FF=4096, LayerScale (scale1, scale2).
  - 2-axis (h, w) RoPE on first 32 of 64 head channels (theta=100.0, rope_dim_ratio=0.5).
  - 4 register tokens + 1 all-zero cls token appended at position (0, 0) -> 261 tokens per 256x256 tile (padded to 288).
  - Exact `post_quant_conv` (Conv2d 24->24 k=1) folded into `decoder.proj_in` (24->1024) in fp64->fp32.
  - Batched tile decoding (`--batch 16` default -> M = 4608, saturates Blackhole FPU) + zero-CCL multi-card
    parallel tile decoding (`--cards 0,3,1,2`).

Usage:
  python3 h3img_vae_tt.py --bundle b.pt --latents lat.pt --out out.png [--cards 0,3,1,2] [--batch 16] [--fast]
  python3 h3img_vae_tt.py --ref-tile vaeref.pt [--fast] [--batch 1]
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import PIL.Image
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3img_common import H3IMG_DIR, PIXEL_MEAN, PIXEL_STD, StWeights, pcc, relerr  # noqa: E402

import ttnn  # noqa: E402
from models.tt_dit.utils.mochi import get_rot_transformation_mat  # noqa: E402
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu  # noqa: E402

DIM, NH, HD, NL, NREG = 1024, 16, 64, 24, 4
ROT = 32
FF = 4096
PS = 16
TILE, TILE_OV = 256, 64


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _perm():
    p = torch.arange(HD)
    p[0:ROT:2] = torch.arange(ROT // 2)
    p[1:ROT:2] = torch.arange(ROT // 2, ROT)
    return p


PERM = _perm()


def _split_tiles(length, tile_size=TILE, min_overlap=TILE_OV):
    if tile_size >= length:
        return [0], [length], []
    num_tiles = math.ceil(length / tile_size)
    while tile_size * num_tiles - min_overlap * (num_tiles - 1) - length < 0:
        num_tiles += 1
    overlaps = [min_overlap] * (num_tiles - 1)
    remaining = tile_size * num_tiles - sum(overlaps) - length
    for i in range(remaining // PS):
        overlaps[i % (num_tiles - 1)] += PS
    starts = [0]
    for i in range(num_tiles - 1):
        starts.append(starts[-1] + tile_size - overlaps[i])
    return starts, [tile_size] * num_tiles, overlaps


def _blend(a, b, blend_extent, dim):
    blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
    pos = torch.arange(blend_extent, dtype=b.dtype)
    shape = [1] * a.ndim
    shape[dim] = blend_extent
    wa = (1.0 - pos / blend_extent).view(shape)
    wb = (pos / blend_extent).view(shape)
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


def rope_2d_tables(h, w, theta=100.0):
    """Build interleaved cos/sin [S, 64] for a (h, w) latent tile + 4 reg + 1 cls tokens."""
    inv = 1.0 / (theta ** torch.arange(0, 1, 4.0 / ROT, dtype=torch.float32))  # len 8
    grids = [2.0 * (torch.arange(0.5, sz, dtype=torch.float32) / sz) - 1.0 for sz in (h, w)]
    pos = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 1)  # [h*w, 2]
    pos = torch.cat([pos, torch.zeros((NREG + 1, 2), dtype=torch.float32)], dim=0)  # [S, 2]
    ang = (2.0 * math.pi * pos[:, :, None] * inv[None, None, :]).flatten(1, 2)  # [S, 16]
    S = ang.shape[0]
    cos = torch.ones(S, HD, dtype=torch.float32)
    sin = torch.zeros(S, HD, dtype=torch.float32)
    c, s = ang.cos(), ang.sin()
    cos[:, 0:ROT:2] = c
    cos[:, 1:ROT:2] = c
    sin[:, 0:ROT:2] = s
    sin[:, 1:ROT:2] = s
    return cos, sin


class ImgVitDecoderTT:
    def __init__(self, dev, cache, fast=True, fidelity="lofi", batch_size=16):
        self.dev = dev
        self.fast = fast
        self.batch_size = max(1, int(batch_size))
        W = StWeights("vae_diffusers")
        self.W = W
        os.makedirs(cache, exist_ok=True)
        arch = dev.arch()
        self.grid = dev.compute_with_storage_grid_size()
        fid_map = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}
        mfid = fid_map[fidelity] if fast else ttnn.MathFidelity.HiFi4
        wd = ttnn.bfloat8_b if fast else ttnn.bfloat16
        bf = ttnn.bfloat16

        self.ck_hi = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        self.ck_norm = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=False,
        )
        self.ck_mm = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=mfid, math_approx_mode=False,
            fp32_dest_acc_en=not fast, packer_l1_acc=True,
        )
        self.ck_sdpa = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=mfid, math_approx_mode=False, fp32_dest_acc_en=False,
        )
        self.sdpa_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.grid,
            q_chunk_size=128, k_chunk_size=256 if fast else 128, exp_approx_mode=False,
        )
        self.trans = ttnn.from_torch(
            get_rot_transformation_mat(), dtype=bf, layout=ttnn.TILE_LAYOUT, device=dev
        )

        def tt(name, make, dtype):
            path = os.path.join(cache, f"{name}.{str(dtype).split('.')[-1]}.tensorbin")
            if os.path.exists(path):
                return ttnn.load_tensor(path, device=dev)
            t = ttnn.from_torch(make(), dtype=dtype, layout=ttnn.TILE_LAYOUT)
            ttnn.dump_tensor(path, t)
            return ttnn.to_device(t, dev)

        # Fold post_quant_conv (24->24) into decoder.proj_in (24->1024) in fp64 -> fp32 (bit-exact!)
        pqc_w = W.get("post_quant_conv.weight").double().view(24, 24)
        pqc_b = W.get("post_quant_conv.bias").double().view(24)
        pin_w = W.get("decoder.proj_in.weight").double()  # [1024, 24]
        pin_b = W.get("decoder.proj_in.bias").double()    # [1024]
        eff_w = (pin_w @ pqc_w).float()                   # [1024, 24]
        eff_b = (pin_b + pin_w @ pqc_b).float()           # [1024]
        self.pin_w_host = eff_w
        self.pin_b_host = eff_b
        self.reg_host = W.get("decoder.register_tokens").float()[0]  # [4, 1024]

        g = lambda k: W.get("decoder." + k).float()
        self.blocks = []
        s_dt = bf if fast else ttnn.float32
        for i in range(NL):
            p = f"transformer_blocks.{i}."

            def qkv_w(p=p):
                q = g(p + "attn.to_q.weight").view(NH, HD, DIM)[:, PERM].reshape(DIM, DIM)
                k = g(p + "attn.to_k.weight").view(NH, HD, DIM)[:, PERM].reshape(DIM, DIM)
                return torch.cat([q, k, g(p + "attn.to_v.weight")], 0).T.contiguous()

            def qkv_b(p=p):
                q = g(p + "attn.to_q.bias").view(NH, HD)[:, PERM].reshape(-1)
                k = g(p + "attn.to_k.bias").view(NH, HD)[:, PERM].reshape(-1)
                return torch.cat([q, k, g(p + "attn.to_v.bias")]).reshape(1, -1)

            self.blocks.append(dict(
                qkv_w=tt(f"v{i}.qkv_w", qkv_w, wd),
                qkv_b=tt(f"v{i}.qkv_b", qkv_b, bf),
                out_w=tt(f"v{i}.out_w", lambda p=p: g(p + "attn.to_out.0.weight").T.contiguous(), wd),
                out_b=tt(f"v{i}.out_b", lambda p=p: g(p + "attn.to_out.0.bias").reshape(1, -1), bf),
                ff1_w=tt(f"v{i}.ff1_w", lambda p=p: prepare_for_fused_swiglu(
                    g(p + "ff.net.0.proj.weight").T.contiguous(), ndev=1), wd),
                ff1_b=tt(f"v{i}.ff1_b", lambda p=p: prepare_for_fused_swiglu(
                    g(p + "ff.net.0.proj.bias").reshape(1, -1), ndev=1), bf),
                ff2_w=tt(f"v{i}.ff2_w", lambda p=p: g(p + "ff.net.2.weight").T.contiguous(), wd),
                ff2_b=tt(f"v{i}.ff2_b", lambda p=p: g(p + "ff.net.2.bias").reshape(1, -1), bf),
                n1=tt(f"v{i}.n1", lambda p=p: g(p + "norm1.weight").reshape(1, -1), bf),
                n2=tt(f"v{i}.n2", lambda p=p: g(p + "norm2.weight").reshape(1, -1), bf),
                s1=tt(f"v{i}.s1", lambda p=p: g(p + "scale1").reshape(1, -1), s_dt),
                s2=tt(f"v{i}.s2", lambda p=p: g(p + "scale2").reshape(1, -1), s_dt),
            ))
        self.no_w = tt("v.no_w", lambda: g("norm_out.weight").reshape(1, -1), bf)
        self.no_b = tt("v.no_b", lambda: g("norm_out.bias").reshape(1, -1), bf)
        self.po_w = tt("v.po_w", lambda: g("proj_out.weight").T.contiguous(), bf)
        self.po_b = tt("v.po_b", lambda: g("proj_out.bias").reshape(1, -1), bf)
        self._rope_cache = {}

    def _get_rope(self, h, w):
        key = (h, w)
        if key not in self._rope_cache:
            S = h * w + NREG + 1
            Sp = (S + 31) // 32 * 32
            cos, sin = rope_2d_tables(h, w)
            cp = torch.ones(Sp, HD)
            sp = torch.zeros(Sp, HD)
            cp[:S], sp[:S] = cos, sin
            c_dev = ttnn.from_torch(cp.view(1, 1, Sp, HD), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
            s_dev = ttnn.from_torch(sp.view(1, 1, Sp, HD), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
            cu = ttnn.from_torch(torch.tensor([0, S, Sp], dtype=torch.int32), dtype=ttnn.uint32,
                                 layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
            self._rope_cache[key] = (S, Sp, c_dev, s_dev, cu)
        return self._rope_cache[key]

    def _mm_cfg(self, M):
        Mt = (M + 31) // 32
        mb = 8 if Mt >= 64 else (4 if Mt >= 16 else 2)
        return ttnn.MinimalMatmulConfig(
            M_block_size=mb, K_block_size=8, N_block_size=8,
            subblock_h=2, subblock_w=4, compute_with_storage_grid_size=self.grid,
        )

    def _block_fast(self, b, h, cos, sin, cu, B, Sp, cfg_mm):
        bf, bf8 = ttnn.bfloat16, ttnn.bfloat8_b
        hn = ttnn.experimental.dit_rms_norm_unary_fused(
            h, weight=b["n1"], epsilon=1e-5, compute_kernel_config=self.ck_norm
        )
        qkv = ttnn.experimental.minimal_matmul(
            hn, b["qkv_w"], bias_tensor=b["qkv_b"], config=cfg_mm,
            compute_kernel_config=self.ck_mm, dtype=bf,
        )
        ttnn.deallocate(hn)
        qkv_b = ttnn.reshape(qkv, (B, 1, Sp, 3 * DIM)) if B > 1 else qkv
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv_b, num_heads=NH, num_kv_heads=NH, transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.deallocate(qkv_b)
        q2 = ttnn.experimental.dit_rms_norm_unary_fused(q, epsilon=1e-5, compute_kernel_config=self.ck_norm)
        k2 = ttnn.experimental.dit_rms_norm_unary_fused(k, epsilon=1e-5, compute_kernel_config=self.ck_norm)
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        q3 = ttnn.experimental.rotary_embedding_llama(q2, cos, sin, self.trans, compute_kernel_config=self.ck_hi)
        k3 = ttnn.experimental.rotary_embedding_llama(k2, cos, sin, self.trans, compute_kernel_config=self.ck_hi)
        ttnn.deallocate(q2)
        ttnn.deallocate(k2)
        qb, kb, vb = ttnn.typecast(q3, bf8), ttnn.typecast(k3, bf8), ttnn.typecast(v, bf8)
        for t in (q3, k3, v):
            ttnn.deallocate(t)
        o = ttnn.transformer.scaled_dot_product_attention(
            qb, kb, vb, is_causal=False, cu_window_seqlens=cu,
            program_config=self.sdpa_cfg, compute_kernel_config=self.ck_sdpa,
        )
        for t in (qb, kb, vb):
            ttnn.deallocate(t)
        o2_b = ttnn.experimental.nlp_concat_heads(o, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(o)
        o2 = ttnn.reshape(o2_b, (1, 1, B * Sp, DIM)) if B > 1 else o2_b
        a = ttnn.experimental.minimal_matmul(
            o2, b["out_w"], bias_tensor=b["out_b"], config=cfg_mm, compute_kernel_config=self.ck_mm, dtype=bf
        )
        ttnn.deallocate(o2_b)
        h2 = ttnn.addcmul(h, a, b["s1"])
        ttnn.deallocate(a)
        ttnn.deallocate(h)

        hn = ttnn.experimental.dit_rms_norm_unary_fused(
            h2, weight=b["n2"], epsilon=1e-5, compute_kernel_config=self.ck_norm
        )
        f = ttnn.experimental.minimal_matmul(
            hn, b["ff1_w"], bias_tensor=b["ff1_b"], config=cfg_mm,
            compute_kernel_config=self.ck_mm, dtype=bf8, fuse_swiglu=True,
        )
        ttnn.deallocate(hn)
        f2 = ttnn.experimental.minimal_matmul(
            f, b["ff2_w"], bias_tensor=b["ff2_b"], config=cfg_mm, compute_kernel_config=self.ck_mm, dtype=bf
        )
        ttnn.deallocate(f)
        h3 = ttnn.addcmul(h2, f2, b["s2"])
        ttnn.deallocate(f2)
        ttnn.deallocate(h2)
        return h3

    def decode_tiles_batch(self, tiles_z: list[torch.Tensor]) -> list[torch.Tensor]:
        """Decode a batch of equal-shape [24, h, w] latent tiles -> list of [3, h*16, w*16] fp32 RGB tiles."""
        B = len(tiles_z)
        h, w = tiles_z[0].shape[-2], tiles_z[0].shape[-1]
        S, Sp, cos, sin, cu = self._get_rope(h, w)
        npix = h * w
        # Host proj_in + register + cls + pad to Sp (tiny: 256*24*1024 -> <0.1ms!)
        x_host = torch.zeros((B, Sp, DIM), dtype=torch.float32)
        for bi, z in enumerate(tiles_z):
            zt = z.permute(1, 2, 0).reshape(npix, 24).float()
            x_host[bi, :npix] = zt @ self.pin_w_host.T + self.pin_b_host
            x_host[bi, npix : npix + NREG] = self.reg_host
            # cls token at npix + NREG is already 0

        dt_res = ttnn.bfloat16 if self.fast else ttnn.float32
        x = ttnn.from_torch(
            x_host.reshape(1, 1, B * Sp, DIM), dtype=dt_res, layout=ttnn.TILE_LAYOUT, device=self.dev
        )
        cfg_mm = self._mm_cfg(B * Sp)
        for blk in self.blocks:
            x = self._block_fast(blk, x, cos, sin, cu, B, Sp, cfg_mm)
        # Final LayerNorm + proj_out
        xn = ttnn.layer_norm(x, epsilon=1e-5, weight=self.no_w, bias=self.no_b, compute_kernel_config=self.ck_norm)
        ttnn.deallocate(x)
        y = ttnn.linear(xn, self.po_w, bias=self.po_b, dtype=ttnn.bfloat16, compute_kernel_config=self.ck_hi)
        ttnn.deallocate(xn)
        out = ttnn.to_torch(y).reshape(B, Sp, 3 * PS * PS)[:, :npix].float()
        ttnn.deallocate(y)
        res = []
        for bi in range(B):
            img = out[bi].view(h, w, 3, PS, PS).permute(2, 0, 3, 1, 4).contiguous().reshape(3, h * PS, w * PS)
            res.append(img)
        return res


def _worker_decode(args):
    card_id, in_npy, out_npy, cache_dir, fast, fidelity, batch_size = args
    os.environ["TT_VISIBLE_DEVICES"] = str(card_id)
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=32768)
    try:
        t0 = time.time()
        dec = ImgVitDecoderTT(dev, cache_dir, fast=fast, fidelity=fidelity, batch_size=batch_size)
        t_load = time.time() - t0
        t1 = time.time()
        arr = np.load(in_npy)  # [N, 24, h, w] float32
        tiles = [torch.from_numpy(arr[i]) for i in range(arr.shape[0])]
        outs = []
        for s0 in range(0, len(tiles), batch_size):
            outs.extend(dec.decode_tiles_batch(tiles[s0 : s0 + batch_size]))
        out_arr = torch.stack(outs, dim=0).numpy()  # [N, 3, h*16, w*16] float32
        np.save(out_npy, out_arr)
        t_run = time.time() - t1
        return card_id, out_npy, t_load, t_run
    finally:
        ttnn.close_mesh_device(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=None)
    ap.add_argument("--latents", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ref-tile", default=None)
    ap.add_argument("--cache", default="/mnt/nvme/h3img/cache/vae_bf8")
    ap.add_argument("--fast", action="store_true", default=True)
    ap.add_argument("--no-fast", dest="fast", action="store_false")
    ap.add_argument("--fidelity", default="lofi")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--cards", default="0")
    args = ap.parse_args()

    if args.ref_tile:
        R = torch.load(args.ref_tile)
        dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=32768)
        try:
            t0 = time.time()
            dec = ImgVitDecoderTT(dev, args.cache, fast=args.fast, fidelity=args.fidelity, batch_size=1)
            t1 = time.time()
            # Warmup + timed
            rgb = dec.decode_tiles_batch([R["z"][0]])[0]
            t2 = time.time()
            rgb2 = dec.decode_tiles_batch([R["z"][0]])[0]
            t3 = time.time()
            ref = R["rgb"][0].float()
            print("VAE_TILE_PCC", json.dumps(dict(
                pcc=round(pcc(rgb2, ref), 6), rel=round(relerr(rgb2, ref), 5),
                load_s=round(t1 - t0, 2), cold_s=round(t2 - t1, 3), warm_s=round(t3 - t2, 4),
            )), flush=True)
        finally:
            ttnn.close_mesh_device(dev)
        return

    b = torch.load(args.bundle)
    L = torch.load(args.latents)
    t0 = time.time()
    nc = int(b["num_reference_rows"])
    rows = L["latents"][nc:].float()
    lh, lw = int(b["latent_height"]), int(b["latent_width"])
    z = rows.reshape(1, lh // 2, lw // 2, 24, 2, 2).permute(0, 3, 1, 4, 2, 5).contiguous().reshape(1, 24, lh, lw)

    vcfg = json.load(open(os.path.join(H3IMG_DIR, "vae_diffusers", "config.json")))
    lmean = torch.tensor(vcfg["latents_mean"], dtype=torch.float32).view(1, 24, 1, 1)
    lstd = torch.tensor(vcfg["latents_std"], dtype=torch.float32).view(1, 24, 1, 1)
    z = z * lstd + lmean

    H, Wd = lh * PS, lw * PS
    yi, yl, yo = _split_tiles(H, TILE, TILE_OV)
    xi, xl, xo = _split_tiles(Wd, TILE, TILE_OV)
    all_tiles = []
    grid_pos = []
    for a, (ip, il) in enumerate(zip(yi, yl)):
        for c, (jp, jl) in enumerate(zip(xi, xl)):
            tile = z[0, :, ip // PS : (ip + il) // PS, jp // PS : (jp + jl) // PS].contiguous()
            grid_pos.append((a, c))
            all_tiles.append((len(all_tiles), tile))

    cards = [c.strip() for c in args.cards.split(",") if c.strip()]
    log(f"[vae] {Wd}x{H} -> {len(yi)}x{len(xi)}={len(all_tiles)} tiles across cards={cards} batch={args.batch}")
    pid = os.getpid()
    shm_dir = "/dev/shm/h3img_vae"
    os.makedirs(shm_dir, exist_ok=True)
    if len(cards) == 1:
        dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=32768)
        try:
            t_l0 = time.time()
            dec = ImgVitDecoderTT(dev, args.cache, fast=args.fast, fidelity=args.fidelity, batch_size=args.batch)
            t_load = time.time() - t_l0
            t_r0 = time.time()
            out_map = {}
            by_shape = {}
            for idx, z in all_tiles:
                by_shape.setdefault(tuple(z.shape), []).append((idx, z))
            for _, group in by_shape.items():
                for s0 in range(0, len(group), args.batch):
                    chunk = group[s0 : s0 + args.batch]
                    rgbs = dec.decode_tiles_batch([z for _, z in chunk])
                    for (idx, _), rgb in zip(chunk, rgbs):
                        out_map[idx] = rgb
            t_run = time.time() - t_r0
        finally:
            ttnn.close_mesh_device(dev)
        card_stats = {cards[0]: {"load_s": round(t_load, 2), "run_s": round(t_run, 2)}}
    else:
        shards = [all_tiles[i :: len(cards)] for i in range(len(cards))]
        job_args = []
        tmp_files = []
        for i, c in enumerate(cards):
            in_p = f"{shm_dir}/in_{pid}_{c}.npy"
            out_p = f"{shm_dir}/out_{pid}_{c}.npy"
            np.save(in_p, torch.stack([z for _, z in shards[i]], dim=0).numpy())
            tmp_files.extend([in_p, out_p])
            job_args.append((c, in_p, out_p, args.cache, args.fast, args.fidelity, args.batch))
        ctx = mp.get_context("spawn")
        with ctx.Pool(len(cards)) as pool:
            results = pool.map(_worker_decode, job_args)
        out_map = {}
        card_stats = {}
        for i, (cid, out_p, tl, tr) in enumerate(results):
            arr = np.load(out_p)
            for j, (idx, _) in enumerate(shards[i]):
                out_map[idx] = torch.from_numpy(arr[j].copy())
            card_stats[cid] = {"load_s": round(tl, 2), "run_s": round(tr, 2)}
        for fp in tmp_files:
            try:
                os.remove(fp)
            except OSError:
                pass

    t_st = time.time()
    rows_grid = [[None] * len(xi) for _ in yi]
    for idx, (a, c) in enumerate(grid_pos):
        rows_grid[a][c] = out_map[idx]
    img = _stitch_tiles(rows_grid, yo, xo)  # [3, H, W]
    pmean = torch.tensor(PIXEL_MEAN, dtype=torch.float32).view(3, 1, 1)
    pstd = torch.tensor(PIXEL_STD, dtype=torch.float32).view(3, 1, 1)
    img = (img.float() * pstd + pmean).clamp(0.0, 1.0)
    # Exact diffusers uint8 truncation before optional resize
    arr = (img * 255.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 2, 0).numpy()
    pil = PIL.Image.fromarray(arr, mode="RGB")
    oh, ow = int(b.get("output_height", H)), int(b.get("output_width", Wd))
    if (oh, ow) != (H, Wd):
        pil = pil.resize((ow, oh), PIL.Image.Resampling.LANCZOS)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pil.save(args.out, compress_level=1)
    dt = time.time() - t0
    stats = dict(out=args.out, size=f"{ow}x{oh}", canvas=f"{Wd}x{H}", tiles=len(all_tiles),
                 cards=cards, batch=args.batch, card_stats=card_stats,
                 stitch_save_s=round(time.time() - t_st, 2), total_s=round(dt, 2))
    json.dump(stats, open(args.out + ".vae.json", "w"), indent=1)
    log("VAE_DONE", json.dumps(stats))


if __name__ == "__main__":
    main()
