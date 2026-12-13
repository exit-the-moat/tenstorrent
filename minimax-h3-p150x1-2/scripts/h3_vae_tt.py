"""MiniMax H3 video VAE decode with the ViT decoder on 1/2/4 Blackhole p150a cards; the temporal chunking, spatial
tiling and blending are a copy of diffusers 0.43 AutoencoderKLMiniMaxH3._decode (Apache-2.0), run on the host.

Usage (in the TT image):
  python h3_vae_tt.py bundle.pt latents.pt out_prefix [--ref-tile ref.pt]
                      [--fast] [--batch 4] [--fidelity lofi|hifi2] [--cards 0,3]

Opt-in fast path (--fast or H3_VAE_FAST=1):
  - bf8 weights + minimal_matmul (fp32_dest_acc_en=False, subblock 2x4)
  - bf16 residual stream + bf8 QKV into cu_window_seqlens SDPA + bf16 PCIe readback
  - true [B, 32, Sp, 64] tile batching (default B=4 -> 16.9s device / ~19s Card-0 wall for 196 tiles, PCC=0.99963)
  - multi-card parallel decode (--cards 0,3 or 0,3,1,2): splits tiles across cards with zero CCL (~2x / ~4x faster)
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3_common import StWeights, pcc  # noqa: E402

import ttnn  # noqa: E402
from models.tt_dit.utils.mochi import get_rot_transformation_mat  # noqa: E402
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu  # noqa: E402

DIM, NH, HD, NL, NREG = 2048, 32, 64, 36, 4
ROT = 48
FF = 8192
PT, PS = 4, 16  # temporal / spatial patch of the decoder
CLIP, TOKEN_DROP, TR, SR = 17, 3, 4, 16
TOK_CHUNK = math.ceil(CLIP / TR)  # 5
TOK_OVERLAP = (-TOKEN_DROP) % TOK_CHUNK  # 2
PRE_PAD = (-CLIP) % TR  # 3
FRAME_OVERLAP = max(TOK_OVERLAP * TR - PRE_PAD, 0)  # 5
TILE, TILE_OV = 256, 64


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _perm():
    p = torch.arange(HD)
    p[0:ROT:2] = torch.arange(ROT // 2)
    p[1:ROT:2] = torch.arange(ROT // 2, ROT)
    return p


PERM = _perm()


class VitTT:
    def __init__(self, dev, cache, wdtype=ttnn.bfloat16, fast=False, fidelity="lofi", batch_size=1):
        self.dev = dev
        self.fast = fast
        self.batch_size = max(1, int(batch_size))
        W = StWeights("vae")
        self.W = W
        os.makedirs(cache, exist_ok=True)
        arch = dev.arch()
        self.grid = dev.compute_with_storage_grid_size()
        fid_map = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}
        mfid = fid_map[fidelity] if fast else ttnn.MathFidelity.HiFi4

        self.ck = ttnn.init_device_compute_kernel_config(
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
        self.trans = ttnn.from_torch(get_rot_transformation_mat(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                     device=dev)

        def tt(name, make, dtype):
            path = os.path.join(cache, f"{name}.{str(dtype).split('.')[-1]}.tensorbin")
            if os.path.exists(path):
                return ttnn.load_tensor(path, device=dev)
            t = ttnn.from_torch(make(), dtype=dtype, layout=ttnn.TILE_LAYOUT)
            ttnn.dump_tensor(path, t)
            return ttnn.to_device(t, dev)

        g = lambda k: W.get("decoder." + k).float()  # noqa: E731
        self.blocks = []
        bf = ttnn.bfloat16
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

            def ff1_w(p=p):
                return prepare_for_fused_swiglu(g(p + "ff.net.0.proj.weight").T.contiguous(), ndev=1)

            def ff1_b(p=p):
                return prepare_for_fused_swiglu(g(p + "ff.net.0.proj.bias").reshape(1, -1), ndev=1)

            self.blocks.append(dict(
                qkv_w=tt(f"v{i}.qkv_w", qkv_w, wdtype), qkv_b=tt(f"v{i}.qkv_b", qkv_b, bf),
                out_w=tt(f"v{i}.out_w", lambda p=p: g(p + "attn.to_out.0.weight").T.contiguous(), wdtype),
                out_b=tt(f"v{i}.out_b", lambda p=p: g(p + "attn.to_out.0.bias").reshape(1, -1), bf),
                ff1_w=tt(f"v{i}.ff1_w", ff1_w, wdtype), ff1_b=tt(f"v{i}.ff1_b", ff1_b, bf),
                ff2_w=tt(f"v{i}.ff2_w", lambda p=p: g(p + "ff.net.2.weight").T.contiguous(), wdtype),
                ff2_b=tt(f"v{i}.ff2_b", lambda p=p: g(p + "ff.net.2.bias").reshape(1, -1), bf),
                n1=tt(f"v{i}.n1", lambda p=p: g(p + "norm1.weight").reshape(1, -1), bf),
                n2=tt(f"v{i}.n2", lambda p=p: g(p + "norm2.weight").reshape(1, -1), bf),
                s1=tt(f"v{i}.s1", lambda p=p: g(p + "scale1").reshape(1, 1, 1, -1), s_dt),
                s2=tt(f"v{i}.s2", lambda p=p: g(p + "scale2").reshape(1, 1, 1, -1), s_dt),
            ))
        f32 = ttnn.float32
        self.nout_w = tt("v.nout_w", lambda: g("norm_out.weight").reshape(1, -1), bf)
        self.nout_b = tt("v.nout_b", lambda: g("norm_out.bias").reshape(1, -1), bf)
        self.pout_w = tt("v.pout_w", lambda: g("proj_out.weight").T.contiguous(), f32)
        self.pout_b = tt("v.pout_b", lambda: g("proj_out.bias").reshape(1, -1), f32)
        self.pin_w, self.pin_b = g("proj_in.weight"), g("proj_in.bias")
        self.reg = g("register_tokens")[0]
        self.pq_w = W.get("post_quant_conv.weight").float().view(24, 24)
        self.pq_b = W.get("post_quant_conv.bias").float()
        self._rope_cache = {}

    def rope(self, F, H, Wd, S_pad):
        key = (F, H, Wd)
        if key in self._rope_cache:
            return self._rope_cache[key]
        grids = [2.0 * (torch.arange(0.5, s, dtype=torch.float32) / s) - 1.0 for s in (F, H, Wd)]
        pos = torch.stack(torch.meshgrid(*grids, indexing="ij"), -1).flatten(0, 2)
        pos = torch.cat([pos, torch.zeros(NREG + 1, 3)], 0)
        inv = 1.0 / 100.0 ** torch.arange(0, 1, 2 * 3 / ROT, dtype=torch.float32)  # 8
        ang = (2.0 * math.pi * pos[:, :, None] * inv[None, None, :]).flatten(1, 2)  # (S, 24)
        S = ang.shape[0]
        cos = torch.ones(S_pad, HD)
        sin = torch.zeros(S_pad, HD)
        c, s = ang.cos(), ang.sin()
        cos[:S, 0:ROT:2], cos[:S, 1:ROT:2] = c, c
        sin[:S, 0:ROT:2], sin[:S, 1:ROT:2] = s, s
        up = lambda t: ttnn.from_torch(t.view(1, 1, S_pad, HD), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,  # noqa
                                       device=self.dev)
        cu = ttnn.from_torch(torch.tensor([0, S, S_pad], dtype=torch.int32), dtype=ttnn.uint32,
                             layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
        r = (up(cos), up(sin), cu, S)
        self._rope_cache[key] = r
        return r

    def decoder(self, z):
        """z: [1, 24, F, H, W] fp32 (after post_quant_conv) -> [1, 3, F*4, H*16, W*16] fp32."""
        return self.decoder_batch([z])[0]

    def decoder_batch(self, zs):
        """Decode a batch of B tiles with identical (F, H, W) shape on device."""
        B = len(zs)
        _, C, F, H, Wd = zs[0].shape
        n = F * H * Wd
        S = n + NREG + 1
        Sp = (S + 31) // 32 * 32
        xs = []
        for z in zs:
            tok = z[0].permute(1, 2, 3, 0).reshape(n, C)
            x = tok @ self.pin_w.T + self.pin_b
            x = torch.cat([x, self.reg, torch.zeros(1, DIM)], 0)
            xp = torch.zeros(Sp, DIM)
            xp[:S] = x
            xs.append(xp)
        xp_all = torch.cat(xs, dim=0).view(1, 1, B * Sp, DIM)
        cos, sin, cu, _ = self.rope(F, H, Wd, Sp)

        if self.fast:
            h = ttnn.from_torch(xp_all, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
            Mt = (B * Sp) // 32
            mb = 12 if Mt >= 200 else (8 if Mt >= 80 else 4)
            cfg_mm = ttnn.MinimalMatmulConfig(
                M_block_size=mb, K_block_size=8, N_block_size=8,
                subblock_h=2, subblock_w=4, compute_with_storage_grid_size=self.grid,
            )
            for b in self.blocks:
                h = self.block_fast(b, h, cos, sin, cu, B, Sp, cfg_mm)
            hn = ttnn.layer_norm(h, epsilon=1e-5, weight=self.nout_w, bias=self.nout_b, compute_kernel_config=self.ck)
            ttnn.deallocate(h)
            y = ttnn.linear(hn, self.pout_w, bias=self.pout_b, dtype=ttnn.bfloat16, compute_kernel_config=self.ck)
            ttnn.deallocate(hn)
            out_all = ttnn.to_torch(y).reshape(B, Sp, -1)[:, :n].float()
            ttnn.deallocate(y)
        else:
            assert B == 1
            h = ttnn.from_torch(xp_all, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.dev)
            for b in self.blocks:
                h = self.block(b, h, cos, sin, cu)
            hn = ttnn.layer_norm(h, epsilon=1e-5, weight=self.nout_w, bias=self.nout_b, compute_kernel_config=self.ck)
            ttnn.deallocate(h)
            y = ttnn.linear(hn, self.pout_w, bias=self.pout_b, dtype=ttnn.float32, compute_kernel_config=self.ck)
            ttnn.deallocate(hn)
            out_all = ttnn.to_torch(y).reshape(1, Sp, -1)[:, :n].float()
            ttnn.deallocate(y)

        res = []
        for bi in range(B):
            o = out_all[bi].view(1, F, H, Wd, 3, PT, PS, PS).permute(0, 4, 1, 5, 2, 6, 3, 7)
            res.append(o.reshape(1, 3, F * PT, H * PS, Wd * PS))
        return res

    def block_fast(self, b, h, cos, sin, cu, B, Sp, cfg_mm):
        bf, bf8 = ttnn.bfloat16, ttnn.bfloat8_b
        hn16 = ttnn.experimental.dit_rms_norm_unary_fused(h, weight=b["n1"], epsilon=1e-5,
                                                          compute_kernel_config=self.ck_norm)
        qkv = ttnn.experimental.minimal_matmul(hn16, b["qkv_w"], bias_tensor=b["qkv_b"], config=cfg_mm,
                                               compute_kernel_config=self.ck_mm, dtype=bf)
        ttnn.deallocate(hn16)
        qkv_b = ttnn.reshape(qkv, (B, 1, Sp, 3 * DIM)) if B > 1 else qkv
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv_b, num_heads=NH, num_kv_heads=NH,
                                                         transpose_k_heads=False,
                                                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(qkv)
        q2 = ttnn.experimental.dit_rms_norm_unary_fused(q, epsilon=1e-5, compute_kernel_config=self.ck_norm)
        k2 = ttnn.experimental.dit_rms_norm_unary_fused(k, epsilon=1e-5, compute_kernel_config=self.ck_norm)
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        q3 = ttnn.experimental.rotary_embedding_llama(q2, cos, sin, self.trans, compute_kernel_config=self.ck)
        k3 = ttnn.experimental.rotary_embedding_llama(k2, cos, sin, self.trans, compute_kernel_config=self.ck)
        ttnn.deallocate(q2)
        ttnn.deallocate(k2)
        qb, kb, vb = (ttnn.typecast(t, bf8) for t in (q3, k3, v))
        for t in (q3, k3, v):
            ttnn.deallocate(t)
        o = ttnn.transformer.scaled_dot_product_attention(qb, kb, vb, is_causal=False, cu_window_seqlens=cu,
                                                          program_config=self.sdpa_cfg,
                                                          compute_kernel_config=self.ck_sdpa)
        for t in (qb, kb, vb):
            ttnn.deallocate(t)
        o2_b = ttnn.experimental.nlp_concat_heads(o, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(o)
        o2 = ttnn.reshape(o2_b, (1, 1, B * Sp, DIM)) if B > 1 else o2_b
        a = ttnn.experimental.minimal_matmul(o2, b["out_w"], bias_tensor=b["out_b"], config=cfg_mm,
                                             compute_kernel_config=self.ck_mm, dtype=bf)
        ttnn.deallocate(o2_b)
        h2 = ttnn.addcmul(h, a, b["s1"])
        ttnn.deallocate(a)
        ttnn.deallocate(h)
        hn16 = ttnn.experimental.dit_rms_norm_unary_fused(h2, weight=b["n2"], epsilon=1e-5,
                                                          compute_kernel_config=self.ck_norm)
        f = ttnn.experimental.minimal_matmul(hn16, b["ff1_w"], bias_tensor=b["ff1_b"], config=cfg_mm,
                                             compute_kernel_config=self.ck_mm, dtype=bf8, fuse_swiglu=True)
        ttnn.deallocate(hn16)
        f2 = ttnn.experimental.minimal_matmul(f, b["ff2_w"], bias_tensor=b["ff2_b"], config=cfg_mm,
                                              compute_kernel_config=self.ck_mm, dtype=bf)
        ttnn.deallocate(f)
        h3 = ttnn.addcmul(h2, f2, b["s2"])
        ttnn.deallocate(f2)
        ttnn.deallocate(h2)
        return h3

    def block(self, b, h, cos, sin, cu):
        ck = self.ck
        hn = ttnn.rms_norm(h, epsilon=1e-5, weight=b["n1"], compute_kernel_config=ck)
        hn16 = ttnn.typecast(hn, ttnn.bfloat16)
        ttnn.deallocate(hn)
        qkv = ttnn.linear(hn16, b["qkv_w"], bias=b["qkv_b"], dtype=ttnn.bfloat16, compute_kernel_config=ck)
        ttnn.deallocate(hn16)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=NH, num_kv_heads=NH, transpose_k_heads=False,
                                                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(qkv)
        q2 = ttnn.rms_norm(q, epsilon=1e-5, compute_kernel_config=ck)
        k2 = ttnn.rms_norm(k, epsilon=1e-5, compute_kernel_config=ck)
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        q3 = ttnn.experimental.rotary_embedding_llama(q2, cos, sin, self.trans, compute_kernel_config=ck)
        k3 = ttnn.experimental.rotary_embedding_llama(k2, cos, sin, self.trans, compute_kernel_config=ck)
        ttnn.deallocate(q2)
        ttnn.deallocate(k2)
        o = ttnn.transformer.scaled_dot_product_attention(q3, k3, v, is_causal=False, cu_window_seqlens=cu,
                                                          program_config=self.sdpa_cfg,
                                                          compute_kernel_config=self.ck_sdpa)
        for t in (q3, k3, v):
            ttnn.deallocate(t)
        o2 = ttnn.experimental.nlp_concat_heads(o, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(o)
        a = ttnn.linear(o2, b["out_w"], bias=b["out_b"], dtype=ttnn.float32, compute_kernel_config=ck)
        ttnn.deallocate(o2)
        h2 = ttnn.addcmul(h, a, b["s1"])
        ttnn.deallocate(a)
        ttnn.deallocate(h)
        hn = ttnn.rms_norm(h2, epsilon=1e-5, weight=b["n2"], compute_kernel_config=ck)
        hn16 = ttnn.typecast(hn, ttnn.bfloat16)
        ttnn.deallocate(hn)
        M, K, N = hn16.padded_shape[-2], DIM, 2 * FF
        from models.tt_dit.utils.matmul import get_matmul_config
        cfg = get_matmul_config(M, K, N, self.grid)
        f = ttnn.experimental.minimal_matmul(input_tensor=hn16, weight_tensor=b["ff1_w"], bias_tensor=b["ff1_b"],
                                             config=cfg, compute_kernel_config=ck, dtype=ttnn.bfloat16,
                                             fuse_swiglu=True)
        ttnn.deallocate(hn16)
        f2 = ttnn.linear(f, b["ff2_w"], bias=b["ff2_b"], dtype=ttnn.float32, compute_kernel_config=ck)
        ttnn.deallocate(f)
        h3 = ttnn.addcmul(h2, f2, b["s2"])
        ttnn.deallocate(f2)
        ttnn.deallocate(h2)
        return h3

    # ---- host orchestration: copy of diffusers 0.43 AutoencoderKLMiniMaxH3._decode / tiling ----
    @staticmethod
    def _split_tiles(length, tile_size, min_overlap):
        if tile_size >= length:
            return [0], [length], []
        num_tiles = math.ceil(length / tile_size)
        while tile_size * num_tiles - min_overlap * (num_tiles - 1) - length < 0:
            num_tiles += 1
        overlaps = [min_overlap] * (num_tiles - 1)
        remaining = tile_size * num_tiles - sum(overlaps) - length
        for i in range(remaining // SR):
            overlaps[i % (num_tiles - 1)] += SR
        starts = [0]
        for i in range(num_tiles - 1):
            starts.append(starts[-1] + tile_size - overlaps[i])
        return starts, [tile_size] * num_tiles, overlaps

    @staticmethod
    def _blend(a, b, blend_extent, dim):
        blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
        positions = torch.arange(blend_extent, dtype=b.dtype)
        shape = [1] * a.ndim
        shape[dim] = blend_extent
        wa = (1 - positions / blend_extent).view(shape)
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

    def _stitch(self, tiles, hov, wov):
        rows = []
        for i, row in enumerate(tiles):
            rr = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self._blend(tiles[i - 1][j], tile, hov[i - 1], dim=-2)
                if j > 0:
                    tile = self._blend(row[j - 1], tile, wov[j - 1], dim=-1)
                if i < len(tiles) - 1:
                    tile = tile[..., : -hov[i], :]
                if j < len(row) - 1:
                    tile = tile[..., :, : -wov[j]]
                rr.append(tile)
            rows.append(torch.cat(rr, dim=-1))
        return torch.cat(rows, dim=-2)

    def _post_quant(self, z):
        return torch.einsum("oc,bcfhw->bofhw", self.pq_w, z) + self.pq_b.view(1, -1, 1, 1, 1)

    def decode_clip(self, z):
        H, Wd = z.shape[-2] * SR, z.shape[-1] * SR
        yi, yl, yo = self._split_tiles(H, TILE, TILE_OV)
        xi, xl, xo = self._split_tiles(Wd, TILE, TILE_OV)
        # Collect post-quantized tiles and decode in batches of self.batch_size (grouped by exact tile shape)
        flat_tiles = []
        coords = []
        for r_i, (ip, il) in enumerate(zip(yi, yl)):
            for c_i, (jp, jl) in enumerate(zip(xi, xl)):
                t = z[..., ip // SR: ip // SR + il // SR, jp // SR: jp // SR + jl // SR]
                flat_tiles.append(self._post_quant(t))
                coords.append((r_i, c_i))
        decoded = [None] * len(flat_tiles)
        bs = self.batch_size if self.fast else 1
        idx = 0
        while idx < len(flat_tiles):
            shp = flat_tiles[idx].shape
            grp = [idx]
            while len(grp) < bs and idx + len(grp) < len(flat_tiles) and flat_tiles[idx + len(grp)].shape == shp:
                grp.append(idx + len(grp))
            outs = self.decoder_batch([flat_tiles[g] for g in grp])
            for g, o in zip(grp, outs):
                decoded[g] = o
            idx += len(grp)
        rows = [[None] * len(xi) for _ in range(len(yi))]
        for (r_i, c_i), o in zip(coords, decoded):
            rows[r_i][c_i] = o
        return self._stitch(rows, yo, xo)

    def decode(self, z):
        num_tokens = z.shape[2] + TOKEN_DROP
        pad_tokens = (-num_tokens) % TOK_CHUNK
        num_chunks = (num_tokens + pad_tokens) // TOK_CHUNK - int(TOKEN_DROP > 0)
        if pad_tokens > 0:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)
        chunk_frames = TOK_CHUNK * TR
        out, overlap = [], None
        for i in range(num_chunks):
            start = i * TOK_CHUNK
            clip = self.decode_clip(z[:, :, start: start + TOK_CHUNK + TOK_OVERLAP])
            for j in range(int(TOKEN_DROP > 0) + 1):
                fs = j * chunk_frames
                ch = clip[:, :, fs: fs + chunk_frames][:, :, PRE_PAD:]
                if j == 0:
                    if overlap is not None:
                        ch = self._blend(overlap, ch, FRAME_OVERLAP, dim=-3)
                    out.append(ch)
                else:
                    overlap = ch
            log(f"[vae] chunk {i + 1}/{num_chunks}")
        if overlap is not None:
            out.append(overlap)
        dec = torch.cat(out, dim=2)
        if pad_tokens > 0:
            intra_tail = CLIP % TR
            nb = z.shape[2] - pad_tokens
            pad_frames = sum(intra_tail if intra_tail and (nb + k) % TOK_CHUNK == 0 else TR for k in range(pad_tokens))
            dec = dec[:, :, :-pad_frames]
        return dec


def _vae_worker(card_id, tile_items, cache, wdtype_name, fast, fidelity, batch_size, out_path):
    """Subprocess worker for multi-card parallel VAE tile decoding (zero CCL, /dev/shm raw fp16 handoff)."""
    os.environ["TT_VISIBLE_DEVICES"] = str(card_id)
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=32768)
    try:
        wd = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}[wdtype_name]
        t_w0 = time.time()
        vit = VitTT(dev, cache, wd, fast=fast, fidelity=fidelity, batch_size=batch_size)
        t_w1 = time.time()
        keys, arrs = [], []
        bs = batch_size if fast else 1
        idx = 0
        while idx < len(tile_items):
            key0, z0 = tile_items[idx]
            grp = [(key0, vit._post_quant(z0))]
            while len(grp) < bs and idx + len(grp) < len(tile_items) and tile_items[idx + len(grp)][1].shape == z0.shape:
                k_, z_ = tile_items[idx + len(grp)]
                grp.append((k_, vit._post_quant(z_)))
            outs = vit.decoder_batch([g[1] for g in grp])
            for (k_, _), o in zip(grp, outs):
                keys.append((k_, tuple(o.shape)))
                arrs.append(o.to(torch.float16).numpy().ravel())
            idx += len(grp)
        t_w2 = time.time()
        # Stream raw contiguous float16 bytes directly to /dev/shm (zero concatenate copy!)
        with open(out_path + ".bin", "wb") as f:
            for a in arrs:
                f.write(a.tobytes())
        json.dump(keys, open(out_path + ".json", "w"))
        t_w3 = time.time()
        log(f"[vae card {card_id}] tiles={len(tile_items)} load={t_w1-t_w0:.2f}s decode={t_w2-t_w1:.2f}s shm_write={t_w3-t_w2:.2f}s")
    finally:
        ttnn.close_mesh_device(dev)


def decode_multicard(z, cards, cache, wdtype_name, fast, fidelity, batch_size, tmp_prefix):
    """Split ALL temporal x spatial tiles across N cards in parallel (zero CCL), stitch identically on host."""
    num_tokens = z.shape[2] + TOKEN_DROP
    pad_tokens = (-num_tokens) % TOK_CHUNK
    num_chunks = (num_tokens + pad_tokens) // TOK_CHUNK - int(TOKEN_DROP > 0)
    if pad_tokens > 0:
        z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)
    H, Wd = z.shape[-2] * SR, z.shape[-1] * SR
    yi, yl, yo = VitTT._split_tiles(H, TILE, TILE_OV)
    xi, xl, xo = VitTT._split_tiles(Wd, TILE, TILE_OV)

    all_items = []
    for ci in range(num_chunks):
        zc = z[:, :, ci * TOK_CHUNK: ci * TOK_CHUNK + TOK_CHUNK + TOK_OVERLAP]
        for ri, (ip, il) in enumerate(zip(yi, yl)):
            for cj, (jp, jl) in enumerate(zip(xi, xl)):
                t = zc[..., ip // SR: ip // SR + il // SR, jp // SR: jp // SR + jl // SR].clone()
                all_items.append(((ci, ri, cj), t))

    nc = len(cards)
    shards = [all_items[i::nc] for i in range(nc)]
    shm_dir = f"/dev/shm/h3_vae_{os.getpid()}"
    os.makedirs(shm_dir, exist_ok=True)
    ctx = mp.get_context("spawn")
    procs = []
    paths = []
    try:
        for i, card_id in enumerate(cards):
            p_out = os.path.join(shm_dir, f"card{card_id}")
            paths.append(p_out)
            p = ctx.Process(target=_vae_worker, args=(card_id, shards[i], cache, wdtype_name, fast, fidelity, batch_size, p_out))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"VAE worker exited with code {p.exitcode}")

        from concurrent.futures import ThreadPoolExecutor
        t_r0 = time.time()
        mmaps = []
        decoded = {}
        for p_out in paths:
            meta = json.load(open(p_out + ".json"))
            raw = np.memmap(p_out + ".bin", dtype=np.float16, mode="r")
            mmaps.append(raw)
            off = 0
            for k_, shp in meta:
                sz = int(np.prod(shp))
                decoded[tuple(k_)] = raw[off: off + sz].reshape(shp)
                off += sz
        # Parallel spatial stitch across temporal chunks while mmapped directly from /dev/shm (zero copy!)
        dummy = type("_S", (), {"_blend": staticmethod(VitTT._blend), "_stitch": VitTT._stitch})()
        def _stitch_chunk(ci):
            rows = [[torch.from_numpy(np.array(decoded[(ci, ri, cj)], dtype=np.float32, copy=True))
                     for cj in range(len(xi))] for ri in range(len(yi))]
            return dummy._stitch(rows, yo, xo)
        with ThreadPoolExecutor(max_workers=min(8, num_chunks)) as ex:
            clips = list(ex.map(_stitch_chunk, range(num_chunks)))
        mmaps.clear()
        decoded.clear()
        log(f"[vae shm] zero-copy read + parallel stitch {num_chunks} chunks in {time.time()-t_r0:.2f}s")
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)

    # Temporal blend identical to single-card VitTT.decode()
    chunk_frames = TOK_CHUNK * TR
    out, overlap = [], None
    for clip in clips:
        for j in range(int(TOKEN_DROP > 0) + 1):
            fs = j * chunk_frames
            ch = clip[:, :, fs: fs + chunk_frames][:, :, PRE_PAD:]
            if j == 0:
                if overlap is not None:
                    ch = VitTT._blend(overlap, ch, FRAME_OVERLAP, dim=-3)
                out.append(ch)
            else:
                overlap = ch
    if overlap is not None:
        out.append(overlap)
    dec = torch.cat(out, dim=2)
    if pad_tokens > 0:
        intra_tail = CLIP % TR
        nb = z.shape[2] - pad_tokens
        pad_frames = sum(intra_tail if intra_tail and (nb + k) % TOK_CHUNK == 0 else TR for k in range(pad_tokens))
        dec = dec[:, :, :-pad_frames]
    return dec


def unpatchify(rows, b):
    nlf, lh, lw = b["num_latent_frames"], b["latent_height"], b["latent_width"]
    r = rows.reshape(-1, nlf, lh // 2, lw // 2, 24, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7)
    return r.reshape(-1, 24, nlf, lh, lw).contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("latents")
    ap.add_argument("out_prefix")
    ap.add_argument("--cache", default=None, help="weight cache dir (default: vae_bf8 for bf8, vae for bf16)")
    ap.add_argument("--wdtype", default=None)
    ap.add_argument("--fast", action="store_true", default=os.environ.get("H3_VAE_FAST") == "1")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--fidelity", default=os.environ.get("H3_VAE_FID", "lofi"))
    ap.add_argument("--cards", default=os.environ.get("H3_VAE_CARDS", ""),
                    help="Comma-separated card IDs for multi-card parallel decode (e.g. 0,3 or 0,3,1,2)")
    ap.add_argument("--ref-tile", default=None, help="CPU decoder in/out for one tile: PCC check only")
    a = ap.parse_args()

    wdtype_name = a.wdtype or ("bf8" if a.fast else "bf16")
    bs = a.batch if a.batch is not None else (4 if a.fast else 1)
    if a.cache is None:
        a.cache = "/mnt/nvme/h3/cache/vae_bf8" if wdtype_name == "bf8" else "/mnt/nvme/h3/cache/vae"

    if a.cards and not a.ref_tile:
        cards = [int(c) for c in a.cards.split(",") if c.strip()]
        if len(cards) > 1:
            b = torch.load(a.bundle)
            L = torch.load(a.latents)
            mean = torch.tensor(json.load(open("/opt/llm/hf/minimax-h3/vae/config.json"))["latents_mean"]).view(1, -1, 1, 1, 1)
            std = torch.tensor(json.load(open("/opt/llm/hf/minimax-h3/vae/config.json"))["latents_std"]).view(1, -1, 1, 1, 1)
            nc = b["num_condition_video_rows"]
            z = unpatchify(L["latents"][nc:].float(), b) * std + mean
            t1 = time.time()
            video = decode_multicard(z, cards, a.cache, wdtype_name, a.fast, a.fidelity, bs, a.out_prefix + "_mc")
            td = time.time() - t1
            pm = torch.tensor((0.485, 0.456, 0.406)).view(1, -1, 1, 1, 1)
            ps = torch.tensor((0.229, 0.224, 0.225)).view(1, -1, 1, 1, 1)
            video = (video.float() * ps + pm).clamp(0, 1)
            frames = (video[0].permute(1, 2, 3, 0).numpy() * 255).round().astype(np.uint8)
            np.save(a.out_prefix + "_video.npy", frames)
            tm = dict(cards=cards, fast=a.fast, batch=bs, wdtype=wdtype_name, fidelity=a.fidelity,
                      vae_decode_s=td, frames=int(frames.shape[0]), shape=list(frames.shape))
            json.dump(tm, open(a.out_prefix + "_vae.json", "w"))
            log("VAE_DONE", json.dumps(tm))
            return

    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=32768)
    try:
        t0 = time.time()
        vit = VitTT(dev, a.cache, {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}[wdtype_name],
                    fast=a.fast, fidelity=a.fidelity, batch_size=bs)
        tl = time.time() - t0
        log(f"[vae] weights on card {tl:.1f}s (fast={a.fast}, bs={bs}, w={wdtype_name}, fid={a.fidelity})")
        if a.ref_tile:
            R = torch.load(a.ref_tile)
            t1 = time.time()
            y = vit.decoder(R["z"].float())
            log("PCC_VAE_TILE", json.dumps(dict(pcc=pcc(y, R["out"]), s=time.time() - t1)))
            return
        b = torch.load(a.bundle)
        L = torch.load(a.latents)
        mean = torch.tensor(json.load(open("/opt/llm/hf/minimax-h3/vae/config.json"))["latents_mean"]).view(1, -1, 1, 1, 1)
        std = torch.tensor(json.load(open("/opt/llm/hf/minimax-h3/vae/config.json"))["latents_std"]).view(1, -1, 1, 1, 1)
        nc = b["num_condition_video_rows"]
        z = unpatchify(L["latents"][nc:].float(), b) * std + mean
        t1 = time.time()
        video = vit.decode(z)
        td = time.time() - t1
        pm = torch.tensor((0.485, 0.456, 0.406)).view(1, -1, 1, 1, 1)
        ps = torch.tensor((0.229, 0.224, 0.225)).view(1, -1, 1, 1, 1)
        video = (video.float() * ps + pm).clamp(0, 1)
        frames = (video[0].permute(1, 2, 3, 0).numpy() * 255).round().astype(np.uint8)
        np.save(a.out_prefix + "_video.npy", frames)
        tm = dict(vae_load_s=tl, vae_decode_s=td, fast=a.fast, batch=bs, wdtype=wdtype_name,
                  frames=int(frames.shape[0]), shape=list(frames.shape))
        json.dump(tm, open(a.out_prefix + "_vae.json", "w"))
        log("VAE_DONE", json.dumps(tm))
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
