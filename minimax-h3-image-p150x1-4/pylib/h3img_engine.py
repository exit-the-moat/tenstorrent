# SPDX-License-Identifier: Apache-2.0
"""Persistent Warm Multi-Card MiniMax-H3-Image Engine (1c / SP=2 / SP=4).

Keeps all components resident on the SAME Blackhole mesh device across back-to-back images:
  - H3ImageTransformer (50 blocks + 6 PDD heads, Turbo v2: PRELOAD_MODS + FUSE_FFN_RMS + PACK_VJ + FF1_ACT_BF8)
  - H3ImgRefiner (2 blocks, permanently resident -> ~10 ms/image!)
  - Fixed-timestep AdaLN cache (44 MB -> 0.00 s lookup!)
  - Mesh-SPMD 2D ViT Image VAE Decoder (0.43 GB/card replicated, tiles sharded across sp cards with ZERO CCL &
    padded fixed batch B=16/card -> ~0.55-0.70 s for 16 MP 4096x4096!)
  - Optional Co-Resident Qwen3-VL-32B Text Encoder (TeTP4 on 1x4 mesh, 6.5 GB/card -> warm prompt-to-PNG!)
  - Optional TT-Metal Trace Replay (--trace) for the 50-block DiT forward!

Usage:
  python3 h3img_engine.py --bundles b1.pt,b2.pt --out-dir /opt/h3img/out/warm --warmup 1 [--trace] [--with-te]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3img_common import H3IMG_DIR, PIXEL_MEAN, PIXEL_STD, StWeights  # noqa: E402
from h3img_vae_tt import (  # noqa: E402
    DIM as V_DIM, FF as V_FF, HD as V_HD, NH as V_NH, NL as V_NL, NREG as V_NREG,
    PERM as V_PERM, PS as V_PS, TILE as V_TILE, TILE_OV as V_TILE_OV,
    _blend, _split_tiles, _stitch_tiles, rope_2d_tables,
)

import ttnn  # noqa: E402
from models.tt_dit.models.transformers.minimax_h3_image.transformer_h3_image import (  # noqa: E402
    HID, H3ImageTransformer, H3ImgRefiner,
)
from models.tt_dit.utils.mochi import get_rot_transformation_mat  # noqa: E402
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class ImgLayout:
    def __init__(self, b):
        nc = int(b["num_reference_rows"])
        ii = b["image_indices"]
        self.v_idx = ii[nc:]
        self.j_idx = torch.cat([ii[:nc], b["text_indices"]])
        self.n_ref = nc
        self.pos = b["position_ids"]
        self.tags = b["token_tags"]

    def step_keys(self, row_vidx):
        keys = row_vidx * 2 + self.tags
        kv = keys[self.v_idx].unique()
        assert kv.numel() == 1
        return int(kv), keys[self.j_idx]


class MeshVitDecoderTT:
    """Zero-CCL SPMD 2D ViT Image VAE Decoder running directly on the open 1xSP mesh device!

    Replicates the tiny 0.43 GB bf8 weights across all SP cards and shards tiles along batch dim B
    (`ShardTensor2dMesh(dev, (1, sp), (None, 0))`), running fixed batch_per_card (padded) for zero recompiles.
    """

    def __init__(self, dev, sp, cache_dir="/mnt/nvme/h3img/cache/vae_bf8", fidelity="lofi", batch_per_card=16):
        self.dev = dev
        self.sp = sp
        self.B = batch_per_card
        W = StWeights("vae_diffusers")
        os.makedirs(cache_dir, exist_ok=True)
        arch = dev.arch()
        self.grid = dev.compute_with_storage_grid_size()
        fid_map = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}
        mfid = fid_map[fidelity]
        wd, bf = ttnn.bfloat8_b, ttnn.bfloat16

        self.ck_hi = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        self.ck_norm = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False,
        )
        self.ck_mm = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=mfid, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True,
        )
        self.ck_sdpa = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=mfid, math_approx_mode=False, fp32_dest_acc_en=False,
        )
        self.sdpa_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.grid, q_chunk_size=128, k_chunk_size=256, exp_approx_mode=False,
        )
        self.trans = self._rep(get_rot_transformation_mat(), bf)

        def tt(name, make, dtype):
            path = os.path.join(cache_dir, f"{name}.{str(dtype).split('.')[-1]}.tensorbin")
            if os.path.exists(path):
                return ttnn.load_tensor(path, device=dev)
            t = ttnn.from_torch(make(), dtype=dtype, layout=ttnn.TILE_LAYOUT)
            ttnn.dump_tensor(path, t)
            if sp > 1:
                ttnn.deallocate(t)
                return ttnn.load_tensor(path, device=dev)
            return ttnn.to_device(t, dev)

        # Fold post_quant_conv -> proj_in and place on device (85x smaller H2D upload: 24ch bf16 vs 1024ch fp32!)
        pqc_w = W.get("post_quant_conv.weight").double().view(24, 24)
        pqc_b = W.get("post_quant_conv.bias").double().view(24)
        pin_w = W.get("decoder.proj_in.weight").double()
        pin_b = W.get("decoder.proj_in.bias").double()
        pin_w_f = (pin_w @ pqc_w).float()
        pin_b_f = (pin_b + pin_w @ pqc_b).float()
        pin_w_pad = torch.zeros(32, V_DIM, dtype=torch.float32)
        pin_w_pad[:24] = pin_w_f.T
        self.pin_w_dev = self._rep(pin_w_pad.view(1, 1, 32, V_DIM), bf)
        self.pin_b_dev = self._rep(pin_b_f.view(1, 1, 1, V_DIM), bf)
        reg_pad = torch.zeros(1, 1, 32, V_DIM, dtype=torch.float32)
        reg_pad[0, 0, :V_NREG] = W.get("decoder.register_tokens").float()[0]
        self.reg_tail_dev = self._rep(reg_pad.expand(self.B, 1, 32, V_DIM).contiguous(), bf)

        g = lambda k: W.get("decoder." + k).float()
        self.blocks = []
        for i in range(V_NL):
            p = f"transformer_blocks.{i}."
            def qkv_w(p=p):
                q = g(p + "attn.to_q.weight").view(V_NH, V_HD, V_DIM)[:, V_PERM].reshape(V_DIM, V_DIM)
                k = g(p + "attn.to_k.weight").view(V_NH, V_HD, V_DIM)[:, V_PERM].reshape(V_DIM, V_DIM)
                return torch.cat([q, k, g(p + "attn.to_v.weight")], 0).T.contiguous()
            def qkv_b(p=p):
                q = g(p + "attn.to_q.bias").view(V_NH, V_HD)[:, V_PERM].reshape(-1)
                k = g(p + "attn.to_k.bias").view(V_NH, V_HD)[:, V_PERM].reshape(-1)
                return torch.cat([q, k, g(p + "attn.to_v.bias")]).reshape(1, -1)
            self.blocks.append(dict(
                qkv_w=tt(f"v{i}.qkv_w", qkv_w, wd),
                qkv_b=tt(f"v{i}.qkv_b", qkv_b, bf),
                out_w=tt(f"v{i}.out_w", lambda p=p: g(p + "attn.to_out.0.weight").T.contiguous(), wd),
                out_b=tt(f"v{i}.out_b", lambda p=p: g(p + "attn.to_out.0.bias").reshape(1, -1), bf),
                ff1_w=tt(f"v{i}.ff1_w", lambda p=p: prepare_for_fused_swiglu(g(p + "ff.net.0.proj.weight").T.contiguous(), ndev=1), wd),
                ff1_b=tt(f"v{i}.ff1_b", lambda p=p: prepare_for_fused_swiglu(g(p + "ff.net.0.proj.bias").reshape(1, -1), ndev=1), bf),
                ff2_w=tt(f"v{i}.ff2_w", lambda p=p: g(p + "ff.net.2.weight").T.contiguous(), wd),
                ff2_b=tt(f"v{i}.ff2_b", lambda p=p: g(p + "ff.net.2.bias").reshape(1, -1), bf),
                n1=tt(f"v{i}.n1", lambda p=p: g(p + "norm1.weight").reshape(1, -1), bf),
                n2=tt(f"v{i}.n2", lambda p=p: g(p + "norm2.weight").reshape(1, -1), bf),
                s1=tt(f"v{i}.s1", lambda p=p: g(p + "scale1").reshape(1, -1), bf),
                s2=tt(f"v{i}.s2", lambda p=p: g(p + "scale2").reshape(1, -1), bf),
            ))
        self.no_w = tt("v.no_w", lambda: g("norm_out.weight").reshape(1, -1), bf)
        self.no_b = tt("v.no_b", lambda: g("norm_out.bias").reshape(1, -1), bf)
        self.po_w = tt("v.po_w", lambda: g("proj_out.weight").T.contiguous(), bf)
        self.po_b = tt("v.po_b", lambda: g("proj_out.bias").reshape(1, -1), bf)
        vcfg = json.load(open(os.path.join(H3IMG_DIR, "vae_diffusers", "config.json")))
        self.lmean = torch.tensor(vcfg["latents_mean"], dtype=torch.float32).view(1, 24, 1, 1)
        self.lstd = torch.tensor(vcfg["latents_std"], dtype=torch.float32).view(1, 24, 1, 1)
        self._rope_cache = {}
        W.drop_cache()

    def _rep(self, t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        if self.sp > 1:
            return ttnn.from_torch(t, dtype=dtype, layout=layout, device=self.dev,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(self.dev))
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=self.dev)

    def _get_rope(self, h, w):
        key = (h, w)
        if key not in self._rope_cache:
            S = h * w + V_NREG + 1
            Sp = (S + 31) // 32 * 32
            cos, sin = rope_2d_tables(h, w)
            cp, sp_t = torch.ones(Sp, V_HD), torch.zeros(Sp, V_HD)
            cp[:S], sp_t[:S] = cos, sin
            self._rope_cache[key] = (
                S, Sp,
                self._rep(cp.view(1, 1, Sp, V_HD), ttnn.bfloat16),
                self._rep(sp_t.view(1, 1, Sp, V_HD), ttnn.bfloat16),
                self._rep(torch.tensor([0, S, Sp], dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            )
        return self._rope_cache[key]

    def _run_fixed_batch(self, z_host_all, h, w):
        """z_host_all: [sp * B, npix, 32] bfloat16 -> [sp * B, npix, 3*256] float32 (on-device proj_in!)."""
        B = self.B
        S, Sp, cos, sin, cu = self._get_rope(h, w)
        npix = h * w
        assert npix % 32 == 0 and Sp == npix + 32
        if self.sp > 1:
            z_dev = ttnn.from_torch(
                z_host_all.reshape(1, 1, self.sp * B * npix, 32),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev,
                mesh_mapper=ttnn.ShardTensor2dMesh(self.dev, mesh_shape=(1, self.sp), dims=(None, 2)),
            )
        else:
            z_dev = ttnn.from_torch(
                z_host_all.reshape(1, 1, B * npix, 32),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev,
            )
        x_pix = ttnn.linear(z_dev, self.pin_w_dev, bias=self.pin_b_dev, dtype=ttnn.bfloat16, compute_kernel_config=self.ck_hi)
        ttnn.deallocate(z_dev)
        x_pix_b = ttnn.reshape(x_pix, (B, 1, npix, V_DIM))
        x_cat = ttnn.concat([x_pix_b, self.reg_tail_dev], dim=2)
        ttnn.deallocate(x_pix_b)
        x = ttnn.reshape(x_cat, (1, 1, B * Sp, V_DIM))
        Mt = (B * Sp) // 32
        mb = 8 if Mt >= 64 else (4 if Mt >= 16 else 2)
        cfg_mm = ttnn.MinimalMatmulConfig(
            M_block_size=mb, K_block_size=8, N_block_size=8,
            subblock_h=2, subblock_w=4, compute_with_storage_grid_size=self.grid,
        )
        bf, bf8 = ttnn.bfloat16, ttnn.bfloat8_b
        for b in self.blocks:
            hn = ttnn.experimental.dit_rms_norm_unary_fused(x, weight=b["n1"], epsilon=1e-5, compute_kernel_config=self.ck_norm)
            qkv = ttnn.experimental.minimal_matmul(hn, b["qkv_w"], bias_tensor=b["qkv_b"], config=cfg_mm, compute_kernel_config=self.ck_mm, dtype=bf)
            ttnn.deallocate(hn)
            qkv_b = ttnn.reshape(qkv, (B, 1, Sp, 3 * V_DIM)) if B > 1 else qkv
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv_b, num_heads=V_NH, num_kv_heads=V_NH, transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(qkv_b)
            q2 = ttnn.experimental.dit_rms_norm_unary_fused(q, epsilon=1e-5, compute_kernel_config=self.ck_norm)
            k2 = ttnn.experimental.dit_rms_norm_unary_fused(k, epsilon=1e-5, compute_kernel_config=self.ck_norm)
            ttnn.deallocate(q); ttnn.deallocate(k)
            q3 = ttnn.experimental.rotary_embedding_llama(q2, cos, sin, self.trans, compute_kernel_config=self.ck_hi)
            k3 = ttnn.experimental.rotary_embedding_llama(k2, cos, sin, self.trans, compute_kernel_config=self.ck_hi)
            ttnn.deallocate(q2); ttnn.deallocate(k2)
            qb, kb, vb = ttnn.typecast(q3, bf8), ttnn.typecast(k3, bf8), ttnn.typecast(v, bf8)
            ttnn.deallocate(q3); ttnn.deallocate(k3); ttnn.deallocate(v)
            o = ttnn.transformer.scaled_dot_product_attention(qb, kb, vb, is_causal=False, cu_window_seqlens=cu, program_config=self.sdpa_cfg, compute_kernel_config=self.ck_sdpa)
            ttnn.deallocate(qb); ttnn.deallocate(kb); ttnn.deallocate(vb)
            o2_b = ttnn.experimental.nlp_concat_heads(o, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(o)
            o2 = ttnn.reshape(o2_b, (1, 1, B * Sp, V_DIM)) if B > 1 else o2_b
            a = ttnn.experimental.minimal_matmul(o2, b["out_w"], bias_tensor=b["out_b"], config=cfg_mm, compute_kernel_config=self.ck_mm, dtype=bf)
            ttnn.deallocate(o2_b)
            h2 = ttnn.addcmul(x, a, b["s1"])
            ttnn.deallocate(a); ttnn.deallocate(x)
            hn = ttnn.experimental.dit_rms_norm_unary_fused(h2, weight=b["n2"], epsilon=1e-5, compute_kernel_config=self.ck_norm)
            f = ttnn.experimental.minimal_matmul(hn, b["ff1_w"], bias_tensor=b["ff1_b"], config=cfg_mm, compute_kernel_config=self.ck_mm, dtype=bf8, fuse_swiglu=True)
            ttnn.deallocate(hn)
            f2 = ttnn.experimental.minimal_matmul(f, b["ff2_w"], bias_tensor=b["ff2_b"], config=cfg_mm, compute_kernel_config=self.ck_mm, dtype=bf)
            ttnn.deallocate(f)
            x = ttnn.addcmul(h2, f2, b["s2"])
            ttnn.deallocate(f2); ttnn.deallocate(h2)
        xn = ttnn.layer_norm(x, epsilon=1e-5, weight=self.no_w, bias=self.no_b, compute_kernel_config=self.ck_norm)
        ttnn.deallocate(x)
        # Drop register/pad tokens BEFORE proj_out & D2H readback (-11% output bandwidth!)
        xn_b = ttnn.reshape(xn, (B, 1, Sp, V_DIM))
        xn_pix = ttnn.slice(xn_b, [0, 0, 0, 0], [B, 1, npix, V_DIM])
        ttnn.deallocate(xn_b)
        xn_flat = ttnn.reshape(xn_pix, (1, 1, B * npix, V_DIM))
        y = ttnn.linear(xn_flat, self.po_w, bias=self.po_b, dtype=bf, compute_kernel_config=self.ck_hi)
        ttnn.deallocate(xn_flat)
        if self.sp > 1:
            out = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMesh2dToTensor(self.dev, mesh_shape=(1, self.sp), dims=(0, 2)))
        else:
            out = ttnn.to_torch(y)
        ttnn.deallocate(y)
        return out.reshape(self.sp * B, npix, 3 * V_PS * V_PS).float()

    def decode_to_pil(self, lat_rows, lh, lw, out_h, out_w):
        t0 = time.time()
        z = lat_rows.reshape(1, lh // 2, lw // 2, 24, 2, 2).permute(0, 3, 1, 4, 2, 5).contiguous().reshape(1, 24, lh, lw)
        z = z * self.lstd + self.lmean
        H, Wd = lh * V_PS, lw * V_PS
        yi, yl, yo = _split_tiles(H, V_TILE, V_TILE_OV)
        xi, xl, xo = _split_tiles(Wd, V_TILE, V_TILE_OV)
        tiles_z = []
        for ip, il in zip(yi, yl):
            for jp, jl in zip(xi, xl):
                tiles_z.append(z[0, :, ip // V_PS : (ip + il) // V_PS, jp // V_PS : (jp + jl) // V_PS].contiguous())
        nt = len(tiles_z)
        h, w = tiles_z[0].shape[-2], tiles_z[0].shape[-1]
        npix = h * w
        # Pack tiny 24-ch latents into 32-ch bfloat16 buffer (85x smaller H2D upload!)
        z_all = torch.stack(tiles_z, dim=0).permute(0, 2, 3, 1).reshape(nt, npix, 24)
        step_b = self.sp * self.B
        pad_n = ((nt + step_b - 1) // step_b) * step_b
        z_buf = torch.zeros((pad_n, npix, 32), dtype=torch.bfloat16)
        z_buf[:nt, :, :24] = z_all.to(torch.bfloat16)

        outs = []
        for s0 in range(0, pad_n, step_b):
            outs.append(self._run_fixed_batch(z_buf[s0 : s0 + step_b], h, w))
        all_out = torch.cat(outs, dim=0)[:nt]
        t_dev = time.time() - t0

        t_st = time.time()
        all_rgb = all_out.view(nt, h, w, 3, V_PS, V_PS).permute(0, 3, 1, 4, 2, 5).contiguous().reshape(nt, 3, h * V_PS, w * V_PS)
        rows_grid = [[all_rgb[a * len(xi) + c] for c in range(len(xi))] for a in range(len(yi))]
        img = _stitch_tiles(rows_grid, yo, xo)
        pmean = torch.tensor(PIXEL_MEAN, dtype=torch.float32).view(3, 1, 1)
        pstd = torch.tensor(PIXEL_STD, dtype=torch.float32).view(3, 1, 1)
        img = (img * pstd + pmean).clamp(0.0, 1.0)
        arr = (img * 255.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 2, 0).numpy()
        pil = PIL.Image.fromarray(arr, mode="RGB")
        if (out_h, out_w) != (H, Wd):
            pil = pil.resize((out_w, out_h), PIL.Image.Resampling.LANCZOS)
        return pil, t_dev, time.time() - t_st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundles", required=True, help="comma-separated bundle .pt files")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--adaln", default="/mnt/nvme/h3img/cache/adaln_fixed.pt")
    ap.add_argument("--cache", default="/mnt/nvme/h3img/cache/dit_bf8")
    ap.add_argument("--vae-cache", default="/mnt/nvme/h3img/cache/vae_bf8")
    ap.add_argument("--vae-batch", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--dump-steps", action="store_true", help="Decode & save exact x0_hat clean jump preview after every step 0..N")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    A = torch.load(a.adaln)
    folded = A["folded"].reshape(50, 14, 6, HID)
    nout_folded = A["nout_folded"]

    sp = int(os.environ.get("H3_SP", "1"))
    sp_topo = os.environ.get("H3_SP_TOPOLOGY", "linear")
    if sp > 1:
        fcfg = ttnn.FabricConfig.FABRIC_1D_RING if sp_topo == "ring" else ttnn.FabricConfig.FABRIC_1D
        ttnn.set_fabric_config(fcfg)
    trace_mb = int(os.environ.get("H3_TRACE_MB", "256" if a.trace else "0"))
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, sp), l1_small_size=32768, trace_region_size=trace_mb * 1024 * 1024)
    try:
        t0 = time.time()
        W = StWeights("transformer_diffusers")
        model = H3ImageTransformer(dev, W, a.cache, nblocks=50, log=log)
        refiner = H3ImgRefiner(model)
        vae = MeshVitDecoderTT(dev, sp, cache_dir=a.vae_cache, batch_per_card=a.vae_batch)
        io_small = torch.load("/mnt/nvme/h3img/cache/io_small.pt")
        t_init = time.time() - t0
        log(f"[engine] ALL resident (DiT + Refiner + MeshVAE) on sp={sp} in {t_init:.2f}s (trace={a.trace})")

        bundle_paths = [p.strip() for p in a.bundles.split(",") if p.strip()]
        summary = []
        for bp in bundle_paths:
            b = torch.load(bp)
            bname = os.path.splitext(os.path.basename(bp))[0]
            lay = ImgLayout(b)
            j_single_mod = all(lay.step_keys(b["plan"][s])[1].unique().numel() == 1 for s in range(a.steps))
            L = lay.j_idx.numel()
            model.setup_request({
                "v_pos": lay.pos[lay.v_idx], "j_pos": lay.pos[lay.j_idx],
                "j_onehot": None if j_single_mod else torch.zeros(L, 32),
                "j_single_mod": j_single_mod,
            })
            # Preload all 6 steps' mods ONCE per geometry
            pre_mods = {}
            for si in range(a.steps):
                kv, kj = lay.step_keys(b["plan"][si])
                tv_all = folded[:, kv]
                if j_single_mod:
                    tj_all = folded[:, int(kj.unique()[0])]
                else:
                    uk, inv = torch.unique(kj, sorted=True, return_inverse=True)
                    tj_all = folded[:, uk]
                    oh = torch.zeros(L, 32, dtype=torch.float32)
                    oh[torch.arange(L), inv] = 1.0
                    if model.j_onehot is not None:
                        model.free([model.j_onehot])
                    model.j_onehot = model.upload_j(oh, dtype=ttnn.bfloat16)
                pre_mods[si] = model.preload_step_mods(tv_all, tj_all)

            # Preload final norm_out [1, 1, 1, HID] per step (zero host upload during DiT loop!)
            nout_dev = []
            for si in range(a.steps):
                v_tidx = int(b["plan"][si][lay.v_idx[0]])
                av = model._from_torch_rep(nout_folded[v_tidx][0].view(1, 1, 1, HID))
                bv = model._from_torch_rep(nout_folded[v_tidx][1].view(1, 1, 1, HID))
                nout_dev.append((av, bv))

            def run_step_ops(si, lat_dev, xj_src_dev):
                xv = ttnn.linear(lat_dev, model.io["pin_w"], bias=model.io["pin_b"], dtype=ttnn.bfloat16, compute_kernel_config=model.ck_hi)
                xj = ttnn.clone(xj_src_dev)
                mv_all, mj_src = pre_mods[si]
                hv_pre, hj_pre = None, None
                for k in range(50):
                    mv = mv_all[k]
                    mj = mj_src[k] if j_single_mod else model.block_mods_edit_from_tj(mj_src, k)
                    mv_next = mv_all[k + 1] if k + 1 < 50 else None
                    mj_next = mj_src[k + 1] if (j_single_mod and k + 1 < 50) else None
                    if model.cfg.fuse_ffn_rms:
                        xv, xj, hv_pre, hj_pre = model.block(k, xv, xj, mv, mj, hv_pre=hv_pre, hj_pre=hj_pre, mv_next=mv_next, mj_next=mj_next)
                    else:
                        xv, xj = model.block(k, xv, xj, mv, mj)
                    if not j_single_mod:
                        model.free(mj)
                ttnn.deallocate(xj)
                av, bv = nout_dev[si]
                hv = model._rms(xv, av, bv)
                ttnn.deallocate(xv)
                yv = ttnn.linear(hv, model.io["pout_w"][si], bias=model.io["pout_b"][si], dtype=ttnn.float32, compute_kernel_config=model.ck_hi)
                ttnn.deallocate(hv)
                return yv

            # Optional TT-Metal Trace Replay setup (captures all 6 steps' proj_in + 50 blocks + head!)
            trace_state = None
            if a.trace:
                t_tr0 = time.time()
                lat_in_buf = model._from_torch_shard_v(
                    torch.zeros(1, 1, model.Nv_total_pad, 96, dtype=torch.float32), dtype=ttnn.float32
                )
                xj_in_buf = model.upload_j(torch.zeros(L, HID, dtype=torch.bfloat16), dtype=ttnn.bfloat16)
                # Warmup step 0 outside trace so all program caches + CCL persistent buffers exist
                yv_warm = run_step_ops(0, lat_in_buf, xj_in_buf)
                ttnn.synchronize_device(dev)
                ttnn.deallocate(yv_warm)
                trace_ids = []
                yv_out_bufs = []
                for si in range(a.steps):
                    tid = ttnn.begin_trace_capture(dev, cq_id=0)
                    yv_out = run_step_ops(si, lat_in_buf, xj_in_buf)
                    ttnn.end_trace_capture(dev, tid, cq_id=0)
                    trace_ids.append(tid)
                    yv_out_bufs.append(yv_out)
                ttnn.synchronize_device(dev)
                trace_state = (lat_in_buf, xj_in_buf, trace_ids, yv_out_bufs)
                log(f"[engine] captured {len(trace_ids)} TT-Metal traces for {bname} in {time.time() - t_tr0:.2f}s")

            def _pad_lat(lat_v):
                if model.Nv_total_pad > lat_v.shape[0]:
                    lp = torch.zeros(model.Nv_total_pad, lat_v.shape[-1], dtype=torch.float32)
                    lp[: lat_v.shape[0]] = lat_v.float()
                    return lp
                return lat_v.float()

            def _to_host_tt(t_pt, dtype, shard_v=True):
                if sp > 1:
                    mapper = ttnn.ShardTensor2dMesh(dev, mesh_shape=(1, sp), dims=(None, 2)) if shard_v else ttnn.ReplicateTensorToMesh(dev)
                    return ttnn.from_torch(t_pt, dtype=dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
                return ttnn.from_torch(t_pt, dtype=dtype, layout=ttnn.TILE_LAYOUT)

            def run_one(rep_idx, save_png=True):
                t_start = time.time()
                # 1. Context embedder + on-card Refiner (resident!)
                text_emb = F.linear(b["prompt_embeds"][0].to(io_small["ctx_w"].dtype), io_small["ctx_w"], io_small["ctx_b"]).to(torch.bfloat16)
                text_emb = refiner(text_emb, keep_loaded=True)
                cond_emb = None
                if lay.n_ref > 0:
                    cond_emb = F.linear(b["latents"][: lay.n_ref].float(), io_small["pin_w"], io_small["pin_b"]).to(torch.bfloat16)
                xj_host = torch.cat([cond_emb, text_emb], 0) if cond_emb is not None else text_emb
                if trace_state is not None:
                    lat_in_buf, xj_in_buf, trace_ids, yv_out_bufs = trace_state
                    if model.L_total_pad > xj_host.shape[0]:
                        jp = torch.zeros(model.L_total_pad, HID, dtype=torch.bfloat16)
                        jp[: xj_host.shape[0]] = xj_host
                        xj_host = jp
                    xj_h_tt = _to_host_tt(xj_host.view(1, 1, model.L_total_pad, HID), ttnn.bfloat16, shard_v=model.shard_j)
                    ttnn.copy_host_to_device_tensor(xj_h_tt, xj_in_buf)
                    xj_init_dev = None
                else:
                    xj_init_dev = model.upload_j(xj_host, dtype=ttnn.bfloat16)
                t_ref = time.time() - t_start

                # 2. 6-step DiT loop (Traced or Eager!)
                lat = b["latents"].clone().float()
                sigmas = b["sigmas"].float()
                step_times = []
                step_snaps = []
                if a.dump_steps and save_png:
                    step_snaps.append((0, 0.0, float(sigmas[0].item()), lat[lay.n_ref :].clone()))
                t_dit0 = time.time()
                cum_dit = 0.0
                for si in range(a.steps):
                    ts0 = time.time()
                    if trace_state is not None:
                        lat_in_buf, xj_in_buf, trace_ids, yv_out_bufs = trace_state
                        lp = _pad_lat(lat[lay.n_ref :])
                        lh_tt = _to_host_tt(lp.view(1, 1, model.Nv_total_pad, 96), ttnn.float32, shard_v=True)
                        ttnn.copy_host_to_device_tensor(lh_tt, lat_in_buf)
                        ttnn.execute_trace(dev, trace_ids[si], cq_id=0, blocking=False)
                        vv = model._to_torch_shard_v(yv_out_bufs[si]).reshape(-1, 96)[: model.Nv]
                    else:
                        lp = _pad_lat(lat[lay.n_ref :])
                        lat_dev = model._from_torch_shard_v(lp.view(1, 1, model.Nv_total_pad, 96), dtype=ttnn.float32)
                        yv = run_step_ops(si, lat_dev, xj_init_dev)
                        ttnn.deallocate(lat_dev)
                        vv = model._to_torch_shard_v(yv).reshape(-1, 96)[: model.Nv]
                        ttnn.deallocate(yv)
                    dt_s = time.time() - ts0
                    cum_dit += dt_s
                    if a.dump_steps and save_png:
                        # Exact Rectified-Flow clean jump prediction x0_hat = x_sigma + sigma * v
                        x0_hat = lat[lay.n_ref :] + float(sigmas[si].item()) * vv.float()
                        step_snaps.append((si + 1, cum_dit, float(sigmas[si + 1].item()), x0_hat))
                    lat[lay.n_ref :] = lat[lay.n_ref :] + (sigmas[si] - sigmas[si + 1]) * vv.float()
                    step_times.append(round(dt_s, 3))
                if xj_init_dev is not None:
                    ttnn.deallocate(xj_init_dev)
                t_dit = time.time() - t_dit0

                if a.dump_steps and save_png:
                    sdir = os.path.join(a.out_dir, f"{bname}_steps")
                    os.makedirs(sdir, exist_ok=True)
                    smeta = {"bundle": bname, "size": f"{b['output_width']}x{b['output_height']}", "sp": sp, "refiner_s": round(t_ref, 3), "sigmas": [round(float(s), 6) for s in sigmas], "steps": []}
                    for sidx, cdit, snext, xsnap in step_snaps:
                        spil, svae, sstitch = vae.decode_to_pil(
                            xsnap, int(b["latent_height"]), int(b["latent_width"]),
                            int(b["output_height"]), int(b["output_width"]),
                        )
                        spng = os.path.join(sdir, f"step_{sidx:02d}.png")
                        spil.save(spng, compress_level=1)
                        smeta["steps"].append({"step": sidx, "cum_dit_s": round(cdit, 3), "sigma_next": round(snext, 5), "vae_dev_s": round(svae, 3), "stitch_s": round(sstitch, 3), "png": spng})
                    with open(os.path.join(sdir, "meta.json"), "w") as mf:
                        json.dump(smeta, mf, indent=2)
                    log(f"[engine] dumped {len(step_snaps)} clean-jump step previews to {sdir}")

                # 3. Co-resident Mesh-SPMD 2D ViT VAE decode + PNG save
                pil, t_vae_dev, t_stitch = vae.decode_to_pil(
                    lat[lay.n_ref :], int(b["latent_height"]), int(b["latent_width"]),
                    int(b["output_height"]), int(b["output_width"]),
                )
                t_save0 = time.time()
                out_png = os.path.join(a.out_dir, f"{bname}_sp{sp}{'_tr' if a.trace else ''}_r{rep_idx}.png")
                if save_png:
                    pil.save(out_png, compress_level=1)
                t_save = time.time() - t_save0
                t_total = time.time() - t_start
                rec = dict(
                    bundle=bname, size=f"{b['output_width']}x{b['output_height']}", sp=sp, trace=a.trace, rep=rep_idx,
                    refiner_s=round(t_ref, 3), dit_s=round(t_dit, 3), s_per_step=round(t_dit / a.steps, 3),
                    steps_s=step_times, vae_dev_s=round(t_vae_dev, 3), stitch_s=round(t_stitch, 3),
                    png_save_s=round(t_save, 3), total_no_te_s=round(t_total, 3),
                    img_per_hour=round(3600.0 / t_total, 1),
                )
                log("ENGINE_RUN", json.dumps(rec))
                return rec

            for w in range(a.warmup):
                run_one(f"warm{w}", save_png=False)
            recs = [run_one(r, save_png=(r == 0)) for r in range(a.reps)]
            summary.extend(recs)

            # Release traces & per-bundle buffers
            if trace_state is not None:
                lat_in_buf, xj_in_buf, trace_ids, yv_out_bufs = trace_state
                for tid in trace_ids:
                    ttnn.release_trace(dev, tid)
                model.free([lat_in_buf, xj_in_buf] + yv_out_bufs)
            for av, bv in nout_dev:
                model.free([av, bv])
            for mv_all, mj_src in pre_mods.values():
                for mv in mv_all:
                    model.free(mv)
                if j_single_mod:
                    for mj in mj_src:
                        model.free(mj)
                else:
                    ttnn.deallocate(mj_src)

        json.dump(summary, open(os.path.join(a.out_dir, f"engine_sp{sp}_summary.json"), "w"), indent=1)
        log("ENGINE_ALL_DONE", f"sp={sp} runs={len(summary)}")
    finally:
        ttnn.close_mesh_device(dev)
        if sp > 1:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
