# SPDX-License-Identifier: Apache-2.0
"""4-card TP=4 Qwen3-VL-32B Text Encoder (layers 0..49) on Blackhole 1x4 ring mesh.

Shards the 26 GB bf8 weights to 6.5 GB/card so TE can run 4x faster AND stay co-resident in 32 GB GDDR6
alongside the MiniMax-H3-Image DiT + 2D ViT Image VAE!
  - D=5120 (160 tiles -> 40 tiles/card for dim=3 ReduceScatter+AllGather)
  - NQ=64 -> 16 Q heads/card; NKV=8 -> 2 KV heads/card; HD=128
  - FFN=25600 -> 6400/card (200 tiles)
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3img_common import H3_TE_DIR, StWeights, pcc, relerr  # noqa: E402

import ttnn  # noqa: E402
from models.tt_dit.parallel.manager import CCLManager  # noqa: E402
from models.tt_dit.utils.matmul import get_matmul_config  # noqa: E402
from models.tt_dit.utils.mochi import get_rot_transformation_mat  # noqa: E402
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu  # noqa: E402

D, NQ, NKV, HD, FFN, LAYERS = 5120, 64, 8, 128, 25600, 50
EPS = 1e-6

PERM = torch.empty(HD, dtype=torch.long)
PERM[0::2] = torch.arange(HD // 2)
PERM[1::2] = torch.arange(HD // 2, HD)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def to_interleaved(cs):
    return cs[:, PERM]


class TeTP4:
    def __init__(self, dev, ccl: CCLManager, cache_dir="/mnt/nvme/h3img/cache/te_tp4", wdtype=ttnn.bfloat8_b):
        self.dev = dev
        self.ccl = ccl
        self.tp = dev.get_num_devices()
        assert self.tp in (1, 2, 4)
        self.nq_local = NQ // self.tp
        self.nkv_local = NKV // self.tp
        self.ffn_local = FFN // self.tp
        self.cache = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        W = StWeights("", root=H3_TE_DIR)
        arch = dev.arch()
        self.grid = dev.compute_with_storage_grid_size()
        self.ck = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        self.ck_hi = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=False,
        )
        self.ck_sdpa = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=False,
        )
        self.trans = self._rep(get_rot_transformation_mat(), ttnn.bfloat16)

        def tt_shard(name, make_full, dtype, shard_dim):
            fn = f"{name}.tp{self.tp}.{str(dtype).split('.')[-1]}.tensorbin"
            path = os.path.join(cache_dir, fn)
            if os.path.exists(path):
                return ttnn.load_tensor(path, device=dev)
            full = make_full()
            if self.tp == 1:
                t = ttnn.from_torch(full, dtype=dtype, layout=ttnn.TILE_LAYOUT)
                ttnn.dump_tensor(path, t)
                return ttnn.to_device(t, dev)
            # Build on device via ShardTensor2dMesh, dump mesh tensorbin
            t = ttnn.from_torch(
                full, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev,
                mesh_mapper=ttnn.ShardTensor2dMesh(dev, mesh_shape=(1, self.tp), dims=(None, shard_dim)),
            )
            ttnn.dump_tensor(path, t)
            return t

        def tt_rep(name, make_full, dtype):
            fn = f"{name}.rep.{str(dtype).split('.')[-1]}.tensorbin"
            path = os.path.join(cache_dir, fn)
            if os.path.exists(path):
                return ttnn.load_tensor(path, device=dev)
            t = ttnn.from_torch(make_full(), dtype=dtype, layout=ttnn.TILE_LAYOUT)
            ttnn.dump_tensor(path, t)
            if self.tp > 1:
                ttnn.deallocate(t)
                return ttnn.load_tensor(path, device=dev)
            return ttnn.to_device(t, dev)

        bf = ttnn.bfloat16
        self.layers = []
        t0 = time.time()
        for i in range(LAYERS):
            p = f"model.language_model.layers.{i}."
            g = lambda k, p=p: W.get(p + k).float()

            def qkv_sharded(g=g):
                q = g("self_attn.q_proj.weight").view(self.tp, self.nq_local, HD, D)[:, :, PERM].reshape(self.tp, self.nq_local * HD, D)
                k = g("self_attn.k_proj.weight").view(self.tp, self.nkv_local, HD, D)[:, :, PERM].reshape(self.tp, self.nkv_local * HD, D)
                v = g("self_attn.v_proj.weight").view(self.tp, self.nkv_local * HD, D)
                # Concat per rank along out_dim, then concat ranks along dim=1 (N)
                parts = [torch.cat([q[r], k[r], v[r]], dim=0).T.contiguous() for r in range(self.tp)]
                return torch.cat(parts, dim=1).contiguous()  # [D, tp * (nq_l + 2*nkv_l)*HD]

            def mlp_sharded(g=g):
                up = g("mlp.up_proj.weight").view(self.tp, self.ffn_local, D)
                gt = g("mlp.gate_proj.weight").view(self.tp, self.ffn_local, D)
                parts = [
                    prepare_for_fused_swiglu(torch.cat([up[r], gt[r]], dim=0).T.contiguous(), ndev=1)
                    for r in range(self.tp)
                ]
                return torch.cat(parts, dim=1).contiguous()

            self.layers.append(dict(
                qkv=tt_shard(f"t{i}.qkv", qkv_sharded, wdtype, shard_dim=1),
                o=tt_shard(f"t{i}.o", lambda g=g: g("self_attn.o_proj.weight").T.contiguous(), wdtype, shard_dim=0),
                mlp=tt_shard(f"t{i}.mlp", mlp_sharded, wdtype, shard_dim=1),
                down=tt_shard(f"t{i}.down", lambda g=g: g("mlp.down_proj.weight").T.contiguous(), wdtype, shard_dim=0),
                n_in=tt_rep(f"t{i}.nin", lambda g=g: g("input_layernorm.weight").reshape(1, -1), bf),
                n_post=tt_rep(f"t{i}.npost", lambda g=g: g("post_attention_layernorm.weight").reshape(1, -1), bf),
                qn=tt_rep(f"t{i}.qn", lambda g=g: g("self_attn.q_norm.weight")[PERM].reshape(1, -1), bf),
                kn=tt_rep(f"t{i}.kn", lambda g=g: g("self_attn.k_norm.weight")[PERM].reshape(1, -1), bf),
            ))
            if i % 10 == 9:
                log(f"[te_tp{self.tp}] layers 0..{i} on card {time.time() - t0:.1f}s")
        self.load_s = time.time() - t0
        W.drop_cache()

    def _rep(self, t, dtype=ttnn.bfloat16):
        if self.tp > 1:
            return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.dev,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(self.dev))
        return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.dev)

    def _all_reduce(self, x):
        if self.tp == 1:
            return x
        rs = self.ccl.reduce_scatter(x, dim=3, mesh_axis=1, use_persistent_buffer=True)
        ttnn.deallocate(x)
        return self.ccl.all_gather_persistent_buffer(rs, dim=3, mesh_axis=1)

    def mm(self, x, w, swiglu=False, dtype=ttnn.bfloat16):
        cfg = get_matmul_config(x.padded_shape[-2], x.padded_shape[-1], w.padded_shape[-1], self.grid)
        return ttnn.experimental.minimal_matmul(
            input_tensor=x, weight_tensor=w, config=cfg, compute_kernel_config=self.ck,
            dtype=dtype, fuse_swiglu=swiglu,
        )

    def run(self, h, cos, sin, deepstack=()):
        L = h.shape[0]
        up = lambda t, dt=ttnn.bfloat16: self._rep(t.reshape(1, 1, L, -1).contiguous(), dt)
        x = up(h.float(), ttnn.float32)
        c, s = up(to_interleaved(cos.float())), up(to_interleaved(sin.float()))
        Lp = (L + 31) // 32 * 32
        q_chunk = 256 if Lp % 256 == 0 else (128 if Lp % 128 == 0 else 32)
        sdpa_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.grid,
            q_chunk_size=min(q_chunk, Lp), k_chunk_size=min(q_chunk, Lp), exp_approx_mode=False,
        )
        ds = [up(t.float(), ttnn.float32) for t in deepstack]
        for i, ly in enumerate(self.layers):
            hn = ttnn.rms_norm(x, epsilon=EPS, weight=ly["n_in"], compute_kernel_config=self.ck_hi)
            hb = ttnn.typecast(hn, ttnn.bfloat16)
            ttnn.deallocate(hn)
            qkv = self.mm(hb, ly["qkv"])
            ttnn.deallocate(hb)
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv, num_heads=self.nq_local, num_kv_heads=self.nkv_local,
                transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.deallocate(qkv)
            q2 = ttnn.rms_norm(q, epsilon=EPS, weight=ly["qn"], compute_kernel_config=self.ck_hi)
            k2 = ttnn.rms_norm(k, epsilon=EPS, weight=ly["kn"], compute_kernel_config=self.ck_hi)
            ttnn.deallocate(q)
            ttnn.deallocate(k)
            q3 = ttnn.experimental.rotary_embedding_llama(q2, c, s, self.trans, compute_kernel_config=self.ck_hi)
            k3 = ttnn.experimental.rotary_embedding_llama(k2, c, s, self.trans, compute_kernel_config=self.ck_hi)
            ttnn.deallocate(q2)
            ttnn.deallocate(k2)
            o = ttnn.transformer.scaled_dot_product_attention(
                q3, k3, v, is_causal=True, program_config=sdpa_cfg, compute_kernel_config=self.ck_sdpa
            )
            for t in (q3, k3, v):
                ttnn.deallocate(t)
            o2 = ttnn.experimental.nlp_concat_heads(o, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(o)
            a_part = self.mm(o2, ly["o"], dtype=ttnn.bfloat16)
            ttnn.deallocate(o2)
            a = self._all_reduce(a_part)
            a32 = ttnn.typecast(a, ttnn.float32)
            if self.tp == 1:
                ttnn.deallocate(a)
            x2 = ttnn.add(x, a32)
            ttnn.deallocate(a32)
            ttnn.deallocate(x)

            hn = ttnn.rms_norm(x2, epsilon=EPS, weight=ly["n_post"], compute_kernel_config=self.ck_hi)
            hb = ttnn.typecast(hn, ttnn.bfloat16)
            ttnn.deallocate(hn)
            f = self.mm(hb, ly["mlp"], swiglu=True)
            ttnn.deallocate(hb)
            f2_part = self.mm(f, ly["down"], dtype=ttnn.bfloat16)
            ttnn.deallocate(f)
            f2 = self._all_reduce(f2_part)
            f2_32 = ttnn.typecast(f2, ttnn.float32)
            if self.tp == 1:
                ttnn.deallocate(f2)
            x = ttnn.add(x2, f2_32)
            ttnn.deallocate(f2_32)
            ttnn.deallocate(x2)
            if i < len(ds):
                x3 = ttnn.add(x, ds[i])
                ttnn.deallocate(x)
                x = x3
        t_out = ttnn.get_device_tensors(x)[0] if self.tp > 1 else x
        out = ttnn.to_torch(t_out).reshape(-1, D)[:L].float()
        ttnn.deallocate(x)
        ttnn.deallocate(c)
        ttnn.deallocate(s)
        for d in ds:
            ttnn.deallocate(d)
        return out
