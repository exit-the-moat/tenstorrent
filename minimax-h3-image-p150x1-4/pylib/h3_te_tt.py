"""Qwen3-VL-32B decoder layers 0..50 on one p150a (device 2) for the MiniMax H3 conditioning (hidden_states[50]).

The host (h3_te_stream.py, card mode) keeps everything around the layers: tokenisation, embeddings, the vision tower,
the M-RoPE cos/sin, the deepstack features. It writes a request file; this script (in the TT image) runs the 50
layers on the card and writes hidden_states[50] back.

Request: {"h": [L, 5120] fp32 embeddings, "cos"/"sin": [L, 128] rotate-half M-RoPE tables,
          "deepstack": list of [L, 5120] dense adds (zeros off the visual rows) for layers 0..n-1}
Usage: python h3_te_tt.py req.pt resp.pt [--cache /mnt/nvme/h3/cache/te] [--wdtype bf8]
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3_common import StWeights  # noqa: E402

import ttnn  # noqa: E402
from models.tt_dit.utils.matmul import get_matmul_config  # noqa: E402
from models.tt_dit.utils.mochi import get_rot_transformation_mat  # noqa: E402
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu  # noqa: E402

D, NQ, NKV, HD, FF = 5120, 64, 8, 128, 25600
LAYERS = 50  # hidden_states[50] = output of layer index 49
EPS = 1e-6


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


PERM = torch.empty(HD, dtype=torch.long)
PERM[0::2] = torch.arange(HD // 2)
PERM[1::2] = torch.arange(HD // 2, HD)


def to_interleaved(cs):
    """rotate-half table [L, 128] (= cat(f, f)) -> interleaved order for rotary_embedding_llama."""
    return cs[:, PERM]


class TeTT:
    def __init__(self, dev, cache, wdtype):
        self.dev = dev
        os.makedirs(cache, exist_ok=True)
        W = StWeights("text_encoder")
        arch = dev.arch()
        self.ck = ttnn.init_device_compute_kernel_config(arch, math_fidelity=ttnn.MathFidelity.HiFi2,
                                                         math_approx_mode=False, fp32_dest_acc_en=True,
                                                         packer_l1_acc=True)
        self.ck_hi = ttnn.init_device_compute_kernel_config(arch, math_fidelity=ttnn.MathFidelity.HiFi4,
                                                            math_approx_mode=False, fp32_dest_acc_en=True,
                                                            packer_l1_acc=False)
        self.ck_sdpa = ttnn.init_device_compute_kernel_config(arch, math_fidelity=ttnn.MathFidelity.HiFi4,
                                                              math_approx_mode=False, fp32_dest_acc_en=False)
        self.grid = dev.compute_with_storage_grid_size()
        self.trans = ttnn.from_torch(get_rot_transformation_mat(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                     device=dev)

        def tt(name, make, dtype):
            path = os.path.join(cache, f"{name}.{str(dtype).split('.')[-1]}.tensorbin")
            if os.path.exists(path):
                return ttnn.load_tensor(path, device=dev)
            t = ttnn.from_torch(make(), dtype=dtype, layout=ttnn.TILE_LAYOUT)
            ttnn.dump_tensor(path, t)
            return ttnn.to_device(t, dev)

        self.layers = []
        t0 = time.time()
        for i in range(LAYERS):
            p = f"model.language_model.layers.{i}."
            g = lambda k, p=p: W.get(p + k).float()  # noqa: E731

            def qkv(g=g):
                q = g("self_attn.q_proj.weight").view(NQ, HD, D)[:, PERM].reshape(NQ * HD, D)
                k = g("self_attn.k_proj.weight").view(NKV, HD, D)[:, PERM].reshape(NKV * HD, D)
                return torch.cat([q, k, g("self_attn.v_proj.weight")], 0).T.contiguous()

            def mlp(g=g):  # [up | gate] -> fused swiglu silu(gate) * up
                w = torch.cat([g("mlp.up_proj.weight"), g("mlp.gate_proj.weight")], 0).T.contiguous()
                return prepare_for_fused_swiglu(w, ndev=1)

            bf = ttnn.bfloat16
            self.layers.append(dict(
                qkv=tt(f"t{i}.qkv", qkv, wdtype),
                o=tt(f"t{i}.o", lambda g=g: g("self_attn.o_proj.weight").T.contiguous(), wdtype),
                mlp=tt(f"t{i}.mlp", mlp, wdtype),
                down=tt(f"t{i}.down", lambda g=g: g("mlp.down_proj.weight").T.contiguous(), wdtype),
                n_in=tt(f"t{i}.nin", lambda g=g: g("input_layernorm.weight").reshape(1, -1), bf),
                n_post=tt(f"t{i}.npost", lambda g=g: g("post_attention_layernorm.weight").reshape(1, -1), bf),
                qn=tt(f"t{i}.qn", lambda g=g: g("self_attn.q_norm.weight")[PERM].reshape(1, -1), bf),
                kn=tt(f"t{i}.kn", lambda g=g: g("self_attn.k_norm.weight")[PERM].reshape(1, -1), bf),
            ))
            if i % 10 == 9:
                log(f"[te] layers 0..{i} on card {time.time() - t0:.1f}s")
        self.load_s = time.time() - t0

    def mm(self, x, w, swiglu=False, dtype=ttnn.bfloat16):
        cfg = get_matmul_config(x.padded_shape[-2], x.padded_shape[-1], w.padded_shape[-1], self.grid)
        return ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=w, config=cfg,
                                                compute_kernel_config=self.ck, dtype=dtype, fuse_swiglu=swiglu)

    def run(self, h, cos, sin, deepstack):
        dev = self.dev
        L = h.shape[0]
        up = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t.reshape(1, 1, L, -1).contiguous(), dtype=dt,  # noqa
                                                         layout=ttnn.TILE_LAYOUT, device=dev)
        x = up(h.float(), ttnn.float32)
        c, s = up(to_interleaved(cos.float())), up(to_interleaved(sin.float()))
        Lp = (L + 31) // 32 * 32
        q_chunk = 256 if Lp % 256 == 0 else (128 if Lp % 128 == 0 else 32)
        sdpa_cfg = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=self.grid, q_chunk_size=min(q_chunk, Lp),
                                          k_chunk_size=min(q_chunk, Lp), exp_approx_mode=False)
        ds = [up(t.float(), ttnn.float32) for t in deepstack]
        for i, ly in enumerate(self.layers):
            hn = ttnn.rms_norm(x, epsilon=EPS, weight=ly["n_in"], compute_kernel_config=self.ck_hi)
            hb = ttnn.typecast(hn, ttnn.bfloat16)
            ttnn.deallocate(hn)
            qkv = self.mm(hb, ly["qkv"])
            ttnn.deallocate(hb)
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=NQ, num_kv_heads=NKV,
                                                             transpose_k_heads=False,
                                                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(qkv)
            q2 = ttnn.rms_norm(q, epsilon=EPS, weight=ly["qn"], compute_kernel_config=self.ck_hi)
            k2 = ttnn.rms_norm(k, epsilon=EPS, weight=ly["kn"], compute_kernel_config=self.ck_hi)
            ttnn.deallocate(q)
            ttnn.deallocate(k)
            q3 = ttnn.experimental.rotary_embedding_llama(q2, c, s, self.trans, compute_kernel_config=self.ck_hi)
            k3 = ttnn.experimental.rotary_embedding_llama(k2, c, s, self.trans, compute_kernel_config=self.ck_hi)
            ttnn.deallocate(q2)
            ttnn.deallocate(k2)
            o = ttnn.transformer.scaled_dot_product_attention(q3, k3, v, is_causal=True, program_config=sdpa_cfg,
                                                              compute_kernel_config=self.ck_sdpa)
            for t in (q3, k3, v):
                ttnn.deallocate(t)
            o2 = ttnn.experimental.nlp_concat_heads(o, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(o)
            a = self.mm(o2, ly["o"], dtype=ttnn.float32)
            ttnn.deallocate(o2)
            x2 = ttnn.add(x, a)
            ttnn.deallocate(a)
            ttnn.deallocate(x)
            hn = ttnn.rms_norm(x2, epsilon=EPS, weight=ly["n_post"], compute_kernel_config=self.ck_hi)
            hb = ttnn.typecast(hn, ttnn.bfloat16)
            ttnn.deallocate(hn)
            f = self.mm(hb, ly["mlp"], swiglu=True)
            ttnn.deallocate(hb)
            f2 = self.mm(f, ly["down"], dtype=ttnn.float32)
            ttnn.deallocate(f)
            x = ttnn.add(x2, f2)
            ttnn.deallocate(f2)
            ttnn.deallocate(x2)
            if i < len(ds):
                x3 = ttnn.add(x, ds[i])
                ttnn.deallocate(x)
                x = x3
        out = ttnn.to_torch(x).reshape(-1, D)[:L].float()
        ttnn.deallocate(x)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("req")
    ap.add_argument("resp")
    ap.add_argument("--cache", default="/mnt/nvme/h3/cache/te")
    ap.add_argument("--wdtype", default="bf8")
    a = ap.parse_args()
    R = torch.load(a.req)
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=32768)
    try:
        te = TeTT(dev, a.cache, {"bf8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16}[a.wdtype])
        t0 = time.time()
        out = te.run(R["h"], R["cos"], R["sin"], R.get("deepstack", []))
        tr = time.time() - t0
        torch.save({"h50": out, "load_s": te.load_s, "run_s": tr}, a.resp)
        log("TE_DONE", json.dumps(dict(tokens=int(R["h"].shape[0]), load_s=round(te.load_s, 1), run_s=round(tr, 2))))
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
