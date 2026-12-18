"""Qwen3-VL vision tower blocks (27 x width 1152, 16 heads x 72) on one p150a (device 2) for MiniMax H3 references.

The host keeps patch embedding, learned position embedding, the 2D rotary tables, cu_seqlens and the patch mergers
(HF code); this script runs the 27 blocks and returns the hidden states after the deepstack layers (8, 16, 24) and
after the last block. Head dim 72 and MLP width 4304 are not tile multiples: heads are padded to 96 (zero rows/cols,
explicit scale 1/sqrt(72)), the MLP to 4320 with zeros; both exact.

Request (torch.save): {"h": [S, 1152] fp32, "cos"/"sin": [S, 72] rotate-half tables, "cu": [n+1] int (image bounds)}
Response: {"out": {8: [S,1152], 16: ..., 24: ..., 26: ...} bf16, "load_s", "run_s"}
Usage: python h3_vit_tt.py req.pt resp.pt [--cache /mnt/nvme/h3/cache/vit]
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
from models.tt_dit.utils.mochi import get_rot_transformation_mat  # noqa: E402

D, NH, HD, HDP, FF, FFP, NL = 1152, 16, 72, 96, 4304, 4320, 27
KEEP = (8, 16, 24, 26)
FP32_IN = os.environ.get("H3_VIT_FP32_IN", "0") == "1"  # fp32 activations into the linears (tower is small)
EPS = 1e-6

PERM = torch.arange(HD)
PERM[0::2] = torch.arange(HD // 2)
PERM[1::2] = torch.arange(HD // 2, HD)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pad_heads_rows(w, permute):
    """w [3*D, ...] (q|k|v, heads x 72 on the out dim) -> [3*NH*96, ...] with zero pad rows; q/k permuted."""
    rest = w.shape[1:]
    w = w.reshape(3, NH, HD, *rest)
    out = torch.zeros(3, NH, HDP, *rest, dtype=w.dtype)
    for p in range(3):
        wp = w[p][:, PERM] if (permute and p < 2) else w[p]
        out[p, :, :HD] = wp
    return out.reshape(3 * NH * HDP, *rest)


class VitTT:
    def __init__(self, dev, cache):
        self.dev = dev
        os.makedirs(cache, exist_ok=True)
        W = StWeights("text_encoder")
        arch = dev.arch()
        self.ck = ttnn.init_device_compute_kernel_config(arch, math_fidelity=ttnn.MathFidelity.HiFi4,
                                                         math_approx_mode=False, fp32_dest_acc_en=True,
                                                         packer_l1_acc=True)
        self.ck_sdpa = ttnn.init_device_compute_kernel_config(arch, math_fidelity=ttnn.MathFidelity.HiFi4,
                                                              math_approx_mode=False, fp32_dest_acc_en=False)
        self.trans = ttnn.from_torch(get_rot_transformation_mat(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                     device=dev)

        def tt(name, make, dtype=ttnn.bfloat16):
            path = os.path.join(cache, f"{name}.{str(dtype).split('.')[-1]}.tensorbin")
            if os.path.exists(path):
                return ttnn.load_tensor(path, device=dev)
            t = ttnn.from_torch(make(), dtype=dtype, layout=ttnn.TILE_LAYOUT)
            ttnn.dump_tensor(path, t)
            return ttnn.to_device(t, dev)

        t0 = time.time()
        self.blocks = []
        for i in range(NL):
            p = f"model.visual.blocks.{i}."
            g = lambda k, p=p: W.get(p + k).float()  # noqa: E731

            def proj_w(g=g):
                w = g("attn.proj.weight")  # [D_out, D_in], in = heads x 72
                w = w.reshape(D, NH, HD)
                out = torch.zeros(D, NH, HDP)
                out[:, :, :HD] = w
                return out.reshape(D, NH * HDP).T.contiguous()

            def fc1_w(g=g):
                out = torch.zeros(FFP, D)
                out[:FF] = g("mlp.linear_fc1.weight")
                return out.T.contiguous()

            def fc1_b(g=g):
                out = torch.zeros(FFP)
                out[:FF] = g("mlp.linear_fc1.bias")
                return out.reshape(1, -1)

            def fc2_w(g=g):
                out = torch.zeros(D, FFP)
                out[:, :FF] = g("mlp.linear_fc2.weight")
                return out.T.contiguous()

            self.blocks.append(dict(
                qkv_w=tt(f"v{i}.qkv_w", lambda g=g: pad_heads_rows(g("attn.qkv.weight"), True).T.contiguous()),
                qkv_b=tt(f"v{i}.qkv_b", lambda g=g: pad_heads_rows(g("attn.qkv.bias"), True).reshape(1, -1)),
                proj_w=tt(f"v{i}.proj_w", proj_w),
                proj_b=tt(f"v{i}.proj_b", lambda g=g: g("attn.proj.bias").reshape(1, -1)),
                fc1_w=tt(f"v{i}.fc1_w", fc1_w), fc1_b=tt(f"v{i}.fc1_b", fc1_b),
                fc2_w=tt(f"v{i}.fc2_w", fc2_w),
                fc2_b=tt(f"v{i}.fc2_b", lambda g=g: g("mlp.linear_fc2.bias").reshape(1, -1)),
                n1w=tt(f"v{i}.n1w", lambda g=g: g("norm1.weight").reshape(1, -1)),
                n1b=tt(f"v{i}.n1b", lambda g=g: g("norm1.bias").reshape(1, -1)),
                n2w=tt(f"v{i}.n2w", lambda g=g: g("norm2.weight").reshape(1, -1)),
                n2b=tt(f"v{i}.n2b", lambda g=g: g("norm2.bias").reshape(1, -1)),
            ))
        self.load_s = time.time() - t0

    def run(self, h, cos, sin, cu):
        dev, ck = self.dev, self.ck
        S = h.shape[0]
        Sp = (S + 31) // 32 * 32
        c = torch.ones(S, HDP)
        s = torch.zeros(S, HDP)
        c[:, :HD] = cos[:, PERM]
        s[:, :HD] = sin[:, PERM]
        up = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t.reshape(1, 1, S, -1).contiguous(), dtype=dt,  # noqa
                                                         layout=ttnn.TILE_LAYOUT, device=dev)
        x = up(h.float(), ttnn.float32)
        ct, st = up(c), up(s)
        bounds = [int(v) for v in cu] + ([Sp] if Sp > int(cu[-1]) else [])
        cut = ttnn.from_torch(torch.tensor(bounds, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                              device=dev)
        cfg = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=dev.compute_with_storage_grid_size(),
                                     q_chunk_size=256, k_chunk_size=256, exp_approx_mode=False)
        keep = {}
        for i, b in enumerate(self.blocks):
            hn = ttnn.layer_norm(x, epsilon=EPS, weight=b["n1w"], bias=b["n1b"], compute_kernel_config=ck)
            hb = hn if FP32_IN else ttnn.typecast(hn, ttnn.bfloat16)
            if not FP32_IN:
                ttnn.deallocate(hn)
            qkv = ttnn.linear(hb, b["qkv_w"], bias=b["qkv_b"], dtype=ttnn.bfloat16, compute_kernel_config=ck)
            ttnn.deallocate(hb)
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=NH, num_kv_heads=NH,
                                                             transpose_k_heads=False,
                                                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(qkv)
            q2 = ttnn.experimental.rotary_embedding_llama(q, ct, st, self.trans, compute_kernel_config=ck)
            k2 = ttnn.experimental.rotary_embedding_llama(k, ct, st, self.trans, compute_kernel_config=ck)
            ttnn.deallocate(q)
            ttnn.deallocate(k)
            o = ttnn.transformer.scaled_dot_product_attention(q2, k2, v, is_causal=False, cu_window_seqlens=cut,
                                                              scale=HD ** -0.5, program_config=cfg,
                                                              compute_kernel_config=self.ck_sdpa)
            for t in (q2, k2, v):
                ttnn.deallocate(t)
            o2 = ttnn.experimental.nlp_concat_heads(o, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(o)
            a = ttnn.linear(o2, b["proj_w"], bias=b["proj_b"], dtype=ttnn.float32, compute_kernel_config=ck)
            ttnn.deallocate(o2)
            x2 = ttnn.add(x, a)
            ttnn.deallocate(a)
            ttnn.deallocate(x)
            hn = ttnn.layer_norm(x2, epsilon=EPS, weight=b["n2w"], bias=b["n2b"], compute_kernel_config=ck)
            hb = hn if FP32_IN else ttnn.typecast(hn, ttnn.bfloat16)
            if not FP32_IN:
                ttnn.deallocate(hn)
            f = ttnn.linear(hb, b["fc1_w"], bias=b["fc1_b"], dtype=ttnn.float32 if FP32_IN else ttnn.bfloat16, compute_kernel_config=ck)
            ttnn.deallocate(hb)
            fg = ttnn.gelu(f, fast_and_approximate_mode=os.environ.get("H3_VIT_GELU_APPROX", "0") == "1")
            ttnn.deallocate(f)
            f2 = ttnn.linear(fg, b["fc2_w"], bias=b["fc2_b"], dtype=ttnn.float32, compute_kernel_config=ck)
            ttnn.deallocate(fg)
            x = ttnn.add(x2, f2)
            ttnn.deallocate(f2)
            ttnn.deallocate(x2)
            if i in KEEP:
                keep[i] = ttnn.to_torch(x).reshape(-1, D)[:S].float()
        ttnn.deallocate(x)
        return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("req")
    ap.add_argument("resp")
    ap.add_argument("--cache", default="/mnt/nvme/h3/cache/vit")
    a = ap.parse_args()
    R = torch.load(a.req)
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=32768)
    try:
        vit = VitTT(dev, a.cache)
        t0 = time.time()
        out = vit.run(R["h"], R["cos"], R["sin"], R["cu"])
        tr = time.time() - t0
        torch.save({"out": out, "load_s": vit.load_s, "run_s": tr}, a.resp)
        log("VIT_DONE", json.dumps(dict(rows=int(R["h"].shape[0]), load_s=round(vit.load_s, 1), run_s=round(tr, 2))))
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
