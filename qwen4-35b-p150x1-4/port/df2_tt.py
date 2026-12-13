"""DFlash2 draft on tt-metal (p150a, card 2) - D1 parity against df2_ref.py.

Mirrors the reference forward: context projection, per-layer context KV, the 5-layer block
forward with the two grouped dynamic convs, final norm.  Every weight is the real checkpoint
(READ ONLY); inputs and the CPU reference output come from df2_inputs.npz / df2_ref_out.npz.

Precision model (why it matches the fp32 reference): every op is computed on FP32 device
tensors and only the stage boundaries the reference rounds (GEMM output, norm output, conv
output, residual sum, rope, silu product) are rounded to BF16, as df2_ref.py does.  ttnn's
rms_norm is not used: it differs from the fp32 reference by ~1e-2 RMS; the manual fp32
RMSNorm (multiply/mean/rsqrt/scale) matches it bit-exactly after the BF16 round.

GATE: PCC >= 0.999 per row of the final hidden [8, 2048].
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import ttnn
from safetensors.torch import load_file

H = 2048
FF = 6144
NL = 5
NH = 16
NKV = 2
HD = 128
TAPS = 2
GROUPS = 128
GS = H // GROUPS
BLOCK = 8
CTX = 64
EPS = 1e-6
SCALE = HD ** -0.5
QPAD = 64          # query rows padded to q_chunk_size
KPAD = 128         # KV rows padded to a multiple of k_chunk_size (64 ctx + 64 block)


def up(dev, t, dtype=ttnn.float32):
    return ttnn.as_tensor(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG)


def pcc_rows(a, b):
    a = a.float()
    b = b.float()
    a = a - a.mean(dim=-1, keepdim=True)
    b = b - b.mean(dim=-1, keepdim=True)
    return ((a * b).sum(dim=-1) / (a.norm(dim=-1) * b.norm(dim=-1))).tolist()


def cos_sin(positions):
    inv = 1.0 / (1e7 ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))
    freqs = torch.outer(positions.float(), inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)


class Draft:
    def __init__(self, dev, path, base=None):
        self.dev = dev
        sd = load_file(path)
        self.sd = sd
        self.ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False)
        self.pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=dev.compute_with_storage_grid_size(),
            q_chunk_size=QPAD, k_chunk_size=64, exp_approx_mode=False)

        def W(name):
            return up(dev, sd[name].float().T)

        self.fc = W("fc.weight")
        self.hn = up(dev, sd["hidden_norm.weight"].float())
        self.fn = up(dev, sd["norm.weight"].float())
        self.layers = []
        for i in range(NL):
            p = f"layers.{i}."
            lay = dict(
                in_norm=up(dev, sd[p + "input_layernorm.weight"].float()),
                post_norm=up(dev, sd[p + "post_attention_layernorm.weight"].float()),
                q=W(p + "self_attn.q_proj.weight"),
                k=W(p + "self_attn.k_proj.weight"),
                v=W(p + "self_attn.v_proj.weight"),
                o=W(p + "self_attn.o_proj.weight"),
                qn=up(dev, sd[p + "self_attn.q_norm.weight"].float()),
                kn=up(dev, sd[p + "self_attn.k_norm.weight"].float()),
                gate=W(p + "mlp.gate_proj.weight"),
                up=W(p + "mlp.up_proj.weight"),
                down=W(p + "mlp.down_proj.weight"),
                akp=W(p + "attention_conv.kernel_projection.weight"),
                mkp=W(p + "mlp_conv.kernel_projection.weight"),
            )
            for tag, name in (("a", "attention_conv"), ("m", "mlp_conv")):
                bk = sd[p + name + ".base_kernel"].float()   # [2 sides, 2 taps, H]
                lay[tag + "b"] = [[up(dev, bk[s, j].view(1, 1, 1, H)) for j in range(TAPS)]
                                  for s in range(2)]
            self.layers.append(lay)

        E = torch.zeros(GROUPS, H, dtype=torch.float32)
        for g in range(GROUPS):
            E[g, g * GS:(g + 1) * GS] = 1.0
        self.E = up(dev, E)
        self.zero_ctx = ttnn.zeros([1, NKV, 56, HD], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        self.zero_q = ttnn.zeros([1, NH, QPAD - BLOCK, HD], dtype=ttnn.bfloat16,
                                 layout=ttnn.TILE_LAYOUT, device=dev)
        m2 = torch.full((2, BLOCK * NH // 2, CTX + BLOCK), float("-inf"))
        for g in range(2):
            for h in range(NH // 2):
                for r in range(BLOCK):
                    m2[g, h * BLOCK + r, : CTX + r + 1] = 0.0
        self.mask64 = up(dev, m2)
        self.cos_ctx, self.sin_ctx = (up(dev, t.float().view(1, 1, CTX, HD)) for t in cos_sin(torch.arange(CTX)))
        self.cos_blk, self.sin_blk = (up(dev, t.float().view(1, 1, BLOCK, HD))
                                      for t in cos_sin(torch.arange(CTX, CTX + BLOCK)))

    # ---------- precision helpers ----------
    def f32(self, x):
        return ttnn.typecast(x, ttnn.float32)

    def bf16(self, x):
        return ttnn.typecast(x, ttnn.bfloat16)

    def mm32(self, x32, w):
        return ttnn.matmul(x32, w, compute_kernel_config=self.ckc, dtype=ttnn.float32)

    def mm(self, x, w):
        """BF16 GEMM output of x @ w.T (reference `linear`)."""
        return self.bf16(self.mm32(self.f32(x), w))

    def softmax(self, x):
        """Softmax over the last dim; variant chosen with DF2_SM (expmx|exp|ttnn|renorm|stable).

        t_softmax2.py on the D1 score shape [2,64,72] (sigma 1/2/4): ttnn.softmax leaves
        p_max 3.3e-2 and attention-output max 9.5e-2 (output PCC 0.99991); manual exp/sum
        gives 1.0e-3 / 4.8e-3 (0.9999995); max-subtracted exp/sum is equal and safe against
        large logits; numeric_stable makes no difference in this build.  Default expmx.
        """
        mode = os.environ.get("DF2_SM", "expmx")
        if mode in ("exp", "expmx"):
            if mode == "expmx":
                x = ttnn.subtract(x, ttnn.max(x, dim=-1, keepdim=True))
            e = ttnn.exp(x)
            return ttnn.divide(e, ttnn.sum(e, dim=-1, keepdim=True))
        if mode == "renorm":
            p = ttnn.softmax(x, dim=-1)
            return ttnn.divide(p, ttnn.sum(p, dim=-1, keepdim=True))
        if mode == "stable":
            try:
                return ttnn.softmax(x, dim=-1, numeric_stable=True)
            except TypeError:
                pass
        return ttnn.softmax(x, dim=-1)

    def norm(self, x, w):
        x32 = self.f32(x)
        var = ttnn.mean(ttnn.multiply(x32, x32), dim=-1, keepdim=True)
        r = ttnn.rsqrt(ttnn.add(var, EPS))
        return self.bf16(ttnn.multiply(ttnn.multiply(x32, r), w))

    def rope(self, x, cos, sin):
        half = HD // 2
        x32 = self.f32(x)
        x1 = ttnn.slice(x32, [0, 0, 0, 0], [1, x.shape[1], x.shape[2], half])
        x2 = ttnn.slice(x32, [0, 0, 0, half], [1, x.shape[1], x.shape[2], HD])
        rot = ttnn.concat([ttnn.neg(x2), x1], dim=-1)
        return self.bf16(ttnn.add(ttnn.multiply(x32, cos), ttnn.multiply(rot, sin)))

    def shift_down(self, x):
        """[1,1,S,H] -> rows [0, x0, ..., x_{S-2}] (front pad on ROW_MAJOR, then back to TILE)."""
        S = x.shape[2]
        xr = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        p = ttnn.pad(xr, padding=[(0, 0), (0, 0), (1, 0), (0, 0)], value=0.0)
        return ttnn.to_layout(ttnn.slice(p, [0, 0, 0, 0], [1, 1, S, H]), ttnn.TILE_LAYOUT)

    def expand32(self, delta):
        return self.mm32(self.f32(delta), self.E)

    def grouped_conv(self, x, proj_side, base):
        """x [1,1,S,H]; proj_side [1,1,S,TAPS*G] (one side); base [TAPS] f32 [1,1,1,H]."""
        S = x.shape[2]
        d0 = ttnn.slice(proj_side, [0, 0, 0, 0], [1, 1, S, GROUPS])
        d1 = ttnn.slice(proj_side, [0, 0, 0, GROUPS], [1, 1, S, 2 * GROUPS])
        c0 = ttnn.add(self.expand32(d0), base[0])
        c1 = ttnn.add(self.expand32(d1), base[1])
        x32 = self.f32(x)
        out = ttnn.add(ttnn.multiply(c0, x32),
                       ttnn.multiply(c1, self.f32(self.shift_down(x))))
        return self.bf16(out)

    def add_res(self, a, b):
        return self.bf16(ttnn.add(self.f32(a), self.f32(b)))

    # ---------- forward ----------
    def side(self, proj, side):
        S = proj.shape[2]
        return ttnn.slice(proj, [0, 0, 0, side * TAPS * GROUPS],
                          [1, 1, S, (side + 1) * TAPS * GROUPS])

    def ctx_kv(self, ctx):
        out = []
        for lay in self.layers:
            k = ttnn.reshape(self.mm(ctx, lay["k"]), (1, CTX, NKV, HD))
            k = ttnn.reshape(self.norm(k, lay["kn"]), (1, CTX, NKV, HD))
            k = self.rope(ttnn.transpose(k, 1, 2), self.cos_ctx, self.sin_ctx)
            v = ttnn.transpose(ttnn.reshape(self.mm(ctx, lay["v"]), (1, CTX, NKV, HD)), 1, 2)
            out.append((k, v))
        return out

    def layer_attention(self, h, lay, k_ctx, v_ctx, dbg=None, tag=""):
        k = ttnn.reshape(self.mm(h, lay["k"]), (1, BLOCK, NKV, HD))
        k = ttnn.reshape(self.norm(k, lay["kn"]), (1, BLOCK, NKV, HD))
        k = self.rope(ttnn.transpose(k, 1, 2), self.cos_blk, self.sin_blk)      # [1,2,8,128]
        if dbg is not None:
            dbg[tag + "k_blk"] = ttnn.to_torch(k).float().reshape(1, NKV, BLOCK, HD).transpose(1, 2).reshape(BLOCK, NKV, HD)
        v = ttnn.transpose(ttnn.reshape(self.mm(h, lay["v"]), (1, BLOCK, NKV, HD)), 1, 2)
        k_all = ttnn.concat([k_ctx, k], dim=2)                # [1,2,72,128]
        v_all = ttnn.concat([v_ctx, v], dim=2)
        q = ttnn.reshape(self.mm(h, lay["q"]), (1, BLOCK, NH, HD))
        q = self.rope(ttnn.transpose(self.norm(q, lay["qn"]), 1, 2), self.cos_blk, self.sin_blk)
        if dbg is not None:
            dbg[tag + "q"] = ttnn.to_torch(q).float().reshape(1, NH, BLOCK, HD).transpose(1, 2).reshape(BLOCK, NH, HD)
        # manual FP32 GQA attention: group of 8 q heads per KV head, M = heads*rows
        T = CTX + BLOCK
        q2 = ttnn.reshape(self.f32(q), (NKV, (NH // NKV) * BLOCK, HD))
        k2t = ttnn.transpose(ttnn.reshape(self.f32(k_all), (NKV, T, HD)), 1, 2)
        scores = ttnn.multiply(self.mm32(q2, k2t), SCALE)      # [2,64,72]
        scores = ttnn.add(scores, self.mask64)
        probs = self.softmax(scores)
        o = self.mm32(probs, ttnn.reshape(self.f32(v_all), (NKV, T, HD)))   # [2,64,128]
        o = ttnn.reshape(o, (NH, BLOCK, HD))
        o = self.bf16(ttnn.transpose(o, 0, 1))                 # [8,16,128]
        if dbg is not None:
            dbg[tag + "attn_pre"] = ttnn.to_torch(o).float().reshape(BLOCK, NH * HD)
        return self.mm(ttnn.reshape(o, (1, 1, BLOCK, NH * HD)), lay["o"])

    def forward(self, embeds, taps, dbg=None):
        if dbg is None:
            dbg = {}

        def rec(name, t):
            dbg[name] = ttnn.to_torch(t).float().reshape(-1, H)

        # context projection
        ctx_cat = ttnn.reshape(up(self.dev, torch.cat(taps, dim=-1).float()), (1, 1, CTX, 5 * H))
        ctx = self.norm(self.mm(ctx_cat, self.fc), self.hn)
        rec("ctx", ctx)
        kv = self.ctx_kv(ctx)
        for i, (kc, vc) in enumerate(kv):
            dbg[f"L{i}.k_ctx"] = ttnn.to_torch(kc).float().reshape(1, NKV, CTX, HD).transpose(1, 2).reshape(CTX, NKV, HD)
            dbg[f"L{i}.v_ctx"] = ttnn.to_torch(vc).float().reshape(1, NKV, CTX, HD).transpose(1, 2).reshape(CTX, NKV, HD)

        x = ttnn.reshape(up(self.dev, embeds.float()), (1, 1, BLOCK, H))
        x = self.bf16(x)
        residual = x
        for i, lay in enumerate(self.layers):
            h = self.norm(x if i == 0 else residual, lay["in_norm"])
            rec(f"L{i}.h_pre", h)
            proj = self.mm(h, lay["akp"])
            h_attn = self.grouped_conv(h, self.side(proj, 0), lay["ab"][0])
            rec(f"L{i}.h_attn", h_attn)
            attn = self.layer_attention(h_attn, lay, *kv[i], dbg=dbg, tag=f"L{i}.")
            rec(f"L{i}.attn", attn)
            s = self.add_res(self.grouped_conv(attn, self.side(proj, 1), lay["ab"][1]), residual)
            residual = s
            rec(f"L{i}.s_attn", s)
            h = self.norm(s, lay["post_norm"])

            mproj = self.mm(h, lay["mkp"])
            h_mlp = self.grouped_conv(h, self.side(mproj, 0), lay["mb"][0])
            rec(f"L{i}.h_mlp", h_mlp)
            g = ttnn.silu(self.f32(self.mm(h_mlp, lay["gate"])))
            u = self.f32(self.mm(h_mlp, lay["up"]))
            act = self.bf16(ttnn.multiply(g, u))
            mlp = self.mm(act, lay["down"])
            rec(f"L{i}.mlp", mlp)
            s = self.add_res(self.grouped_conv(mlp, self.side(mproj, 1), lay["mb"][1]), residual)
            residual = s
            rec(f"L{i}.s_mlp", s)

        out = self.norm(residual, self.fn)
        return ttnn.to_torch(out).float().reshape(BLOCK, H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models/df2/model.safetensors")
    ap.add_argument("--here", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--gate", type=float, default=0.999)
    ap.add_argument("--taps-npz", default=None, help="D3a real target taps [CTX,5,H]")
    ap.add_argument("--ref", default=None, help="reference hidden npz (default depends on --taps-npz)")
    args = ap.parse_args()

    inp = np.load(os.path.join(args.here, "df2_inputs.npz"))
    embeds = torch.from_numpy(inp["embeds"]).to(torch.bfloat16)
    ttag = ""
    if args.taps_npz:
        arr = np.load(args.taps_npz)["taps"]
        assert arr.shape == (CTX, 5, H), f"taps shape {tuple(arr.shape)}"
        taps = [torch.from_numpy(arr[:, i, :].copy()) for i in range(5)]   # f32, no BF16 round
        ttag = "_taps"
    else:
        taps = [torch.from_numpy(inp[f"tap{i}"]).to(torch.bfloat16) for i in range(5)]
    ref = np.load(args.ref or os.path.join(args.here, "df2_ref_out%s.npz" % ttag))["hidden"]
    ref_t = torch.from_numpy(ref)

    t0 = time.time()
    dev = ttnn.open_device(device_id=0)
    try:
        t1 = time.time()
        d = Draft(dev, args.model)
        print("weights up in %.1fs" % (time.time() - t1), flush=True)
        t2 = time.time()
        out = d.forward(embeds, taps)
        print("forward %.2fs" % (time.time() - t2), flush=True)
    finally:
        ttnn.close_device(dev)

    rows = pcc_rows(out, ref_t)
    diff = (out - ref_t).abs()
    pcc_all = torch.corrcoef(torch.stack([out.flatten(), ref_t.flatten()]))[0, 1].item()
    res = {
        "rows": rows, "min_row_pcc": min(rows), "pcc_all": pcc_all,
        "max_abs": diff.max().item(), "mean_abs": diff.mean().item(),
        "ref_std": ref_t.std().item(), "out_std": out.std().item(),
    }
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    print("row PCC:", " ".join("%.5f" % r for r in rows), flush=True)
    ok = min(rows) >= args.gate
    print("GATE", "PASS" if ok else "FAIL", "min_row_pcc %.5f >= %.4f" % (min(rows), args.gate))
    with open(os.path.join(args.here, "df2_tt_result%s.json" % ttag), "w") as f:
        json.dump(res, f, indent=1)
    print("total %.1fs" % (time.time() - t0), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
