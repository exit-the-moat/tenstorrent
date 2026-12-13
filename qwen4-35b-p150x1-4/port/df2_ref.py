"""DFlash2 draft reference (CPU, torch) - D1 parity reference for the Qwen4-35B-A3B draft.

Implements, exactly as the SGLang reference in research/qwen4-refs-dflash2/dflash.py:
  * context projection  ctx = hidden_norm(fc(concat(taps)))          (dflash.py:1340-1366)
  * per-layer context KV: k = rope(k_norm(k_proj(ctx))), v = v_proj(ctx)  (dw2.py:2926-2957)
  * the 5-layer block forward with the grouped dynamic convs          (dflash.py:1078-1139, 901-1040)
  * final norm                                                         (dflash.py:1449-1458)

Semantics fixed here (and documented in research/qwen4-notes/df2.md):
  - GEMM outputs are rounded to BF16 (the projection is the BF16 GEMM output; dflash_grouped_conv.py:30).
  - The grouped conv accumulates in FP32, rounds its output to BF16 before the residual add
    (dflash_grouped_conv.py:10-13).  base and delta are read as BF16 values, then added in FP32.
  - RMSNorm: x * rsqrt(mean(x^2) + eps) * w in FP32, output BF16 (sglang RMSNorm; the fused kernel
    does the same, dflash_grouped_conv.py:95-97).
  - Non-fused residual path: conv output + residual rounded to BF16 for the residual stream, then
    RMSNorm on the BF16 sum (DFlashGroupedConv.finish_add_norm non-fused branch, dflash.py:1040;
    CUDA/CPU never take the MI355X fused branch).
  - Attention: GQA 16 q heads / 2 kv heads, causal, sliding window 2048, scale 1/sqrt(128).
  - Positions: block rows at 64..71; context KV at 0..63.

Inputs are seeded random BF16 and saved to df2_inputs.npz so the tt implementation consumes the
exact same values.
"""
import argparse
import os
import sys

import numpy as np
import torch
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
ROPE_THETA = 1e7
EPS = 1e-6
SCALE = HD ** -0.5

FIELDS = ["input_layernorm", "post_attention_layernorm"]
PROJS = ["q", "k", "v", "o"]


def expected_keys():
    keys = {"fc.weight", "hidden_norm.weight", "norm.weight",
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook"}
    for i in range(NL):
        p = f"layers.{i}."
        keys |= {p + "input_layernorm.weight", p + "post_attention_layernorm.weight"}
        keys |= {p + f"self_attn.{n}_proj.weight" for n in PROJS}
        keys |= {p + "self_attn.q_norm.weight", p + "self_attn.k_norm.weight"}
        keys |= {p + f"mlp.{n}_proj.weight" for n in ("gate", "up", "down")}
        keys |= {p + "attention_conv.base_kernel", p + "attention_conv.kernel_projection.weight"}
        keys |= {p + "mlp_conv.base_kernel", p + "mlp_conv.kernel_projection.weight"}
    return keys


def linear(x, w):
    """BF16 GEMM output of x @ w.T (w is [out, in])."""
    return (x.float() @ w.float().T).to(torch.bfloat16)


def rmsnorm(x, w):
    xf = x.float()
    v = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(v + EPS) * w.float()).to(torch.bfloat16)


def rmsnorm_heads(x, w):
    """RMSNorm over head_dim on the last axis (x [..., 128])."""
    return rmsnorm(x, w)


def cos_sin(positions):
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))
    freqs = torch.outer(positions.float(), inv_freq)          # [P, 64]
    emb = torch.cat([freqs, freqs], dim=-1)                   # [P, 128]
    # The rope kernel reads a BF16 cos/sin table; round the tables like the cache does.
    return emb.cos().to(torch.bfloat16).float(), emb.sin().to(torch.bfloat16).float()


def rotate_half(x):
    x1 = x[..., : HD // 2]
    x2 = x[..., HD // 2:]
    return torch.cat([-x2, x1], dim=-1)


def rope(x, cos, sin):
    """Neox rotary. x [..., 128], cos/sin [..., 128] broadcastable."""
    return (x.float() * cos + rotate_half(x.float()) * sin).to(torch.bfloat16)


def expand_groups(delta, out):
    """delta [M, GROUPS] -> [M, H] (each group value repeated GS times)."""
    return delta.float().repeat_interleave(GS, dim=-1).to(torch.bfloat16)


def grouped_conv(x, delta, base_side):
    """x [BLOCK, H] bf16, delta [BLOCK, TAPS, GROUPS] bf16, base_side [TAPS, H] bf16.
    out[t] = sum_j (base[j,c] + delta[t,j,c//GS]) * x[t-j] for t-j >= 0 (block-local)."""
    m = x.shape[0]
    blocks = x.float().view(m, GROUPS, GS)
    out = torch.zeros((m, GROUPS, GS), dtype=torch.float32)
    for j in range(TAPS):
        coef = base_side[j].float().view(GROUPS, GS) + delta[:, j, :].float().unsqueeze(-1)
        if j == 0:
            xs = blocks
        else:
            xs = torch.zeros_like(blocks)
            xs[j:] = blocks[: m - j]
        out = out + coef * xs
    return out.view(m, H).to(torch.bfloat16)


def attention(q, k_ctx, v_ctx, k_blk, v_blk, positions):
    """q [BLOCK, NH*HD] bf16; k/v ctx [CTX, NKV*HD]; block [BLOCK, NKV*HD].
    Returns [BLOCK, NH*HD] bf16 (before o_proj)."""
    qh = q.float().view(BLOCK, NH, HD)
    kk = torch.cat([k_ctx, k_blk], dim=0).float().view(CTX + BLOCK, NKV, HD)
    vv = torch.cat([v_ctx, v_blk], dim=0).float().view(CTX + BLOCK, NKV, HD)
    kk = kk.repeat_interleave(NH // NKV, dim=1)               # [T, NH, HD]
    vv = vv.repeat_interleave(NH // NKV, dim=1)
    scores = torch.einsum("ihd,jhd->hij", qh, kk) * SCALE      # [NH, BLOCK, T]
    key_pos = torch.arange(CTX + BLOCK).view(1, -1)
    qpos = positions.view(-1, 1)
    allowed = key_pos <= qpos                                  # causal; window 2048 > 72, no effect
    scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("hij,jhd->ihd", probs, vv)
    return out.reshape(BLOCK, NH * HD).to(torch.bfloat16)


def load(sd):
    want = expected_keys()
    got = set(sd.keys())
    if got != want:
        raise SystemExit("checkpoint mismatch: missing=%s unexpected=%s"
                         % (sorted(want - got), sorted(got - want)))
    return sd


def make_inputs(seed=1234):
    g = torch.Generator().manual_seed(seed)
    embeds = torch.randn(BLOCK, H, generator=g).to(torch.bfloat16)
    taps = [torch.randn(CTX, H, generator=g).to(torch.bfloat16) for _ in range(5)]
    return embeds, taps


def forward(sd, embeds, taps, dbg=None):
    positions = torch.arange(CTX, CTX + BLOCK)
    if dbg is None:
        dbg = {}

    # ---- context projection: hidden_norm(fc(concat(taps))) ----
    ctx_cat = torch.cat(taps, dim=-1)                            # [CTX, 5*H]
    ctx = rmsnorm(linear(ctx_cat, sd["fc.weight"]), sd["hidden_norm.weight"])
    dbg["ctx"] = ctx

    cos_c, sin_c = cos_sin(torch.arange(CTX))                    # context positions 0..63
    cos_b, sin_b = cos_sin(positions)                            # block positions 64..71

    x = embeds                                                   # [BLOCK, H]
    residual = x

    for i in range(NL):
        p = f"layers.{i}."
        # first layer: residual = x, h = input_layernorm(x) (no residual add)
        if i == 0:
            h = rmsnorm(x, sd[p + "input_layernorm.weight"])
        else:
            h = rmsnorm(residual, sd[p + "input_layernorm.weight"])

        # ---- attention conv: prepare ----
        attn_kp = sd[p + "attention_conv.kernel_projection.weight"]   # [2*TAPS*G, H]
        a_base = sd[p + "attention_conv.base_kernel"]                 # [2, TAPS, H]
        proj = linear(h, attn_kp)                                     # [BLOCK, 512]
        proj = proj.view(BLOCK, 2, TAPS, GROUPS)
        h_attn = grouped_conv(h, proj[:, 0], a_base[0])               # side 0 on the input
        attn_delta1 = proj[:, 1]                                      # side 1 kept for finish

        # ---- attention ----
        k_proj = sd[p + "self_attn.k_proj.weight"]
        v_proj = sd[p + "self_attn.v_proj.weight"]
        # context KV (appended once per committed token; same ctx for every layer)
        k_ctx = linear(ctx, k_proj).view(CTX, NKV, HD)
        k_ctx = rmsnorm(k_ctx.view(CTX * NKV, HD), sd[p + "self_attn.k_norm.weight"]).view(CTX, NKV, HD)
        k_ctx = rope(k_ctx.repeat_interleave(1, dim=1), cos_c.unsqueeze(1), sin_c.unsqueeze(1))
        v_ctx = linear(ctx, v_proj).view(CTX, NKV, HD)

        q = linear(h_attn, sd[p + "self_attn.q_proj.weight"]).view(BLOCK * NH, HD)
        q = rmsnorm(q, sd[p + "self_attn.q_norm.weight"]).view(BLOCK, NH, HD)
        q = rope(q, cos_b.unsqueeze(1), sin_b.unsqueeze(1))

        k_blk = linear(h_attn, k_proj).view(BLOCK * NKV, HD)
        k_blk = rmsnorm(k_blk, sd[p + "self_attn.k_norm.weight"]).view(BLOCK, NKV, HD)
        k_blk = rope(k_blk, cos_b.unsqueeze(1), sin_b.unsqueeze(1))
        v_blk = linear(h_attn, v_proj).view(BLOCK, NKV, HD)

        dbg[f"L{i}.h_pre"] = h
        dbg[f"L{i}.h_attn"] = h_attn
        dbg[f"L{i}.k_ctx"] = k_ctx
        dbg[f"L{i}.v_ctx"] = v_ctx
        dbg[f"L{i}.k_blk"] = k_blk
        dbg[f"L{i}.q"] = q
        attn_pre = attention(q.reshape(BLOCK, NH * HD), k_ctx.reshape(CTX, NKV * HD),
                             v_ctx.reshape(CTX, NKV * HD), k_blk.reshape(BLOCK, NKV * HD),
                             v_blk.reshape(BLOCK, NKV * HD), positions)
        dbg[f"L{i}.attn_pre"] = attn_pre
        attn = linear(attn_pre, sd[p + "self_attn.o_proj.weight"])    # o_proj
        dbg[f"L{i}.attn"] = attn

        # ---- attention conv: finish (+ residual + post norm) ----
        s = (grouped_conv(attn, attn_delta1, a_base[1]).float() + residual.float()).to(torch.bfloat16)
        residual = s
        dbg[f"L{i}.s_attn"] = s
        h = rmsnorm(s, sd[p + "post_attention_layernorm.weight"])

        # ---- MLP conv: prepare ----
        mlp_kp = sd[p + "mlp_conv.kernel_projection.weight"]
        m_base = sd[p + "mlp_conv.base_kernel"]
        mproj = linear(h, mlp_kp).view(BLOCK, 2, TAPS, GROUPS)
        h_mlp = grouped_conv(h, mproj[:, 0], m_base[0])
        mlp_delta1 = mproj[:, 1]
        dbg[f"L{i}.h_mlp"] = h_mlp

        # ---- MLP ----
        gate = linear(h_mlp, sd[p + "mlp.gate_proj.weight"])
        up = linear(h_mlp, sd[p + "mlp.up_proj.weight"])
        act = (torch.nn.functional.silu(gate.float()) * up.float()).to(torch.bfloat16)
        mlp_out = linear(act, sd[p + "mlp.down_proj.weight"])
        dbg[f"L{i}.mlp"] = mlp_out

        # ---- MLP conv: finish (+ residual) ----
        s = (grouped_conv(mlp_out, mlp_delta1, m_base[1]).float() + residual.float()).to(torch.bfloat16)
        residual = s
        dbg[f"L{i}.s_mlp"] = s

    hidden = rmsnorm(residual, sd["norm.weight"])
    return hidden


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models/df2/model.safetensors")
    ap.add_argument("--out", default=os.path.join(here, "df2_ref_out.npz"))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--taps-npz", default=None, help="D3a real target taps [CTX,5,H]")
    args = ap.parse_args()

    sd = load(load_file(args.model))
    print(f"loaded {len(sd)} tensors from {args.model}", flush=True)

    embeds, taps = make_inputs(args.seed)
    inp = os.path.join(here, "df2_inputs.npz")
    if args.taps_npz:
        if os.path.exists(inp):
            embeds = torch.from_numpy(np.load(inp)["embeds"]).to(torch.bfloat16)
        arr = np.load(args.taps_npz)["taps"]
        assert arr.shape == (CTX, 5, H), f"taps shape {tuple(arr.shape)} != {(CTX, 5, H)}"
        taps = [torch.from_numpy(arr[:, i, :].copy()) for i in range(5)]
        print(f"real taps <- {args.taps_npz} {tuple(arr.shape)}", flush=True)
    else:
        np.savez(inp,
                 embeds=embeds.float().numpy(),
                 **{f"tap{i}": t.float().numpy() for i, t in enumerate(taps)},
                 positions=np.arange(CTX, CTX + BLOCK, dtype=np.int32),
                 seed=np.array([args.seed], dtype=np.int64))
        print(f"inputs -> {inp}", flush=True)

    out = forward(sd, embeds, taps)
    out32 = out.float()
    np.savez(args.out, hidden=out32.numpy())
    print(f"reference hidden {tuple(out.shape)} mean={out32.mean():.5f} std={out32.std():.5f} "
          f"min={out32.min():.4f} max={out32.max():.4f}")
    print(f"reference -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
