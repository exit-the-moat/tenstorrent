"""fr1: fused GDN recurrence op presence + numerics (one card, tiny + real shapes).

Runs ttnn.transformer.fused_recurrent_gated_delta_rule (via the gated_deltanet python wrapper) vs
the composite recurrent_gated_delta_rule_decode_inplace_ttnn (per row, as fl_gdn2 calls it) vs a
torch CPU naive FLA recurrence. Shape set matches Qwen4-35B-A3B GDN on TP=2: H=8 key heads,
HV=16 value heads, K=V=128, B=1, T=1 and T=8.
"""
import sys
import time

import torch
import ttnn

print("ttnn:", ttnn.__file__, flush=True)
has = hasattr(ttnn.transformer, "fused_recurrent_gated_delta_rule")
print("HAS_FUSED_OP:", has, flush=True)
if not has:
    print("DONE_NOOP", flush=True)
    sys.exit(0)

dev = ttnn.open_device(device_id=0)
print("device open", flush=True)


def tt(x):
    return ttnn.from_torch(x.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)


def to_t(x):
    return ttnn.to_torch(x).float()


def pcc(a, b):
    a = torch.as_tensor(a).flatten().double()
    b = torch.as_tensor(b).flatten().double()
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def maxd(a, b):
    return float((torch.as_tensor(a).float() - torch.as_tensor(b).float()).abs().max())


def l2n(x):  # l2_norm_ttnn contract: x / sqrt(sum(x^2) + 1e-6)
    return x / (x.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()


def naive(q, k, v, beta, g, s0, scale):
    B, T, H, K = q.shape
    HV = v.shape[2]
    G = HV // H
    qn = l2n(q).repeat_interleave(G, dim=2)
    kn = l2n(k).repeat_interleave(G, dim=2)
    S = s0.clone()
    outs, sts = [], []
    for t in range(T):
        S = S * g[:, t].exp().unsqueeze(-1).unsqueeze(-1)
        kt = kn[:, t]
        vread = (kt.unsqueeze(-1) * S).sum(-2)
        u = beta[:, t].unsqueeze(-1) * (v[:, t] - vread)
        S = S + kt.unsqueeze(-1) * u.unsqueeze(-2)
        o = ((qn[:, t] * scale).unsqueeze(-1) * S).sum(-2)
        outs.append(o)
        sts.append(S.clone())
    return torch.stack(outs, 1), torch.stack(sts, 1)


from models.experimental.gated_attention_gated_deltanet.tt.ttnn_delta_rule_ops import (  # noqa: E402
    fused_recurrent_gated_delta_rule_ttnn,
    recurrent_gated_delta_rule_decode_inplace_ttnn,
)


def run_shape(B, T, H, HV, K, V, seed):
    torch.manual_seed(seed)
    q = torch.randn(B, T, H, K)
    k = torch.randn(B, T, H, K)
    v = torch.randn(B, T, HV, V)
    beta = torch.sigmoid(torch.randn(B, T, HV))
    g = -torch.rand(B, T, HV) * 0.29 - 0.01   # ~ -0.01..-0.30 per token, 4k-context decay
    s0 = torch.randn(B, HV, K, V) * 0.05
    scale = K ** -0.5
    o_ref, s_ref = naive(q, k, v, beta, g, s0, scale)

    t0 = time.time()
    o, st = fused_recurrent_gated_delta_rule_ttnn(
        tt(q), tt(k), tt(v), tt(beta), tt(g), scale=scale, initial_state=tt(s0),
        device=dev, output_per_token_state=True, high_precision=True)
    ttnn.synchronize_device(dev)
    o_h, st_h = to_t(o), to_t(st)
    print(f"[fused ] B{B} T{T} H{H} HV{HV} K{K} V{V}: o pcc={pcc(o_h, o_ref):.8f} max|d|={maxd(o_h, o_ref):.3e} | "
          f"state pcc={pcc(st_h, s_ref):.8f} max|d|={maxd(st_h, s_ref):.3e} | shapes o={tuple(o_h.shape)} st={tuple(st_h.shape)} | "
          f"{time.time() - t0:.1f}s", flush=True)

    # per-token state after each token vs naive states, per token
    for t in range(T):
        print(f"    [fused ] token {t}: state pcc={pcc(st_h[:, t], s_ref[:, t]):.8f} max|d|={maxd(st_h[:, t], s_ref[:, t]):.3e}", flush=True)

    # composite chain per row, exactly the fl_gdn2 shape contract: q/k expanded to HV heads first
    qe = q.repeat_interleave(HV // H, dim=2)
    ke = k.repeat_interleave(HV // H, dim=2)
    sb = tt(s0)
    outs, sts = [], []
    for t in range(T):
        o_r, sb = recurrent_gated_delta_rule_decode_inplace_ttnn(
            q=tt(qe[:, t:t + 1]), k=tt(ke[:, t:t + 1]), v=tt(v[:, t:t + 1]),
            beta=tt(beta[:, t:t + 1]), g=tt(g[:, t:t + 1]), state_buffer=sb, device=dev)
        outs.append(to_t(o_r))
        sts.append(to_t(sb).clone())
    o_c = torch.cat(outs, 1)
    s_c = torch.stack(sts, 1)
    print(f"[compl ] B{B} T{T} H{H} HV{HV} K{K} V{V}: o pcc={pcc(o_c, o_ref):.8f} max|d|={maxd(o_c, o_ref):.3e} | "
          f"state pcc={pcc(s_c, s_ref):.8f} max|d|={maxd(s_c, s_ref):.3e}", flush=True)
    print(f"[f-vs-c] o pcc={pcc(o_h, o_c):.8f} max|d|={maxd(o_h, o_c):.3e} | state pcc={pcc(st_h, s_c):.8f} max|d|={maxd(st_h, s_c):.3e}", flush=True)


run_shape(1, 2, 2, 4, 64, 64, 7)     # tiny presence run (GQA 2x)
run_shape(1, 1, 8, 16, 128, 128, 11) # real decode
run_shape(1, 8, 8, 16, 128, 128, 12) # real verify

ttnn.close_device(dev)
print("DONE", flush=True)
