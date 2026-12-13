"""fr1: fused GDN recurrence — trace stability + exploratory timing vs the composite chain.

Realistic module shapes (TP=2): q/k/v [1,T,16,128] bf16 (GQA already expanded), beta/g [1,T,16],
state [1,16,128,128] fp32. T=1 (decode) and T=8 (verify).

Timing is EXPLORATORY: card 3 only, but the host is shared with the df2/attn lanes -> contaminated.
"""
import time

import torch
import ttnn

from models.experimental.gated_attention_gated_deltanet.tt.ttnn_delta_rule_ops import (
    fused_recurrent_gated_delta_rule_ttnn,
    recurrent_gated_delta_rule_decode_inplace_ttnn,
)

dev = ttnn.open_device(device_id=0)


def bf(x):
    return ttnn.from_torch(x.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)


def f32(x):
    return ttnn.from_torch(x.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)


def sync():
    ttnn.synchronize_device(dev)


def to_t(x):
    return ttnn.to_torch(x).float()


def make(T, seed):
    torch.manual_seed(seed)
    q = torch.randn(1, T, 16, 128).bfloat16()
    k = torch.randn(1, T, 16, 128).bfloat16()
    v = torch.randn(1, T, 16, 128).bfloat16()
    beta = torch.sigmoid(torch.randn(1, T, 16)).bfloat16()
    g = (-torch.rand(1, T, 16) * 0.29 - 0.01).bfloat16()
    s0 = (torch.randn(1, 16, 128, 128) * 0.05).float()
    qr = [bf(q[:, r:r + 1]) for r in range(T)]
    kr = [bf(k[:, r:r + 1]) for r in range(T)]
    vr = [bf(v[:, r:r + 1]) for r in range(T)]
    br = [bf(beta[:, r:r + 1]) for r in range(T)]
    gr = [bf(g[:, r:r + 1]) for r in range(T)]
    return dict(q=bf(q), k=bf(k), v=bf(v), beta=bf(beta), g=bf(g), s0=f32(s0), s0t=ttnn.to_torch(f32(s0)),
                rows=(qr, kr, vr, br, gr))


def comp_rows(inp, sb, T):
    qr, kr, vr, br, gr = inp["rows"]
    outs = []
    for r in range(T):
        o, sb = recurrent_gated_delta_rule_decode_inplace_ttnn(
            q=qr[r], k=kr[r], v=vr[r], beta=br[r], g=gr[r], state_buffer=sb, device=dev)
        outs.append(o)
    return outs, sb


def fused_graph(inp, sb, T):
    """The whole per-layer verify/decode recurrence graph as the lever would build it.

    T>1: concat the per-row q/k/v/beta/g, one op with per-token state, copy the last token state
    into the persistent buffer. T==1: one op, copy its final state into the persistent buffer.
    Returns (o, st) and leaves sb advanced."""
    if T == 1:
        o, st = fused_recurrent_gated_delta_rule_ttnn(
            inp["q"], inp["k"], inp["v"], inp["beta"], inp["g"], scale=128 ** -0.5,
            initial_state=sb, device=dev, output_per_token_state=False, high_precision=True)
        ttnn.copy(st, sb)
        return o, st
    qa = ttnn.concat(inp["rows"][0], dim=1, memory_config=ttnn.L1_MEMORY_CONFIG)
    ka = ttnn.concat(inp["rows"][1], dim=1, memory_config=ttnn.L1_MEMORY_CONFIG)
    va = ttnn.concat(inp["rows"][2], dim=1, memory_config=ttnn.L1_MEMORY_CONFIG)
    ba = ttnn.concat(inp["rows"][3], dim=1, memory_config=ttnn.L1_MEMORY_CONFIG)
    ga = ttnn.concat(inp["rows"][4], dim=1, memory_config=ttnn.L1_MEMORY_CONFIG)
    o, st = fused_recurrent_gated_delta_rule_ttnn(
        qa, ka, va, ba, ga, scale=128 ** -0.5, initial_state=sb, device=dev,
        output_per_token_state=True, high_precision=True)
    last = ttnn.reshape(ttnn.slice(st, (0, T - 1, 0, 0, 0), (1, T, 16, 128, 128)), (1, 16, 128, 128))
    ttnn.copy(last, sb)
    return o, st


def pcc(a, b):
    a = torch.as_tensor(a).flatten().double(); b = torch.as_tensor(b).flatten().double()
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def maxd(a, b):
    return float((torch.as_tensor(a).float() - torch.as_tensor(b).float()).abs().max())


def run_eager(T):
    inp = make(T, 100 + T)
    sb_c = f32(inp["s0t"])
    outs_c, sb_c = comp_rows(inp, sb_c, T)
    sync()
    sc = to_t(sb_c)
    sb_f = f32(inp["s0t"])
    o_f, st_f = fused_graph(inp, sb_f, T)
    sync()
    sf = to_t(sb_f)
    print(f"[eager T={T}] state composite-vs-fused pcc={pcc(sc, sf):.7f} max|d|={maxd(sc, sf):.3e}", flush=True)
    return inp


def capture_composite(inp, T):
    sb = f32(inp["s0t"])
    # warm the exact graph (program cache) before capture
    comp_rows(inp, f32(inp["s0t"]), T)
    sync()
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    outs, sb2 = comp_rows(inp, sb, T)
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    return tid, outs, sb2


def capture_fused(inp, T):
    # warm the exact graph (program cache) before capture
    fused_graph(inp, f32(inp["s0t"]), T)
    sync()
    sb = f32(inp["s0t"])
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    o, st = fused_graph(inp, sb, T)
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    return tid, o, st, sb


def replay_time(tid, n):
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    sync()
    t0 = time.perf_counter()
    for _ in range(n):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    sync()
    return (time.perf_counter() - t0) / n * 1e3


for T in (1, 8):
    inp = run_eager(T)
    tc, oc, sbc = capture_composite(inp, T)
    tf, of, stf, sbf = capture_fused(inp, T)
    tc_ms = replay_time(tc, 4)
    tf_ms = replay_time(tf, 4)
    print(f"[traced  T={T}] composite replay {tc_ms:.3f} ms | fused replay {tf_ms:.3f} ms | "
          f"delta {tf_ms - tc_ms:+.3f} ms per layer", flush=True)
    vals = []
    for _ in range(6):
        vals.append((replay_time(tc, 3), replay_time(tf, 3)))
    cs = sorted(v[0] for v in vals); fs = sorted(v[1] for v in vals)
    print(f"[interleaved T={T}] composite med {cs[len(cs)//2]:.3f} | fused med {fs[len(fs)//2]:.3f} | "
          f"delta {fs[len(fs)//2]-cs[len(cs)//2]:+.3f} ms", flush=True)
    # state drift across replays is expected (state advances); only timing matters here

ttnn.close_device(dev)
print("DONE", flush=True)
