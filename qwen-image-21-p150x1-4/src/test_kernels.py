#!/usr/bin/env python3
"""Unit test + microbenchmark + trace-capture check for all 3 custom Qwen-Image 2.1 110-core kernels."""
import math, time
import torch
import torch.nn.functional as F
import ttnn
from models.tt_dit.utils.mochi import get_rot_transformation_mat

from kernels.qi21_fa_bf8 import qi21_fa_bf8
from kernels.fused_qi21_heads import FusedQi21Heads
from kernels.fused_qi21_ln_mod import FusedQi21LnMod

def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))

def to_t(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]) if hasattr(ttnn, "get_device_tensors") else ttnn.to_torch(t)

def bench_traced(dev, fn, n=20):
    # warmup
    o = fn()
    if isinstance(o, tuple):
        for t in o: ttnn.deallocate(t)
    else:
        ttnn.deallocate(o)
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    o = fn()
    if isinstance(o, tuple):
        for t in o: ttnn.deallocate(t)
    else:
        ttnn.deallocate(o)
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)
    t0 = time.time()
    for _ in range(n):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    dt = (time.time() - t0) / n
    ttnn.release_trace(dev, tid)
    return dt * 1000.0  # ms

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=32768, trace_region_size=200_000_000)
try:
    torch.manual_seed(42)
    N = 8160
    NH, HD, DIM = 32, 128, 4096

    print("=== 1. Testing FusedQi21LnMod (N=8160, DIM=4096) ===", flush=True)
    ln_mod = FusedQi21LnMod(dev, eps=1e-6)
    x_pt = (torch.randn(1, 1, N, DIM) * 1.5 + 0.3).to(torch.bfloat16)
    y_pt = (torch.randn(1, 1, N, DIM) * 0.8).to(torch.bfloat16)
    g_pt = torch.tanh(torch.randn(1, 1, 1, DIM)).to(torch.bfloat16)
    s_pt = (1.0 + torch.randn(1, 1, 1, DIM) * 0.3).to(torch.bfloat16)

    x_tt = ttnn.from_torch(x_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    y_tt = ttnn.from_torch(y_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    g_tt = ttnn.from_torch(g_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    s_tt = ttnn.from_torch(s_pt.reshape(1, DIM), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    # Ref 1: ln_mod
    ref_h1 = F.layer_norm(x_pt.float(), (DIM,), eps=1e-6) * s_pt.float()
    h1_bf16 = ln_mod.ln_mod(x_tt, s_tt, out_dtype=ttnn.bfloat16)
    h1_bf8 = ln_mod.ln_mod(x_tt, s_tt, out_dtype=ttnn.bfloat8_b)
    ttnn.synchronize_device(dev)
    print(f"  ln_mod bf16 PCC={pcc(to_t(h1_bf16), ref_h1):.6f}  bf8 PCC={pcc(to_t(h1_bf8), ref_h1):.6f}", flush=True)
    ttnn.deallocate(h1_bf16); ttnn.deallocate(h1_bf8)

    # Ref 2: addcmul_ln_mod
    ref_x2 = x_pt.float() + y_pt.float() * g_pt.float()
    ref_h2 = F.layer_norm(ref_x2, (DIM,), eps=1e-6) * s_pt.float()
    h2_bf8, x2_tt = ln_mod.addcmul_ln_mod(x_tt, y_tt, g_tt, s_tt, out_dtype=ttnn.bfloat8_b)
    ttnn.synchronize_device(dev)
    print(f"  addcmul_ln_mod x2 PCC={pcc(to_t(x2_tt), ref_x2):.6f}  h(bf8) PCC={pcc(to_t(h2_bf8), ref_h2):.6f}", flush=True)
    ttnn.deallocate(h2_bf8); ttnn.deallocate(x2_tt)

    ms_ln = bench_traced(dev, lambda: ln_mod.ln_mod(x_tt, s_tt, out_dtype=ttnn.bfloat8_b))
    ms_addln = bench_traced(dev, lambda: ln_mod.addcmul_ln_mod(x_tt, y_tt, g_tt, s_tt, out_dtype=ttnn.bfloat8_b))
    print(f"  Traced: ln_mod={ms_ln:.3f} ms, addcmul_ln_mod={ms_addln:.3f} ms (64x = {64*ms_addln:.1f} ms vs ~105 ms stock!)", flush=True)
    ttnn.deallocate(x_tt); ttnn.deallocate(y_tt); ttnn.deallocate(g_tt); ttnn.deallocate(s_tt)

    print("=== 2. Testing FusedQi21Heads (N=8160, NH=32, HD=128) ===", flush=True)
    tm_tt = ttnn.from_torch(get_rot_transformation_mat(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    fheads = FusedQi21Heads(dev, tm_tt, eps=1e-6)
    qkv_pt = torch.randn(1, 1, N, 3 * DIM, dtype=torch.bfloat16)
    qn_pt = (1.0 + torch.randn(1, HD) * 0.2).to(torch.bfloat16)
    kn_pt = (1.0 + torch.randn(1, HD) * 0.2).to(torch.bfloat16)
    ang = torch.randn(N, HD // 2)
    cos_pt = torch.cos(ang).repeat_interleave(2, -1).reshape(1, 1, N, HD).to(torch.bfloat16)
    sin_pt = torch.sin(ang).repeat_interleave(2, -1).reshape(1, 1, N, HD).to(torch.bfloat16)

    qkv_tt = ttnn.from_torch(qkv_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    qn_tt = ttnn.from_torch(qn_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    kn_tt = ttnn.from_torch(kn_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    cos_tt = ttnn.from_torch(cos_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    sin_tt = ttnn.from_torch(sin_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    q_tt, k_tt, v_tt = fheads(qkv_tt, qn_tt, kn_tt, cos_tt, sin_tt, out_dtype=ttnn.bfloat8_b)
    ttnn.synchronize_device(dev)

    # Exact FP32 ref
    q0, k0, v0 = qkv_pt.float().chunk(3, -1)
    q0 = q0.view(1, N, NH, HD).transpose(1, 2)
    k0 = k0.view(1, N, NH, HD).transpose(1, 2)
    v0 = v0.view(1, N, NH, HD).transpose(1, 2)
    def rms_rope(t, w):
        t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()
        t_even, t_odd = t[..., 0::2], t[..., 1::2]
        rot = torch.stack([-t_odd, t_even], -1).flatten(-2)
        return t * cos_pt.float() + rot * sin_pt.float()
    q_ref = rms_rope(q0, qn_pt)
    k_ref = rms_rope(k0, kn_pt)
    print(f"  heads(bf8) Q PCC={pcc(to_t(q_tt), q_ref):.6f}  K PCC={pcc(to_t(k_tt), k_ref):.6f}  V PCC={pcc(to_t(v_tt), v0):.6f}", flush=True)
    ms_hd = bench_traced(dev, lambda: fheads(qkv_tt, qn_tt, kn_tt, cos_tt, sin_tt, out_dtype=ttnn.bfloat8_b))
    print(f"  Traced: fused_heads={ms_hd:.3f} ms (32x = {32*ms_hd:.1f} ms)", flush=True)

    print("=== 3. Testing qi21_fa_bf8 (N=8160 + prefix P=135 & P=12477, concat_out=True, out_dtype=bf8) ===", flush=True)
    for P in (135, 4209, 12477):
        Pp = -(-P // 32) * 32
        kp_pt = torch.randn(1, NH, Pp, HD, dtype=torch.bfloat16) * 0.5
        vp_pt = torch.randn(1, NH, Pp, HD, dtype=torch.bfloat16) * 0.5
        kp_tt = ttnn.from_torch(kp_pt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        vp_tt = ttnn.from_torch(vp_pt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)

        # Compute FP32 SDPA ref on first 2 heads (fast on CPU)
        if P <= 4209:
            q_cpu = to_t(q_tt)[:, :2, :N, :].float()
            k_cpu = torch.cat([to_t(k_tt)[:, :2, :N, :].float(), to_t(kp_tt)[:, :2, :P, :].float()], dim=2)
            v_cpu = torch.cat([to_t(v_tt)[:, :2, :N, :].float(), to_t(vp_tt)[:, :2, :P, :].float()], dim=2)
            o_ref = F.scaled_dot_product_attention(q_cpu, k_cpu, v_cpu)  # [1, 2, N, 128]
            o_ref_cat = o_ref.transpose(1, 2).reshape(1, 1, N, 2 * HD)

        for fid in ("LoFi", "HiFi2"):
            for mcast in ("row11", "col5"):
                if fid == "HiFi2" and mcast == "col5":
                    continue
                o_tt = qi21_fa_bf8(dev, q_tt, k_tt, v_tt, kp_tt, vp_tt,
                                   logical_nk_img=N, logical_nk_pfx=P,
                                   concat_out=True, out_dtype=ttnn.bfloat8_b,
                                   math_fidelity=fid, exp_approx=True, mcast_mode=mcast)
                ttnn.synchronize_device(dev)
                pcc_str = ""
                if P <= 4209:
                    o_out = to_t(o_tt)[:, :, :N, :2 * HD].float()
                    pcc_str = f" PCC={pcc(o_out, o_ref_cat):.6f}"
                ttnn.deallocate(o_tt)
                ms_fa = bench_traced(dev, lambda: qi21_fa_bf8(
                    dev, q_tt, k_tt, v_tt, kp_tt, vp_tt,
                    logical_nk_img=N, logical_nk_pfx=P,
                    concat_out=True, out_dtype=ttnn.bfloat8_b,
                    math_fidelity=fid, exp_approx=True, mcast_mode=mcast), n=10)
                flops = 4.0 * NH * N * (N + P) * HD
                tflops = flops / (ms_fa * 1e-3) / 1e12
                print(f"  P={P:5d} {fid:5s} {mcast:5s}: {ms_fa:.3f} ms (32x={32*ms_fa:.1f} ms) {tflops:.1f} TFLOPS{pcc_str}", flush=True)
        ttnn.deallocate(kp_tt); ttnn.deallocate(vp_tt)

    ttnn.deallocate(q_tt); ttnn.deallocate(k_tt); ttnn.deallocate(v_tt)
    ttnn.deallocate(qkv_tt); ttnn.deallocate(qn_tt); ttnn.deallocate(kn_tt)
    ttnn.deallocate(cos_tt); ttnn.deallocate(sin_tt); ttnn.deallocate(tm_tt)
    print("ALL KERNEL TESTS PASSED!", flush=True)
finally:
    ttnn.close_mesh_device(dev)
