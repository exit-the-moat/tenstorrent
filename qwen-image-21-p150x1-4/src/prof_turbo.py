#!/usr/bin/env python3
"""Exact per-op traced timing breakdown of 1 Turbo block (x32) vs full 32-block step."""
import time, torch, ttnn
from qi21_tt import QI21, Cfg, Sampler, open_dev, apply_cli_cfg

cfg = apply_cli_cfg(Cfg(), [("turbo", "1")])
I = torch.load("/opt/ep3/qi21/ref/inputs_moat_1920x1088.pt")
dev = open_dev()
try:
    m = QI21(dev, "/models/qwen-image-2.1", cfg)
    m.prefix(I["emb"]); m.set_image(68, 120)
    s1, g1, s2, g2, so = m.modrows(float(I["timesteps"][0]))
    lat = ttnn.from_torch(I["latents"].reshape(1, 1, -1, 64).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    x = ttnn.linear(lat, m.img_in, compute_kernel_config=m.cc_hi)
    b = m.blocks[0]
    kp, vp = m.kv[0]
    from kernels.qi21_fa_bf8 import qi21_fa_bf8

    def t_op(name, fn, mult=32, n=10):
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
        ms = (time.time() - t0) / n * 1000.0
        ttnn.release_trace(dev, tid)
        print(f"  {name:20s}: {ms:6.3f} ms  x{mult:2d} = {ms*mult:6.1f} ms", flush=True)
        return ms * mult

    h = m.fln.ln_mod(x, s1, out_dtype=ttnn.bfloat8_b)
    qkv = m.mm(h, b["qkv"], out_dtype=ttnn.bfloat8_b)
    q, k, v = m.fheads(qkv, b["nq"], b["nk"], m.icos, m.isin, out_dtype=ttnn.bfloat8_b)
    qt, kt, mc = m._pick_fa_cfg(m.N, m.P)
    o2 = qi21_fa_bf8(dev, q, k, v, kp, vp, logical_nk_img=m.N, logical_nk_pfx=m.P,
                     concat_out=True, out_dtype=ttnn.bfloat8_b, q_chunk_tiles=qt, k_chunk_tiles=kt,
                     math_fidelity=m._pick_fa_fid(), exp_approx=cfg.fa_exp_approx, mcast_mode=mc)
    yo = m.mm(o2, b["o"], out_dtype=ttnn.bfloat8_b)
    h2, x2 = m.fln.addcmul_ln_mod(x, yo, g1, s2, out_dtype=ttnn.bfloat8_b)
    c_f1, cc_f1 = m._mm_cfg_cc(8160, 4096, 24576)
    ff1_raw = ttnn.experimental.minimal_matmul(input_tensor=h2, weight_tensor=b["ff1"], config=c_f1, compute_kernel_config=cc_f1, dtype=ttnn.bfloat8_b, fuse_swiglu=False)
    f = m.fswiglu(ff1_raw, out_dtype=ttnn.bfloat8_b)
    ttnn.synchronize_device(dev)

    tot = 0.0
    tot += t_op("ln_mod (init)", lambda: m.fln.ln_mod(x, s1, out_dtype=ttnn.bfloat8_b), mult=1)
    tot += t_op("mm qkv (bf8)", lambda: m.mm(h, b["qkv"], out_dtype=ttnn.bfloat8_b), mult=32)
    tot += t_op("fused_heads (bf8)", lambda: m.fheads(qkv, b["nq"], b["nk"], m.icos, m.isin, out_dtype=ttnn.bfloat8_b), mult=32)
    tot += t_op(f"qi21_fa_bf8 ({mc})", lambda: qi21_fa_bf8(dev, q, k, v, kp, vp, logical_nk_img=m.N, logical_nk_pfx=m.P,
                                                    concat_out=True, out_dtype=ttnn.bfloat8_b, q_chunk_tiles=qt, k_chunk_tiles=kt,
                                                    math_fidelity=m._pick_fa_fid(), exp_approx=cfg.fa_exp_approx, mcast_mode=mc), mult=32)
    tot += t_op("mm out (bf8)", lambda: m.mm(o2, b["o"], out_dtype=ttnn.bfloat8_b), mult=32)
    tot += t_op("addcmul_ln_mod", lambda: m.fln.addcmul_ln_mod(x, yo, g1, s2, out_dtype=ttnn.bfloat8_b), mult=64)
    tot += t_op("mm ff1_nosw", lambda: ttnn.experimental.minimal_matmul(input_tensor=h2, weight_tensor=b["ff1"],
                                         config=c_f1, compute_kernel_config=cc_f1, dtype=ttnn.bfloat8_b, fuse_swiglu=False), mult=32)
    tot += t_op("fused_swiglu", lambda: m.fswiglu(ff1_raw, out_dtype=ttnn.bfloat8_b), mult=32)
    tot += t_op("mm ff2 (bf8)", lambda: m.mm(f, b["ff2"], out_dtype=ttnn.bfloat8_b), mult=32)
    print(f"  SUM (cool 1.35GHz): {tot:.1f} ms", flush=True)
finally:
    ttnn.close_mesh_device(dev)
