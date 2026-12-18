#!/usr/bin/env python3
"""Sweep minimal_matmul blockings with fp32_dest_acc_en=False (8-tile DEST: sub 2x4 / 4x2) for M=8160 and M=4080."""
import json, time
import torch, ttnn

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=32768, trace_region_size=200_000_000)
try:
    grid = dev.compute_with_storage_grid_size()
    cc_f = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
        fp32_dest_acc_en=False, packer_l1_acc=True)
    cc_t = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True)

    cands = [
        # (mb, kb, nb, sh, sw)
        (8, 8, 8, 2, 4), (8, 8, 8, 4, 2),
        (8, 16, 8, 2, 4), (8, 16, 8, 4, 2),
        (16, 8, 8, 2, 4), (16, 8, 8, 4, 2),
        (8, 8, 16, 2, 4), (8, 8, 16, 4, 2),
        (4, 16, 8, 2, 4), (4, 16, 8, 4, 2),
        (4, 16, 16, 2, 4), (4, 16, 16, 4, 2),
        (8, 12, 8, 2, 4), (8, 4, 8, 2, 4),
        (12, 8, 8, 2, 4), (12, 8, 8, 4, 2),
        (4, 8, 16, 2, 4), (8, 16, 16, 2, 4),
    ]

    shapes = [
        # (name, M, K, N, fuse_swiglu, out_dtype)
        ("qkv", 8160, 4096, 12288, False, ttnn.bfloat16),
        ("out", 8160, 4096, 4096,  False, ttnn.bfloat16),
        ("ff1", 8160, 4096, 24576, True,  ttnn.bfloat8_b),
        ("ff2", 8160, 12288, 4096, False, ttnn.bfloat16),
        ("qkv", 4080, 4096, 12288, False, ttnn.bfloat16),
        ("out", 4080, 4096, 4096,  False, ttnn.bfloat16),
        ("ff1", 4080, 4096, 24576, True,  ttnn.bfloat8_b),
        ("ff2", 4080, 12288, 4096, False, ttnn.bfloat16),
    ]

    best_map = {}
    for name, M, K, N, swiglu, odt in shapes:
        x = ttnn.from_torch(torch.randn(1, 1, M, K, dtype=torch.bfloat16) * 0.1, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        w = ttnn.from_torch(torch.randn(K, N, dtype=torch.bfloat16) * 0.05, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        # First measure old fp32_acc=True baseline for M=8160
        old_tab = {(8160, 4096, 24576): (16, 8, 8, 1, 4), (8160, 12288, 4096): (8, 8, 8, 4, 1),
                   (8160, 4096, 12288): (4, 16, 16, 1, 4), (8160, 4096, 4096): (8, 4, 8, 4, 1)}
        flops = 2.0 * M * K * N

        def meas(blk, cc, n=8):
            mb, kb, nb, sh, sw = blk
            cfg = ttnn.MinimalMatmulConfig(M_block_size=mb, K_block_size=kb, N_block_size=nb, subblock_h=sh, subblock_w=sw, compute_with_storage_grid_size=grid)
            # warmup
            y = ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=w, config=cfg, compute_kernel_config=cc, dtype=odt, fuse_swiglu=swiglu)
            ttnn.deallocate(y); ttnn.synchronize_device(dev)
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            y = ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=w, config=cfg, compute_kernel_config=cc, dtype=odt, fuse_swiglu=swiglu)
            ttnn.deallocate(y)
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.synchronize_device(dev)
            t0 = time.time()
            for _ in range(n):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            dt = (time.time() - t0) / n
            ttnn.release_trace(dev, tid)
            return dt * 1000.0

        old_str = ""
        if (M, K, N) in old_tab:
            ms0 = meas(old_tab[(M, K, N)], cc_t)
            old_str = f" [old fp32_acc=T: {ms0:.3f} ms = {flops/(ms0*1e-3)/1e12:.1f} TF]"

        best_ms = 1e9
        best_blk = None
        for blk in cands:
            try:
                ms = meas(blk, cc_f)
                if ms < best_ms:
                    best_ms, best_blk = ms, blk
            except Exception:
                pass
        tf = flops / (best_ms * 1e-3) / 1e12
        best_map[f"{M},{K},{N}"] = list(best_blk)
        print(f"{name:3s} ({M:4d},{K:5d},{N:5d}) sw={int(swiglu)}: BEST {best_blk} -> {best_ms:.3f} ms ({tf:.1f} TF, 32x={32*best_ms:.1f} ms){old_str}", flush=True)
        ttnn.deallocate(x); ttnn.deallocate(w)

    print("BEST_MAP", json.dumps(best_map), flush=True)
finally:
    ttnn.close_mesh_device(dev)
