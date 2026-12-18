#!/usr/bin/env python3
"""img21: minimal_matmul blocking sweep for the DiT shapes (BF8 in, BF8 weights, HiFi2 fp32 acc). 10 calls per timing."""
import itertools, json, sys, time
import torch, ttnn
sys.path.insert(0, "/opt/ep3/qi21/model")
from qi21_tt import open_dev
from models.tt_dit.utils.matmul import get_matmul_config
fid = getattr(ttnn.MathFidelity, sys.argv[1] if len(sys.argv) > 1 else "HiFi2")
dev = open_dev(); g = dev.compute_with_storage_grid_size()
cc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
shapes = [(8160, 4096, 24576, True), (8160, 12288, 4096, False), (8160, 4096, 12288, False), (8160, 4096, 4096, False)]
res = []
try:
    for M, K, N, sw in shapes:
        x = ttnn.from_torch(torch.randn(1, 1, M, K), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        w = ttnn.from_torch(torch.randn(K, N) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        cands = [None] + [(mb, kb, nb, sh, sw_) for mb in (4, 8, 16) for kb in (4, 8, 16) for nb in (4, 8, 16) for sh, sw_ in ((2, 2), (1, 4), (4, 1), (2, 4))
                          if sh * sw_ <= 8 and mb % sh == 0 and nb % sw_ == 0]
        best = None
        for c in cands:
            cfg = get_matmul_config(M, K, N, g) if c is None else ttnn.MinimalMatmulConfig(M_block_size=c[0], K_block_size=c[1], N_block_size=c[2],
                                                                                            subblock_h=c[3], subblock_w=c[4], compute_with_storage_grid_size=g)
            try:
                y = ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=w, config=cfg, compute_kernel_config=cc, dtype=ttnn.bfloat8_b if sw else ttnn.bfloat16, fuse_swiglu=sw)
                ttnn.synchronize_device(dev); ttnn.deallocate(y)
                t0 = time.time()
                for _ in range(10):
                    y = ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=w, config=cfg, compute_kernel_config=cc, dtype=ttnn.bfloat8_b if sw else ttnn.bfloat16, fuse_swiglu=sw)
                    ttnn.deallocate(y)
                ttnn.synchronize_device(dev); dt = (time.time() - t0) / 10
            except Exception as e:
                print("fail", (M, K, N), c, str(e)[:80], flush=True); continue
            tf = 2 * M * K * N / dt / 1e12
            r = dict(shape=(M, K, N), cfg=c, ms=round(dt * 1e3, 3), tflops=round(tf, 1)); res.append(r)
            if best is None or dt < best["ms"] / 1e3: best = r
            if c is None: print("default", r, flush=True)
        print("BEST", best, flush=True)
        ttnn.deallocate(x); ttnn.deallocate(w)
    json.dump(res, open(f"/opt/ep3/qi21/mmbench_{sys.argv[1] if len(sys.argv) > 1 else 'HiFi2'}.json", "w"), indent=0)
finally:
    ttnn.close_mesh_device(dev)
