# SPDX-License-Identifier: Apache-2.0
"""Fast in-device kernel sweep for MiniMax-H3-Image on 1c or SP=4.

Sweeps h3_fa_bf8 (mcast_mode, qt, kt, exp_approx) and MinimalMatmulConfig (mb, kb, nb)
for the exact H3-Image shapes (2048^2 & 4736x3552) inside a SINGLE open device session.
"""
import argparse
import json
import os
import sys
import time
import torch
import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.tt_dit.models.transformers.minimax_h3.h3_fa_bf8 import h3_fa_bf8  # noqa: E402
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu  # noqa: E402

HID, NH, HD, FFN = 5376, 56, 128, 14336


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sp", type=int, default=4)
    ap.add_argument("--out", default="/opt/h3img/out/kernel_sweep.json")
    a = ap.parse_args()

    if a.sp > 1:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, a.sp), l1_small_size=32768)
    res = {"sp": a.sp, "fa": [], "mm": []}
    try:
        arch = dev.arch()
        grid = dev.compute_with_storage_grid_size()
        ck_lofi = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
            fp32_dest_acc_en=False, packer_l1_acc=True,
        )

        # 1. FlashAttention sweep for exact 2048^2 and 16 MP (4736x3552) shard shapes
        # (Nq_v_shard, Nk_v_full, Nq_j_shard, Nk_j_full, label)
        fa_shapes = [
            (4096 // a.sp, 4096, 352 // a.sp if a.sp == 1 else ((326 + a.sp * 32 - 1) // (a.sp * 32) * 32), 326, f"2048_sp{a.sp}"),
            (((16428 + a.sp * 32 - 1) // (a.sp * 32) * 32), 16428, 352 // a.sp if a.sp == 1 else ((326 + a.sp * 32 - 1) // (a.sp * 32) * 32), 326, f"16mp_sp{a.sp}"),
        ]
        fa_cfgs = [
            ("col2", 8, 16), ("col2", 8, 24), ("col2", 8, 32),
            ("col5", 8, 16), ("col5", 8, 24), ("col5", 8, 32),
            ("col10", 8, 16), ("col10", 8, 24), ("col10", 8, 32),
            ("row11", 8, 16), ("row11", 8, 24), ("row11", 8, 32),
            ("none", 8, 16), ("none", 8, 32),
        ]
        for nqv, nkv, nqj, nkj, label in fa_shapes:
            nkv_pad = ((nkv + 31) // 32) * 32
            nkj_pad = ((nkj + 31) // 32) * 32
            qv = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NH, nqv, HD]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            kv = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NH, nkv_pad, HD]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            vv = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NH, nkv_pad, HD]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            qj = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NH, nqj, HD]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            kj = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NH, nkj_pad, HD]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            vj = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NH, nkj_pad, HD]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            for mcast, qt, kt in fa_cfgs:
                try:
                    # warmup
                    ov, oj = h3_fa_bf8(dev, qv, kv, vv, qj, kj, vj, q_chunk_tiles=qt, k_chunk_tiles=kt,
                                       mcast_mode=mcast, use_mcast=(mcast != "none"), exp_approx=True,
                                       math_fidelity="LoFi", logical_nk_v=nkv, logical_nk_j=nkj)
                    ttnn.deallocate(ov); ttnn.deallocate(oj)
                    ttnn.synchronize_device(dev)
                    reps = 5
                    t0 = time.time()
                    for _ in range(reps):
                        ov, oj = h3_fa_bf8(dev, qv, kv, vv, qj, kj, vj, q_chunk_tiles=qt, k_chunk_tiles=kt,
                                           mcast_mode=mcast, use_mcast=(mcast != "none"), exp_approx=True,
                                           math_fidelity="LoFi", logical_nk_v=nkv, logical_nk_j=nkj)
                        ttnn.deallocate(ov); ttnn.deallocate(oj)
                    ttnn.synchronize_device(dev)
                    ms = (time.time() - t0) / reps * 1000.0
                    rec = dict(shape=label, mcast=mcast, qt=qt, kt=kt, ms=round(ms, 3), blk50_s=round(ms * 0.05, 3))
                    res["fa"].append(rec)
                    print("FA", json.dumps(rec), flush=True)
                except Exception as e:
                    print(f"FA_ERR {label} {mcast} {qt} {kt}: {e}", flush=True)
            for t in (qv, kv, vv, qj, kj, vj):
                ttnn.deallocate(t)

        # 2. Matmul sweep for exact packed [V|J] shard M sizes (bf8 weight vs bf4 weight!)
        M_list = [1152, 4256] if a.sp == 4 else ([2240, 8416] if a.sp == 2 else [4448, 16800])
        mm_ops = [
            ("qkv", HID, 3 * 7168, False, ttnn.bfloat8_b, ttnn.bfloat16),
            ("out", 7168, HID, False, ttnn.bfloat16, ttnn.bfloat16),
            ("ff1_bf8", HID, 2 * FFN, True, ttnn.bfloat8_b, ttnn.bfloat8_b),
            ("ff2_bf8", FFN, HID, False, ttnn.bfloat8_b, ttnn.bfloat16),
            ("ff1_bf4", HID, 2 * FFN, True, ttnn.bfloat8_b, ttnn.bfloat8_b),
            ("ff2_bf4", FFN, HID, False, ttnn.bfloat8_b, ttnn.bfloat16),
        ]
        cfgs = [
            (4, 8, 8), (4, 8, 12), (4, 6, 12), (4, 12, 8),
            (6, 8, 8), (6, 8, 12),
            (8, 6, 8), (8, 8, 8), (8, 6, 12), (8, 8, 12), (8, 12, 8),
            (12, 6, 8), (12, 8, 8), (12, 6, 12), (12, 8, 12),
            (16, 6, 8), (16, 8, 8),
        ]
        for M in M_list:
            for name, K, N, swiglu, act_dt, out_dt in mm_ops:
                wdt = ttnn.bfloat4_b if name.endswith("_bf4") else ttnn.bfloat8_b
                x = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, K]), act_dt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
                w = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, K, N]), wdt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
                best = None
                for mb, kb, nb in cfgs:
                    if (M // 32) < mb:
                        continue
                    try:
                        cfg = ttnn.MinimalMatmulConfig(
                            M_block_size=mb, K_block_size=kb, N_block_size=nb,
                            subblock_h=2, subblock_w=4, compute_with_storage_grid_size=grid,
                        )
                        y = ttnn.experimental.minimal_matmul(x, w, config=cfg, compute_kernel_config=ck_lofi, dtype=out_dt, fuse_swiglu=swiglu)
                        ttnn.deallocate(y)
                        ttnn.synchronize_device(dev)
                        reps = 6
                        t0 = time.time()
                        for _ in range(reps):
                            y = ttnn.experimental.minimal_matmul(x, w, config=cfg, compute_kernel_config=ck_lofi, dtype=out_dt, fuse_swiglu=swiglu)
                            ttnn.deallocate(y)
                        ttnn.synchronize_device(dev)
                        ms = (time.time() - t0) / reps * 1000.0
                        rec = dict(M=M, op=name, wdt=str(wdt).split(".")[-1], mb=mb, kb=kb, nb=nb, ms=round(ms, 3))
                        res["mm"].append(rec)
                        if best is None or ms < best["ms"]:
                            best = rec
                    except Exception:
                        pass
                print("MM_BEST", json.dumps(best), flush=True)
                ttnn.deallocate(x); ttnn.deallocate(w)

        json.dump(res, open(a.out, "w"), indent=1)
        print("SWEEP_DONE", a.out, flush=True)
    finally:
        ttnn.close_mesh_device(dev)
        if a.sp > 1:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
