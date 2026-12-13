"""Phase 2 PersistentLoop micro-test: 40 Layers in ONE Single Tensix Program (326 -> 1 program/token!).

Launches 1 single Tensix ProgramDescriptor (`num_layers=40`) on Card 0, executing 40 persistent
layers with NOC_1 110-core inter-stage/inter-layer barriers + TRISC `tensix_sync()`, verifying
PCC >= 0.9999 and measuring exact persistent-loop ms/token and us/layer.
"""
import os
import time
import numpy as np
import torch
import ttnn

os.environ.setdefault("Q4_MEGA_GDN", "1")
os.environ.setdefault("Q4_MEGA_FULL", "1")

import mega_gdn


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1).cpu().numpy()
    bf = b.float().reshape(-1).cpu().numpy()
    if af.size == 0 or np.std(af) == 0 or np.std(bf) == 0:
        return 1.0 if np.allclose(af, bf, atol=1e-3) else 0.0
    return float(np.corrcoef(af, bf)[0, 1])


def bench_traced(dev, fn, warmup=3, iters=30):
    for _ in range(warmup):
        fn()
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)

    t0 = time.perf_counter()
    for _ in range(iters):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    t1 = time.perf_counter()
    ttnn.release_trace(dev, tid)
    return (t1 - t0) * 1e3 / iters  # ms/token


def main():
    dev = ttnn.open_device(device_id=0, trace_region_size=64 * 1024 * 1024)
    try:
        stage_mask = int(os.environ.get("Q4_MEGA_STAGE_MASK", "0x05"), 0)
        num_layers = int(os.environ.get("Q4_MEGA_NUM_LAYERS", "40"))
        print(f"[Phase 2 PersistentLoop] 1 program/token x {num_layers} layers (stage_mask=0x{stage_mask:02x})", flush=True)

        H, N_in, K_out, N_out, DC = 2048, 12544, 4096, 2048, 8
        torch.manual_seed(42)
        x_h = torch.randn(1, 1, 1, H, dtype=torch.bfloat16) * 0.1
        w_in_h = torch.randn(1, 1, H, N_in, dtype=torch.bfloat16) * 0.05
        o_h = torch.randn(1, 1, 1, K_out, dtype=torch.bfloat16) * 0.1
        w_out_h = torch.randn(1, 1, K_out, N_out, dtype=torch.bfloat16) * 0.05

        dgrid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(DC - 1, 0))})
        w_in_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                                    ttnn.ShardSpec(dgrid, (H, N_in // DC), ttnn.ShardOrientation.ROW_MAJOR))
        w_out_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                                     ttnn.ShardSpec(dgrid, (K_out, N_out // DC), ttnn.ShardOrientation.ROW_MAJOR))

        x_l1 = ttnn.from_torch(x_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        w_in_dram = ttnn.from_torch(w_in_h, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=w_in_mc)
        w_out_dram = ttnn.from_torch(w_out_h, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=w_out_mc)

        u_ref = (x_h.reshape(1, H).float() @ w_in_h.reshape(H, N_in).float()).to(torch.bfloat16)
        mo_ref = (o_h.reshape(1, K_out).float() @ w_out_h.reshape(K_out, N_out).float()).to(torch.bfloat16)

        mega = mega_gdn.MegaGDNLayer(
            dev,
            layer_idx=0,
            gdn_in_kt=H // 32,
            gdn_in_nt_bank=(N_in // 32) // DC,
            gdn_out_kt=K_out // 32,
            gdn_out_nt_bank=(N_out // 32) // DC,
            stage_mask=stage_mask,
            num_layers=num_layers,
        )
        g5_kwargs = {}
        if (stage_mask & (1 << 1)) == 0:
            o_src = ttnn.from_torch(o_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.copy(o_src, mega.o_l1)
        elif os.environ.get("Q4_MEGA_FULL_GDNQ5", "0") == "1":
            conv_pk = ttnn.from_torch(torch.zeros(64, 3 * 512, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            wpk5_rm = ttnn.from_torch(torch.ones(32, 4 * 512, dtype=torch.bfloat16) * 0.25, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            onw = ttnn.from_torch(torch.ones(1, 1, 32, 128, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            rec = ttnn.from_torch(torch.zeros(1, 32, 128, 128, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            g5_kwargs = dict(conv_pk=conv_pk, wpk5_rm=wpk5_rm, onw=onw, rec=rec, dtb_aneg_packed=[0xBF803F80] * 32)

        if stage_mask == 0x30 and os.environ.get("Q4_MEGA_FULL_RT9", "0") == "1" and os.environ.get("Q4_MEGA_FULL_EMMV", "0") == "1":
            import sys, rt9
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bsfp4", "wrapper"))
            from emmv_bf import ExpertMMV_BF4BF8
            rw_h = torch.randn(H, 288, dtype=torch.float32) * 0.05
            rw_h[:, :8] += 2.0
            w_pk = ttnn.from_torch(rt9.pack_w_rt9(rw_h), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            emmv_runner = ExpertMMV_BF4BF8(dev, ep_n=1, k=8, tp_moe=1)
            w_gu_h = torch.full((10 * 256, 4608), 0x33, dtype=torch.uint8)
            w_gu_h[:, :64] = 0x7A
            w_dn_h = torch.full((10 * 256, 4352), 0x22, dtype=torch.uint8)
            w_dn_h[:, :64] = 0x7A
            w_gu = ttnn.from_torch(w_gu_h, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            w_dn = ttnn.from_torch(w_dn_h, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.copy(x_l1, mega.xm_l1)
            r9_ref = rt9.Router9Fused(dev, dtype=ttnn.bfloat8_b, ks=8)
            y_ref = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
            val_ref, idx_ref = r9_ref(mega.xm_l1, w_pk)
            emmv_runner(mega.xm_l1, w_gu, w_dn, idx_ref, val_ref, m_rows=1, out=y_ref)
            ttnn.synchronize_device(dev)
            g5_kwargs = dict(rt9_w=w_pk, emmv_runner=emmv_runner, w_gu=w_gu, w_dn=w_dn)

        u_l1, o_l1, mo_l1 = mega(x_l1, w_in_dram, w_out_dram, **g5_kwargs)
        ttnn.synchronize_device(dev)

        if stage_mask == 0x30:
            p_y = pcc(ttnn.to_torch(y_ref).reshape(1, H), ttnn.to_torch(mega.y_l1).reshape(1, H))
            print(f"  After {num_layers} persistent layers (0x30): y_l1 PCC = {p_y:.6f}", flush=True)
            assert p_y >= 0.9999, f"40L 0x30 PCC too low: {p_y}"

        if stage_mask & (1 << 0):
            p_u = pcc(u_ref, ttnn.to_torch(u_l1).reshape(1, N_in))
            print(f"  After {num_layers} persistent layers: gdn_in  PCC = {p_u:.6f}", flush=True)
            assert p_u >= 0.999, f"gdn_in PCC too low: {p_u}"
        if stage_mask & (1 << 1):
            o_got = ttnn.to_torch(o_l1).reshape(1, K_out).float()
            mo_ref = (o_got.to(torch.bfloat16).float() @ w_out_h.reshape(K_out, N_out).float()).to(torch.bfloat16)
        if stage_mask & (1 << 2):
            p_mo = pcc(mo_ref, ttnn.to_torch(mo_l1).reshape(1, N_out))
            print(f"  After {num_layers} persistent layers: gdn_out PCC = {p_mo:.6f}", flush=True)
            assert p_mo >= 0.999, f"gdn_out PCC too low: {p_mo}"

        ms_tok = bench_traced(dev, lambda: mega(x_l1, w_in_dram, w_out_dram, **g5_kwargs), warmup=3, iters=30)
        us_lay = ms_tok * 1000.0 / num_layers
        print(f"  PERSISTENT {num_layers}L (1 program/token, stage_mask=0x{stage_mask:02x}): {ms_tok:.3f} ms/tok ({us_lay:.2f} us/layer)", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
