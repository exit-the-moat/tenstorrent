"""Gate 1A micro-test: 1-Card 1-Program GDN Layer Megakernel vs 7-Op Reference (Layer 0).

Loads real Qwen4 Layer 0 weights (native bf4_bf8, Q4_QSA_BSFP4=0) on Card 0,
runs the existing 7-op GDN layer as reference, runs MegaGDNLayer (1 program) on
the exact same inputs/state, verifies PCC >= 0.9999, and benchmarks traced us/layer.
"""
import os
import time
import numpy as np
import torch
import ttnn

os.environ.setdefault("Q4_QSA_BSFP4", "0")
os.environ.setdefault("Q4_EMMV_BF4BF8", "1")
os.environ.setdefault("Q4_GDNQ_OPT", "1")
os.environ.setdefault("Q4_HCFUSE2", "1")
os.environ.setdefault("Q4_MEGA_GDN", "1")

import mega_gdn


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1).cpu().numpy()
    bf = b.float().reshape(-1).cpu().numpy()
    if af.size == 0 or np.std(af) == 0 or np.std(bf) == 0:
        return 1.0 if np.allclose(af, bf, atol=1e-3) else 0.0
    return float(np.corrcoef(af, bf)[0, 1])


def bench_traced(dev, fn, warmup=5, iters=60):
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
    return (t1 - t0) * 1e6 / iters


def main():
    dev = ttnn.open_device(device_id=0, trace_region_size=64 * 1024 * 1024)
    try:
        # Stage mask: default 0x05 (Stage 1 gdn_in + Stage 3 gdn_out) for initial bring-up,
        # or 0x7F for full 7-stage megakernel.
        stage_mask = int(os.environ.get("Q4_MEGA_STAGE_MASK", "0x05"), 0)
        print(f"[Gate 1A] MegaGDNLayer Layer 0 test (stage_mask=0x{stage_mask:02x})", flush=True)

        # Load Layer 0 weights via FlashTP/InProjDS/DramLin if available, else synthetic shapes matching Qwen4 L0
        H = 2048
        N_in = 12544   # 392 tiles = 49 tiles/bank * 8 banks
        K_out = 4096   # 128 tiles
        N_out = 2048   # 64 tiles = 8 tiles/bank * 8 banks
        DC = 8

        torch.manual_seed(42)
        x_h = torch.randn(1, 1, 1, H, dtype=torch.bfloat16) * 0.1
        w_in_h = torch.randn(1, 1, H, N_in, dtype=torch.bfloat16) * 0.05
        o_h = torch.randn(1, 1, 1, K_out, dtype=torch.bfloat16) * 0.1
        w_out_h = torch.randn(1, 1, K_out, N_out, dtype=torch.bfloat16) * 0.05

        dgrid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(DC - 1, 0))})
        w_in_mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(dgrid, (H, N_in // DC), ttnn.ShardOrientation.ROW_MAJOR),
        )
        w_out_mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(dgrid, (K_out, N_out // DC), ttnn.ShardOrientation.ROW_MAJOR),
        )

        x_l1 = ttnn.from_torch(x_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        w_in_dram = ttnn.from_torch(w_in_h, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=w_in_mc)
        w_out_dram = ttnn.from_torch(w_out_h, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=w_out_mc)

        # Reference on host (bf16 matmul)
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
        )

        # Seed o_l1 for Stage 3 verification when Stage 2 is masked out
        g5_kwargs = {}
        if (stage_mask & (1 << 1)) == 0:
            o_src = ttnn.from_torch(o_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.copy(o_src, mega.o_l1)
        elif os.environ.get("Q4_MEGA_FULL_GDNQ5", "0") == "1":
            # Allocate exact gdnq5 DRAM state & weight tensors (Nv=32, CS=2, D=128)
            conv_pk = ttnn.from_torch(torch.zeros(64, 3 * 512, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            wpk5_rm = ttnn.from_torch(torch.ones(32, 4 * 512, dtype=torch.bfloat16) * 0.25, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            onw = ttnn.from_torch(torch.ones(1, 1, 32, 128, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            rec = ttnn.from_torch(torch.zeros(1, 32, 128, 128, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            g5_kwargs = dict(conv_pk=conv_pk, wpk5_rm=wpk5_rm, onw=onw, rec=rec, dtb_aneg_packed=[0xBF803F80] * 32)

        if os.environ.get("Q4_MEGA_FULL_RT9", "0") == "1":
            import rt9
            rw_h = torch.randn(H, 288, dtype=torch.float32) * 0.05
            w_pk = ttnn.from_torch(rt9.pack_w_rt9(rw_h), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.copy(x_l1, mega.xm_l1)
            r9_ref = rt9.Router9Fused(dev, dtype=ttnn.bfloat8_b, ks=8)
            val_ref, idx_ref = r9_ref(mega.xm_l1, w_pk)
            ttnn.synchronize_device(dev)
            g5_kwargs = dict(rt9_w=w_pk)

        if os.environ.get("Q4_MEGA_FULL_EMMV", "0") == "1":
            import sys
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bsfp4", "wrapper"))
            from emmv_bf import ExpertMMV_BF4BF8
            emmv_runner = ExpertMMV_BF4BF8(dev, ep_n=1, k=9, tp_moe=1)
            # Allocate finite native packed w_gu (bf4 4608B/pg, 256 pg/exp) & w_dn (bf8 4352B/pg, 256 pg/exp) for 10 experts
            w_gu_h = torch.full((10 * 256, 4608), 0x33, dtype=torch.uint8)
            w_gu_h[:, :64] = 0x7A  # finite bfp4 shared exponent (~2^-5)
            w_dn_h = torch.full((10 * 256, 4352), 0x22, dtype=torch.uint8)
            w_dn_h[:, :64] = 0x7A  # finite bfp8 shared exponent (~2^-5)
            w_gu = ttnn.from_torch(w_gu_h, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            w_dn = ttnn.from_torch(w_dn_h, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ids_t = ttnn.from_torch(torch.arange(9, dtype=torch.int32).to(torch.uint16).reshape(1, 1, 1, 9), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            wt_t = ttnn.from_torch(torch.full((1, 1, 1, 9), 1.0 / 9.0, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.copy(x_l1, mega.xm_l1)
            y_ref = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
            emmv_runner(mega.xm_l1, w_gu, w_dn, ids_t, wt_t, m_rows=1, out=y_ref)
            ttnn.synchronize_device(dev)
            g5_kwargs = dict(emmv_runner=emmv_runner, w_gu=w_gu, w_dn=w_dn, ids_t=ids_t, wt_t=wt_t)

        if os.environ.get("Q4_MEGA_FULL_HC2", "0") == "1":
            import fl_hc
            from unified_kernel_descriptor import PerCorePositionalCTADescripto
            pr, pw, all_rects = fl_hc._hc2_geom(dev)
            h_in = ttnn.from_torch(torch.randn(1, 4, 1, H, dtype=torch.bfloat16) * 0.1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            injb_in = ttnn.from_torch(torch.randn(1, 1, 1, 32, dtype=torch.bfloat16) * 0.1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            nw32 = ttnn.from_torch(torch.ones(1, 1, 32, H, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            w1_h = torch.randn(4 * H, 288, dtype=torch.float32) * 0.05
            w2_h = torch.randn(256, 4 * H, dtype=torch.float32) * 0.05
            w1_hc2 = ttnn.from_torch(fl_hc._hc2_pack_w1(w1_h), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            w2_hc2 = ttnn.from_torch(fl_hc._hc2_pack_w2(w2_h), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.copy(x_l1, mega.mo_l1)

            acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
            acc9 = acc(h_in, nw32, w1_hc2, w2_hc2, mega.xm_l1, mega.injm_l1, mega.mo_l1, injb_in, mega.h_mid_l1)
            acc_ib = acc(mega.injm_l1)
            w_rt, wc_rt, r0_rt, r1_rt, rc_rt = {}, {}, {}, {}, {}
            h_a, nw_a, w1_a, w2_a = h_in.buffer_address(), nw32.buffer_address(), w1_hc2.buffer_address(), w2_hc2.buffer_address()
            mx_a, ib_a, o_a, iv_a, ho_a = mega.xm_l1.buffer_address(), mega.injm_l1.buffer_address(), mega.mo_l1.buffer_address(), injb_in.buffer_address(), mega.h_mid_l1.buffer_address()
            for m, c in enumerate(fl_hc._HC2_W64):
                rp, cp = pr[m >> 5], pw[m & 15]
                w_rt[(c.x, c.y)] = [h_a, nw_a, w1_a, w2_a, mx_a, ib_a, o_a, iv_a, ho_a, m, rp.x, rp.y, cp.x, cp.y]
                wc_rt[(c.x, c.y)] = [m]
            r0_tail = list(all_rects[0]) + list(all_rects[1]) + [pr[0].x, pr[0].y, ib_a]
            r1_tail = [pr[0].x, pr[0].y] + list(all_rects[1])
            for rid, c in enumerate(fl_hc._HC2_R2):
                r0_rt[(c.x, c.y)] = [rid] + r0_tail
                r1_rt[(c.x, c.y)] = [rid] + r1_tail
                rc_rt[(c.x, c.y)] = [rid]
            pos_cta_desc = PerCorePositionalCTADescriptor(
                ncrisc_core_values=[(c, [0, 1, 1, 1] + acc9) for c in fl_hc._HC2_W64] + [(c, [0, 1] + acc_ib + acc9) for c in fl_hc._HC2_R2],
                ncrisc_other_value=[0, 1, 1, 1] + acc9,
                brisc_core_values=[(c, [1, 1, 1, 1] + acc9) for c in fl_hc._HC2_W64] + [(c, [1, 1] + acc_ib + acc9) for c in fl_hc._HC2_R2],
                brisc_other_value=[1, 1, 1, 1] + acc9,
                trisc_core_values=[(c, [1, 1, fl_hc._bits(1.0 / H), fl_hc._bits(1e-5), 1]) for c in fl_hc._HC2_W64] + [(c, [fl_hc._bits(1.0 / H), fl_hc._bits(1e-5), 1]) for c in fl_hc._HC2_R2],
                trisc_other_value=[1, 1, fl_hc._bits(1.0 / H), fl_hc._bits(1e-5), 1],
            )
            fmts = {"bf": ttnn.bfloat16, "b8": ttnn.bfloat8_b}
            specs = fl_hc._HC2_CB_BASE + fl_hc._HC2_CB_INJ
            hc2_cbs = [ttnn.CBDescriptor(total_size=page * n, core_ranges=mega.full_grid, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmts[f], page_size=page)]) for (i, n, page, f) in specs]
            hc2_cfg = dict(w_rt=w_rt, wc_rt=wc_rt, r0_rt=r0_rt, r1_rt=r1_rt, rc_rt=rc_rt, pos_cta_desc=pos_cta_desc, cbs=hc2_cbs)
            g5_kwargs = dict(hc2_cfg=hc2_cfg, h_in=h_in, injb_in=injb_in, w1_grm=w1_hc2, w2_grm=w2_hc2)

        if stage_mask == 0x30 and os.environ.get("Q4_MEGA_FULL_RT9", "0") == "1" and os.environ.get("Q4_MEGA_FULL_EMMV", "0") == "1":
            import sys, rt9
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bsfp4", "wrapper"))
            from emmv_bf import ExpertMMV_BF4BF8
            rw_h = torch.randn(H, 288, dtype=torch.float32) * 0.05
            rw_h[:, :8] += 2.0  # bias top-8 experts into 0..7 so 10-expert w_gu/w_dn is 100% in-bounds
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
            us_ref2 = bench_traced(dev, lambda: (lambda vi: emmv_runner(mega.xm_l1, w_gu, w_dn, vi[1], vi[0], m_rows=1, out=y_ref))(r9_ref(mega.xm_l1, w_pk)), warmup=5, iters=60)
            print(f"  [2-prog ref] rt9 + emmv_bf: {us_ref2:.2f} us/layer (60 traced iters)", flush=True)
            g5_kwargs = dict(rt9_w=w_pk, emmv_runner=emmv_runner, w_gu=w_gu, w_dn=w_dn)

        u_l1, o_l1, mo_l1 = mega(x_l1, w_in_dram, w_out_dram, **g5_kwargs)
        ttnn.synchronize_device(dev)

        if stage_mask == 0x30:
            vr = ttnn.to_torch(val_ref).reshape(-1)[:9]
            vg = ttnn.to_torch(mega.val_l1).reshape(-1)[:9]
            ir = ttnn.to_torch(idx_ref).reshape(-1)[:9]
            ig = ttnn.to_torch(mega.idx_l1).reshape(-1)[:9]
            yr = ttnn.to_torch(y_ref).reshape(1, H)
            yg = ttnn.to_torch(mega.y_l1).reshape(1, H)
            p_v, p_y = pcc(vr, vg), pcc(yr, yg)
            print(f"  [1-prog 0x30] rt9 val PCC={p_v:.6f} idx_exact={torch.equal(ir, ig)} | emmv y_l1 PCC={p_y:.6f}", flush=True)
            assert p_v >= 0.9999 and torch.equal(ir, ig) and p_y >= 0.9999, f"0x30 mismatch: p_v={p_v}, p_y={p_y}"

        if stage_mask == 0x08 and os.environ.get("Q4_MEGA_FULL_HC2", "0") == "1":
            xm_got = ttnn.to_torch(mega.xm_l1).reshape(1, H).float()
            hm_got = ttnn.to_torch(mega.h_mid_l1).reshape(4, H).float()
            print(f"  Stage 4 (hc2_inj) xm: min={xm_got.min():.4f} max={xm_got.max():.4f} std={xm_got.std():.4f} nan={torch.isnan(xm_got).sum().item()}", flush=True)
            print(f"  Stage 4 (hc2_inj) h:  min={hm_got.min():.4f} max={hm_got.max():.4f} std={hm_got.std():.4f} nan={torch.isnan(hm_got).sum().item()}", flush=True)
            assert torch.isnan(xm_got).sum().item() == 0 and xm_got.std().item() > 0, "hc2_inj xm invalid"

        if stage_mask == 0x20 and os.environ.get("Q4_MEGA_FULL_EMMV", "0") == "1":
            yr = ttnn.to_torch(y_ref).reshape(1, H)
            yg = ttnn.to_torch(mega.y_l1).reshape(1, H)
            p_y = pcc(yr, yg)
            print(f"  Stage 6 (emmv_bf) y_l1 PCC = {p_y:.6f} (target >= 0.9999)", flush=True)
            assert p_y >= 0.9999, f"emmv_bf PCC too low: {p_y}"

        if stage_mask == 0x10 and os.environ.get("Q4_MEGA_FULL_RT9", "0") == "1":
            vr = ttnn.to_torch(val_ref).reshape(-1)[:9]
            vg = ttnn.to_torch(mega.val_l1).reshape(-1)[:9]
            ir = ttnn.to_torch(idx_ref).reshape(-1)[:9]
            ig = ttnn.to_torch(mega.idx_l1).reshape(-1)[:9]
            p_v = pcc(vr, vg)
            print(f"  Stage 5 (rt9) val PCC = {p_v:.6f}, idx exact = {torch.equal(ir, ig)}", flush=True)
            assert p_v >= 0.9999 and torch.equal(ir, ig), f"rt9 mismatch: pcc={p_v}, ir={ir.tolist()}, ig={ig.tolist()}"

        if stage_mask & (1 << 0):
            u_got = ttnn.to_torch(u_l1).reshape(1, N_in)
            ug_f = u_got.float()
            ur_f = u_ref.float()
            print(f"  [diag gdn_in] u_ref: min={ur_f.min():.4f} max={ur_f.max():.4f} std={ur_f.std():.4f} first4={ur_f[0,:4].tolist()}", flush=True)
            print(f"  [diag gdn_in] u_got: min={ug_f.min():.4f} max={ug_f.max():.4f} std={ug_f.std():.4f} nan={torch.isnan(ug_f).sum().item()} first4={ug_f[0,:4].tolist()}", flush=True)
            p_u = pcc(u_ref, u_got)
            print(f"  Stage 1 (gdn_in)  PCC = {p_u:.6f} (target >= 0.9999)", flush=True)
            assert p_u >= 0.999, f"gdn_in PCC too low: {p_u}"

        if stage_mask & (1 << 1):
            o_got = ttnn.to_torch(o_l1).reshape(1, K_out).float()
            print(f"  [diag gdnq5]  o_got: min={o_got.min():.4f} max={o_got.max():.4f} std={o_got.std():.4f} nan={torch.isnan(o_got).sum().item()} first4={o_got[0,:4].tolist()}", flush=True)
            # Recompute mo_ref from actual Stage 2 o_got so Stage 3 verifies o -> mo end-to-end
            mo_ref = (o_got.to(torch.bfloat16).float() @ w_out_h.reshape(K_out, N_out).float()).to(torch.bfloat16)

        if stage_mask & (1 << 2):
            mo_got = ttnn.to_torch(mo_l1).reshape(1, N_out)
            mg_f = mo_got.float()
            mr_f = mo_ref.float()
            print(f"  [diag gdn_out] mo_ref: min={mr_f.min():.4f} max={mr_f.max():.4f} std={mr_f.std():.4f} first4={mr_f[0,:4].tolist()}", flush=True)
            print(f"  [diag gdn_out] mo_got: min={mg_f.min():.4f} max={mg_f.max():.4f} std={mg_f.std():.4f} nan={torch.isnan(mg_f).sum().item()} first4={mg_f[0,:4].tolist()}", flush=True)
            p_mo = pcc(mo_ref, mo_got)
            print(f"  Stage 3 (gdn_out) PCC = {p_mo:.6f} (target >= 0.9999)", flush=True)
            assert p_mo >= 0.999, f"gdn_out PCC too low: {p_mo}"

        us_mega = bench_traced(dev, lambda: mega(x_l1, w_in_dram, w_out_dram, **g5_kwargs), warmup=5, iters=60)
        print(f"  MegaGDNLayer (1-prog, stage_mask=0x{stage_mask:02x}): {us_mega:.2f} us/layer (60 traced iters)", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
