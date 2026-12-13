# Standalone in-tree unit + trace-replay + device-profiler test for Q4_HCFUSE2 and Q4_HCFUSE2_INJ.
# Uses real Qwen4-35B-A3B Layer-0 (gra, grm) and final (hyper_connection_mixer, combine=False) weights on a 1x1 MeshDevice.
import os
import sys
from pathlib import Path

os.environ.setdefault("FLASH_ND", "1")
import torch
import ttnn

from flash_card import EPS, H, HC, PFX, WMAP, GatedResidual, hf
from flash_cfg import HC_LOWRANK
import fl_hc


def pcc(a, b):
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def _load_gr_weights(prefix, combine=True):
    keys = [k for k in WMAP if k.startswith(prefix + ".")]
    return hf(keys)


def _torch_hc_ref(sd, prefix, h_flat, combine=True):
    nw = (sd[f"{prefix}.hc_norm.weight"].float().view(HC, H) + 1.0).to(torch.bfloat16).float()
    wd = sd[f"{prefix}.input_mix_weight_down.weight"].float().T
    wu = sd[f"{prefix}.input_mix_weight_up.weight"].float().T
    x = h_flat.view(HC, H)
    rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    hn = (x * rms * nw).reshape(HC * H).to(torch.bfloat16).float()
    z = torch.nn.functional.silu((hn @ wd) * 0.25)
    g = torch.sigmoid(z @ wu)
    mixed = (g * hn).view(HC, H).sum(0) / 4.0
    if not combine:
        return mixed, None
    wi = sd[f"{prefix}.block_inject_weight.weight"].float().T
    inj = 2.0 * torch.sigmoid((hn @ wi) / 4.0)
    return mixed, inj


def _make_gr(mesh, sd, prefix, combine=True):
    # Build GatedResidual directly without polluting production ttcache
    class _GR:
        pass
    gr = _GR()
    rep = lambda t, dt: ttnn.from_torch(
        t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    nw = sd[f"{prefix}.hc_norm.weight"].float().view(HC, H) + 1.0
    gr.nw = rep(nw.view(1, HC, 1, H).to(torch.bfloat16), ttnn.bfloat16)
    wd = sd[f"{prefix}.input_mix_weight_down.weight"].T
    gr.combine = combine
    if combine:
        wi = sd[f"{prefix}.block_inject_weight.weight"].T
        wdi = torch.cat([wd, torch.nn.functional.pad(wi, (0, 32 - HC))], dim=1)
    else:
        wdi = wd
    gr.ncols = wdi.shape[1]
    gr.wdi = rep(wdi, ttnn.bfloat8_b)
    gr.wu = rep(sd[f"{prefix}.input_mix_weight_up.weight"].T, ttnn.bfloat8_b)
    return gr


def main():
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=16 * 1024 * 1024)
    try:
        p_gra = f"{PFX}layers.0.attn_hyper_connection"
        p_grm = f"{PFX}layers.0.mlp_hyper_connection"
        p_fin = f"{PFX}hyper_connection_mixer"
        sd_gra = _load_gr_weights(p_gra, combine=True)
        sd_grm = _load_gr_weights(p_grm, combine=True)
        sd_fin = _load_gr_weights(p_fin, combine=False)

        # Build baseline (Q4_HCFUSE2=0) and hc2 (Q4_HCFUSE2=1) HCFused instances on MeshDevice
        os.environ["Q4_HCFUSE2"] = "0"
        base_gra = fl_hc.HCFused(_make_gr(mesh, sd_gra, p_gra, True), mesh)
        base_grm = fl_hc.HCFused(_make_gr(mesh, sd_grm, p_grm, True), mesh)
        base_fin = fl_hc.HCFused(_make_gr(mesh, sd_fin, p_fin, False), mesh)

        os.environ["Q4_HCFUSE2"] = "1"
        hc2_gra = fl_hc.HCFused(_make_gr(mesh, sd_gra, p_gra, True), mesh)
        hc2_grm = fl_hc.HCFused(_make_gr(mesh, sd_grm, p_grm, True), mesh)
        hc2_fin = fl_hc.HCFused(_make_gr(mesh, sd_fin, p_fin, False), mesh)
        assert hc2_gra.hc2 and hc2_grm.hc2 and hc2_fin.hc2

        rep = lambda t: ttnn.from_torch(
            t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        host0 = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

        gen = torch.Generator().manual_seed(42)
        h0 = (torch.randn(HC * H, generator=gen) * 0.5).to(torch.bfloat16).float()
        mo = (torch.randn(H, generator=gen) * 0.3).to(torch.bfloat16).float()
        moe = (torch.randn(H, generator=gen) * 0.3).to(torch.bfloat16).float()

        H0 = rep(h0.view(1, HC, 1, H))
        MO = rep(mo.view(1, 1, 1, H))
        MOE = rep(moe.view(1, 1, 1, H))

        # --- Test 1: Plain Q4_HCFUSE2=1, combine=True (real Layer-0 gra) ---
        xb_gra, ibb_gra = base_gra(H0)
        x2_gra, ib2_gra = hc2_gra(H0)
        ttnn.synchronize_device(mesh)
        px = pcc(host0(x2_gra), host0(xb_gra))
        pi = pcc(host0(ib2_gra), host0(ibb_gra))
        mx_ref, iv_ref = _torch_hc_ref(sd_gra, p_gra, h0, True)
        print(f"T1_COMBINE1_GRA: pcc_mix_vs_base={px:.6f} pcc_mix_vs_ref={pcc(host0(x2_gra), mx_ref):.6f} "
              f"pcc_injb_vs_base={pi:.6f} maxdiff={(host0(x2_gra)-host0(xb_gra)).abs().max():.5f}", flush=True)
        assert px >= 0.9999 and pi >= 0.9999

        # --- Test 2: Plain Q4_HCFUSE2=1, combine=False (real final hyper_connection_mixer) ---
        xb_fin, ibb_fin = base_fin(H0)
        x2_fin, ib2_fin = hc2_fin(H0)
        ttnn.synchronize_device(mesh)
        assert ibb_fin is None and ib2_fin is None
        pf = pcc(host0(x2_fin), host0(xb_fin))
        mf_ref, _ = _torch_hc_ref(sd_fin, p_fin, h0, False)
        print(f"T2_COMBINE0_FIN: pcc_mix_vs_base={pf:.6f} pcc_mix_vs_ref={pcc(host0(x2_fin), mf_ref):.6f} "
              f"maxdiff={(host0(x2_fin)-host0(xb_fin)).abs().max():.5f}", flush=True)
        assert pf >= 0.9999

        # --- Test 3: M = 2 fallback when Q4_HCFUSE2=1 ---
        h_m2 = (torch.randn(1, HC, 2, H, generator=gen) * 0.5).to(torch.bfloat16)
        HM2 = rep(h_m2)
        xb_m2, ibb_m2 = base_gra(HM2)
        x2_m2, ib2_m2 = hc2_gra(HM2)
        ttnn.synchronize_device(mesh)
        pm2 = pcc(host0(x2_m2), host0(xb_m2))
        pim2 = pcc(host0(ib2_m2), host0(ibb_m2))
        print(f"T3_M2_FALLBACK:  pcc_mix={pm2:.6f} pcc_injb={pim2:.6f}", flush=True)
        assert pm2 >= 0.9999 and pim2 >= 0.9999

        # --- Test 4: Chained Q4_HCFUSE2_INJ=1 (gra -> grm_inj -> fin_inj) vs baseline chain ---
        # Baseline chain
        b_x0, b_ib0 = base_gra(H0)
        b_h1 = GatedResidual.inject(H0, b_ib0, MO)
        b_xm, b_im = base_grm(b_h1)
        b_h2 = GatedResidual.inject(b_h1, b_im, MOE)
        b_fx, _ = base_fin(b_h2)

        # Fused inject chain (EXACT flash_tp_dec.py sequence!)
        def run_fused_chain(h_in, mo_in, moe_in):
            f_x0, f_iv0 = hc2_gra.call_hc2(h_in, compact_inj=True)
            f_xm, f_ivm, f_h1 = hc2_grm.call_hc2_inj(h_in, f_iv0, mo_in, write_h=True, compact_inj=True)
            f_fx, _ = hc2_fin.call_hc2_inj(f_h1, f_ivm, moe_in, write_h=False, compact_inj=False)
            return f_x0, f_h1, f_xm, f_fx

        f_x0, f_h1, f_xm, f_fx = run_fused_chain(H0, MO, MOE)
        ttnn.synchronize_device(mesh)

        p_x0 = pcc(host0(f_x0), host0(b_x0))
        p_h1 = pcc(host0(f_h1), host0(b_h1))
        p_xm = pcc(host0(f_xm), host0(b_xm))
        p_fx = pcc(host0(f_fx), host0(b_fx))
        print(f"T4_CHAIN_INJ vs base: x0={p_x0:.6f} h1={p_h1:.6f} xm={p_xm:.6f} fx={p_fx:.6f}", flush=True)
        assert min(p_x0, p_h1, p_xm, p_fx) >= 0.9999

        # --- Test 5: Eager warm-up + Trace Capture + 10-iter Trace Replay with changing inputs ---
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        t_x0, t_h1, t_xm, t_fx = run_fused_chain(H0, MO, MOE)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)

        hrep = lambda t: ttnn.from_torch(t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                         mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        min_fx = 1.0
        for step in range(10):
            gs = torch.Generator().manual_seed(1000 + step)
            hs = (torch.randn(HC * H, generator=gs) * 0.5).to(torch.bfloat16).float()
            mos = (torch.randn(H, generator=gs) * 0.3).to(torch.bfloat16).float()
            moes = (torch.randn(H, generator=gs) * 0.3).to(torch.bfloat16).float()
            ttnn.copy_host_to_device_tensor(hrep(hs.view(1, HC, 1, H)), H0)
            ttnn.copy_host_to_device_tensor(hrep(mos.view(1, 1, 1, H)), MO)
            ttnn.copy_host_to_device_tensor(hrep(moes.view(1, 1, 1, H)), MOE)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)

            # Torch fp32 reference for full 3-HC + 2-inject chain
            _, iv0_r = _torch_hc_ref(sd_gra, p_gra, hs, True)
            h1_r = (hs.view(HC, H) + iv0_r.view(HC, 1) * mos.view(1, H)).to(torch.bfloat16).float().flatten()
            _, ivm_r = _torch_hc_ref(sd_grm, p_grm, h1_r, True)
            h2_r = (h1_r.view(HC, H) + ivm_r.view(HC, 1) * moes.view(1, H)).to(torch.bfloat16).float().flatten()
            fx_r, _ = _torch_hc_ref(sd_fin, p_fin, h2_r, False)
            min_fx = min(min_fx, pcc(host0(t_fx), fx_r))
        ttnn.release_trace(mesh, tid)
        print(f"T5_TRACE_REPLAY 10 steps (3-HC + 2-inject chain) min_pcc_fx={min_fx:.6f}", flush=True)
        assert min_fx >= 0.9999

        # --- Test 6: Optional device-profiler microbenchmark ---
        if os.environ.get("HC2_TIME", "0") == "1":
            sys.path.insert(0, "/w/runs/pb47")
            import pb47_s3_dev as D
            iters = int(os.environ.get("HC2_ITERS", "20"))
            _, iv0_compact = hc2_gra.call_hc2(H0, compact_inj=True)
            ttnn.synchronize_device(mesh)
            def fn_base5(): base_gra(H0)
            def fn_inj(): GatedResidual.inject(H0, ibb_gra, MO)
            def fn_hc2_c1(): hc2_gra(H0)
            def fn_hc2_c0(): hc2_fin(H0)
            def fn_hc2_fi(): hc2_grm.call_hc2_inj(H0, iv0_compact, MO, write_h=True, compact_inj=True)
            t_base5 = D.timeit_dev(mesh, fn_base5, iters)
            t_inj = D.timeit_dev(mesh, fn_inj, iters)
            t_hc2_c1 = D.timeit_dev(mesh, fn_hc2_c1, iters)
            t_hc2_c0 = D.timeit_dev(mesh, fn_hc2_c0, iters)
            t_hc2_fi = D.timeit_dev(mesh, fn_hc2_fi, iters)
            print(f"T6_DEV_TIMING (n={iters}, 1x1 MeshDevice, real weights):", flush=True)
            print(f"  baseline_fl_hc={t_base5:.2f} us | inject={t_inj:.2f} us | base+inj={t_base5+t_inj:.2f} us", flush=True)
            print(f"  Q4_HCFUSE2=1 (c1)={t_hc2_c1:.2f} us | (c0/final)={t_hc2_c0:.2f} us | save={t_base5-t_hc2_c1:.2f} us -> {(t_base5-t_hc2_c1)*81/1000:.2f} ms/tok", flush=True)
            print(f"  Q4_HCFUSE2_INJ=1 ={t_hc2_fi:.2f} us | save_vs_6op={t_base5+t_inj-t_hc2_fi:.2f} us -> "
                  f"{(t_base5-t_hc2_c1)*2/1000 + (t_base5+t_inj-t_hc2_fi)*79/1000:.2f} ms/tok", flush=True)

        print("ALL_HC2_TESTS_PASSED", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
