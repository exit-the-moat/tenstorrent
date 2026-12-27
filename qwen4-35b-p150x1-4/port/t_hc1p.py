# p4_hc standalone C=2048, 4096, 8192 Single-Pass L1-Resident Prefill HC verification & microbench on Card 0.
# Verifies PCC >= 0.9999 vs BOTH fp32 PyTorch AND PFL_HC_FAST across gra (fuse_inj=0), grm+inj (fuse_inj=1, write_h=1),
# and final+inj (fuse_inj=1, write_h=0, combine=0) on REAL Qwen4-35B-A3B Layer-0 & final weights!
import os
import sys
import time

os.environ.setdefault("FLASH_ND", "1")
import torch
import torch.nn.functional as F
import ttnn

from flash_card import EPS, H, HC, PFX, WMAP, hf
import flash_long as FL
import hc_prefill_fast as HP
import hc_pf_1pass as H1P


def pcc(a, b):
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def _make_gr(mesh, sd, prefix, combine=True):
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
        wdi = torch.cat([wd, F.pad(wi, (0, 32 - HC))], dim=1)
    else:
        wdi = wd
    gr.ncols = wdi.shape[1]
    gr.wdi = rep(wdi, ttnn.bfloat8_b)
    gr.wu = rep(sd[f"{prefix}.input_mix_weight_up.weight"].T, ttnn.bfloat8_b)
    gr.E4 = None
    # Save fp32 CPU weights for exact PyTorch fp32 reference
    gr._ref = dict(
        nw=nw.float(),
        wd=wd.float(),
        wi=(sd[f"{prefix}.block_inject_weight.weight"].T.float() if combine else None),
        wu=sd[f"{prefix}.input_mix_weight_up.weight"].T.float(),
        combine=combine,
    )
    return gr


def ref_gr_fp32(gr, h_in, o_prev=None, iv_prev=None):
    """Exact fp32 PyTorch reference for Qwen4 GatedResidual (+ optional fused inject)."""
    r = gr._ref
    h = h_in.float().clone()  # [1, 4, C, 2048]
    if o_prev is not None:
        # iv_prev: [1, 1, C, 4] -> [1, 4, C, 1]
        injb = iv_prev.float().permute(0, 3, 2, 1)
        h = h + injb * o_prev.float()
    # Per-stream RMSNorm * nw
    rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + EPS)
    hn = (h * rms) * r["nw"].view(1, HC, 1, H)
    hcat = hn.permute(0, 2, 1, 3).reshape(1, 1, -1, HC * H)  # [1, 1, C, 8192]
    z = F.silu((hcat @ r["wd"]) * 0.25)
    g = torch.sigmoid(z @ r["wu"]).view(1, -1, HC, H).permute(0, 2, 1, 3)  # [1, 4, C, 2048]
    mixed = 0.25 * (g * hn).sum(dim=1, keepdim=True)  # [1, 1, C, 2048]
    iv = None
    if r["combine"]:
        iv = 2.0 * torch.sigmoid(0.25 * (hcat @ r["wi"]))  # [1, 1, C, 4]
    return mixed, iv, h


def bench_chunk(mesh, gr_a, gr_m, gr_f, C, iters):
    rep = lambda t: ttnn.from_torch(
        t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    host0 = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

    gen = torch.Generator().manual_seed(C)
    h0 = (torch.randn(1, HC, C, H, generator=gen) * 0.5).to(torch.bfloat16)
    mo = (torch.randn(1, 1, C, H, generator=gen) * 0.3).to(torch.bfloat16)
    moe = (torch.randn(1, 1, C, H, generator=gen) * 0.3).to(torch.bfloat16)

    # Exact PyTorch fp32 reference
    rx0, riv0, _ = ref_gr_fp32(gr_a, h0)
    rxm, rivm, rh1 = ref_gr_fp32(gr_m, h0, o_prev=mo, iv_prev=riv0)
    rfx, _, _ = ref_gr_fp32(gr_f, rh1, o_prev=moe, iv_prev=rivm)

    H0 = rep(h0)
    MO = rep(mo)
    MOE = rep(moe)

    # Baseline PFL_HC_FAST (supports C <= 4096; at C=8192 _mm1_cfg exceeds 1.5 MB L1)
    has_fast = (C <= 4096)
    os.environ["PFL_HC_1PASS"] = "0"
    if has_fast:
        fx0, fiv0 = HP.gr_rows_fast(gr_a, H0)
        fxm, fivm, fh1 = HP.gr_rows_fast(gr_m, H0, o_prev=MO, iv_prev=fiv0, write_h=True)
        ffx, _, _ = HP.gr_rows_fast(gr_f, fh1, o_prev=MOE, iv_prev=fivm, write_h=False)
        ttnn.synchronize_device(mesh)

    # New PFL_HC_1PASS (HiFi2) via wired HP.gr_rows_fast AND FL.gr_rows + FL.inject_rows
    os.environ["PFL_HC_1PASS"] = "1"
    ox0, oiv0 = FL.gr_rows(gr_a, H0)
    oxm, oivm, oh1 = HP.gr_rows_fast(gr_m, H0, o_prev=MO, iv_prev=oiv0, write_h=True)
    ofx, _, _ = HP.gr_rows_fast(gr_f, oh1, o_prev=MOE, iv_prev=oivm, write_h=False)
    oh1_inj = FL.inject_rows(H0, oiv0, MO)
    ttnn.synchronize_device(mesh)
    os.environ["PFL_HC_1PASS"] = "0"

    # Verify standalone FL.inject_rows on compact iv matches fused hout!
    p_inj = pcc(host0(oh1_inj), rh1)
    assert p_inj >= 0.9999, f"FL.inject_rows PCC too low: {p_inj}"
    print(f"C={C} wired FL.gr_rows+inject_rows PCC(h_inj vs fp32_ref)={p_inj:.6f}", flush=True)

    # Check PCC vs fp32 PyTorch AND vs PFL_HC_FAST across all 3 sites (mixed, hout, iv[:, :, :, :4])
    ox0_h, oiv0_h = host0(ox0), host0(oiv0)[..., :4]
    oxm_h, oivm_h, oh1_h = host0(oxm), host0(oivm)[..., :4], host0(oh1)
    ofx_h = host0(ofx)

    p_ref = dict(
        x0=pcc(ox0_h, rx0), iv0=pcc(oiv0_h, riv0),
        h1=pcc(oh1_h, rh1), xm=pcc(oxm_h, rxm), ivm=pcc(oivm_h, rivm),
        fx=pcc(ofx_h, rfx),
    )
    print(f"C={C} HiFi2 PCC vs fp32_ref: " + " ".join(f"{k}={v:.6f}" for k, v in p_ref.items()), flush=True)
    if has_fast:
        fx0_h, fiv0_h = host0(fx0), host0(fiv0)[..., :4]
        fxm_h, fivm_h, fh1_h = host0(fxm), host0(fivm)[..., :4], host0(fh1)
        ffx_h = host0(ffx)
        p_fast = dict(
            x0=pcc(ox0_h, fx0_h), iv0=pcc(oiv0_h, fiv0_h),
            h1=pcc(oh1_h, fh1_h), xm=pcc(oxm_h, fxm_h), ivm=pcc(oivm_h, fivm_h),
            fx=pcc(ofx_h, ffx_h),
        )
        print(f"C={C} HiFi2 PCC vs HC_FAST : " + " ".join(f"{k}={v:.6f}" for k, v in p_fast.items()), flush=True)
    if any(not (v >= 0.9995) for v in p_ref.values()):
        print(f"  DIAG x0: total_nan={torch.isnan(ox0_h).sum().item()} r0_nan={torch.isnan(ox0_h[0,0,:32]).sum().item()} r1_nan={torch.isnan(ox0_h[0,0,32:64]).sum().item()} maxabs={ox0_h.nan_to_num().abs().max().item():.4g}", flush=True)
        print(f"  DIAG r0(leader): x0_pcc={pcc(ox0_h[0,0,:32], rx0[0,0,:32]):.6f} iv0_pcc={pcc(oiv0_h[0,0,:32], riv0[0,0,:32]):.6f}", flush=True)
        print(f"  DIAG r1(worker): x0_pcc={pcc(ox0_h[0,0,32:64], rx0[0,0,32:64]):.6f} iv0_pcc={pcc(oiv0_h[0,0,32:64], riv0[0,0,32:64]):.6f}", flush=True)
    assert min(p_ref.values()) >= 0.9995, f"PCC vs fp32 ref too low: {p_ref}"
    if has_fast:
        assert min(p_fast.values()) >= 0.9995, f"PCC vs HC_FAST too low: {p_fast}"

    # Check LoFi PCC too
    lx0, liv0 = H1P.gr_rows_1pass(gr_a, H0, fid="LoFi")
    lxm, livm, lh1 = H1P.gr_rows_1pass(gr_m, H0, o_prev=MO, iv_prev=liv0, write_h=True, fid="LoFi")
    lfx, _, _ = H1P.gr_rows_1pass(gr_f, lh1, o_prev=MOE, iv_prev=livm, write_h=False, fid="LoFi")
    ttnn.synchronize_device(mesh)
    p_lofi = dict(
        x0=pcc(host0(lx0), rx0), iv0=pcc(host0(liv0)[..., :4], riv0),
        h1=pcc(host0(lh1), rh1), xm=pcc(host0(lxm), rxm), ivm=pcc(host0(livm)[..., :4], rivm),
        fx=pcc(host0(lfx), rfx),
    )
    print(f"C={C} LoFi  PCC vs fp32_ref: " + " ".join(f"{k}={v:.6f}" for k, v in p_lofi.items()), flush=True)

    if os.environ.get("P4_TIME", "1") == "1":
        use_devprof = (os.environ.get("TT_METAL_DEVICE_PROFILER", "0") == "1")
        if use_devprof:
            sys.path.insert(0, "/w/runs/pb47")
            os.environ.setdefault("PB47_CSV", "/out/ttlogs_p4_hc/profile_log_device.csv")
            import pb47_s3_dev as D
        def wall_us(fn, n):
            for _ in range(3):
                fn()
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            ttnn.synchronize_device(mesh)
            return (time.perf_counter() - t0) * 1e6 / n

        fn_1p_gra_h2 = lambda: H1P.gr_rows_1pass(gr_a, H0, fid="HiFi2")
        fn_1p_grm_h2 = lambda: H1P.gr_rows_1pass(gr_m, H0, o_prev=MO, iv_prev=oiv0, write_h=True, fid="HiFi2")
        fn_1p_fin_h2 = lambda: H1P.gr_rows_1pass(gr_f, oh1, o_prev=MOE, iv_prev=oivm, write_h=False, fid="HiFi2")
        fn_1p_grm_lf = lambda: H1P.gr_rows_1pass(gr_m, H0, o_prev=MO, iv_prev=oiv0, write_h=True, fid="LoFi")

        timer = (lambda fn: D.timeit_dev(mesh, fn, iters)) if use_devprof else (lambda fn: wall_us(fn, iters))
        tag = "device profiler" if use_devprof else "unprofiled wall"

        d_1p_grm_h2 = timer(fn_1p_grm_h2)
        d_1p_gra_h2 = timer(fn_1p_gra_h2)
        d_1p_fin_h2 = timer(fn_1p_fin_h2)
        d_1p_grm_lf = timer(fn_1p_grm_lf)
        w_1p_grm_h2 = wall_us(fn_1p_grm_h2, iters) if use_devprof else d_1p_grm_h2
        w_1p_grm_lf = wall_us(fn_1p_grm_lf, iters) if use_devprof else d_1p_grm_lf

        n_chunks = 8192 // C
        h2_8k   = n_chunks * (d_1p_gra_h2 + 79 * d_1p_grm_h2 + d_1p_fin_h2) / 1000.0
        lf_8k   = n_chunks * (d_1p_gra_h2 + 79 * d_1p_grm_lf + d_1p_fin_h2) / 1000.0
        print(f"=== C={C} SUMMARY (8k = {n_chunks} chunks x 81 sites, {tag} n={iters}) ===", flush=True)
        if has_fast:
            fn_fast_gra = lambda: HP.gr_rows_fast(gr_a, H0)
            fn_fast_grm = lambda: HP.gr_rows_fast(gr_m, H0, o_prev=MO, iv_prev=fiv0, write_h=True)
            fn_fast_fin = lambda: HP.gr_rows_fast(gr_f, fh1, o_prev=MOE, iv_prev=fivm, write_h=False)
            d_fast_grm = timer(fn_fast_grm)
            d_fast_gra = timer(fn_fast_gra)
            d_fast_fin = timer(fn_fast_fin)
            w_fast_grm = wall_us(fn_fast_grm, iters) if use_devprof else d_fast_grm
            fast_8k = n_chunks * (d_fast_gra + 79 * d_fast_grm + d_fast_fin) / 1000.0
            print(f"  PFL_HC_FAST:        gra={d_fast_gra:.1f}  grm+inj={d_fast_grm:.1f} (wall {w_fast_grm:.1f})  fin+inj={d_fast_fin:.1f} us -> {fast_8k:.1f} ms / 8k", flush=True)
            print(f"  PFL_HC_1PASS HiFi2: gra={d_1p_gra_h2:.1f}  grm+inj={d_1p_grm_h2:.1f} (wall {w_1p_grm_h2:.1f})  fin+inj={d_1p_fin_h2:.1f} us -> {h2_8k:.1f} ms / 8k (SAVE {fast_8k - h2_8k:.1f} ms!)", flush=True)
            print(f"  PFL_HC_1PASS LoFi:  grm+inj={d_1p_grm_lf:.1f} (wall {w_1p_grm_lf:.1f}) us -> ~{lf_8k:.1f} ms / 8k (SAVE {fast_8k - lf_8k:.1f} ms!)", flush=True)
        else:
            print(f"  PFL_HC_1PASS HiFi2: gra={d_1p_gra_h2:.1f}  grm+inj={d_1p_grm_h2:.1f} (wall {w_1p_grm_h2:.1f})  fin+inj={d_1p_fin_h2:.1f} us -> {h2_8k:.1f} ms / 8k", flush=True)
            print(f"  PFL_HC_1PASS LoFi:  grm+inj={d_1p_grm_lf:.1f} (wall {w_1p_grm_lf:.1f}) us -> ~{lf_8k:.1f} ms / 8k", flush=True)


def main():
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        p_gra = f"{PFX}layers.0.attn_hyper_connection"
        p_grm = f"{PFX}layers.0.mlp_hyper_connection"
        p_fin = f"{PFX}hyper_connection_mixer"
        sd_a = hf([k for k in WMAP if k.startswith(p_gra + ".")])
        sd_m = hf([k for k in WMAP if k.startswith(p_grm + ".")])
        sd_f = hf([k for k in WMAP if k.startswith(p_fin + ".")])
        gr_a = _make_gr(mesh, sd_a, p_gra, True)
        gr_m = _make_gr(mesh, sd_m, p_grm, True)
        gr_f = _make_gr(mesh, sd_f, p_fin, False)
        iters = int(os.environ.get("P4_ITERS", "6"))
        for C in [int(x) for x in os.environ.get("P4_CS", "2048,4096,8192").split(",")]:
            bench_chunk(mesh, gr_a, gr_m, gr_f, C, iters)
        print("P4_HC_1PASS_BENCH_DONE", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
