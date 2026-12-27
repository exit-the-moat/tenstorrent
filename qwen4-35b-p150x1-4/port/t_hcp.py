# p3_hc standalone C=2048 & C=4096 prefill HC Pre + Post + Inject megafusion microbench on Card 0.
# Compares baseline df43240 (gr_rows + inject_rows) vs PFL_HC_FAST (separate & megafused inject+pre)
# on REAL Qwen4-35B-A3B Layer-0 (gra, grm) and final (hyper_connection_mixer) weights via device profiler!
import os
import sys

os.environ.setdefault("FLASH_ND", "1")
import torch
import ttnn

from flash_card import EPS, H, HC, PFX, WMAP, hf
from flash_long import gr_rows, inject_rows
import hc_prefill_fast as HP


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
        wdi = torch.cat([wd, torch.nn.functional.pad(wi, (0, 32 - HC))], dim=1)
    else:
        wdi = wd
    gr.ncols = wdi.shape[1]
    gr.wdi = rep(wdi, ttnn.bfloat8_b)
    gr.wu = rep(sd[f"{prefix}.input_mix_weight_up.weight"].T, ttnn.bfloat8_b)
    e4 = torch.zeros(1, HC, 32, H)
    for j in range(HC):
        e4[0, j, j, :] = 1.0
    gr.E4 = rep(e4.to(torch.bfloat16), ttnn.bfloat16) if combine else None
    return gr


def bench_chunk(mesh, gr_a, gr_m, gr_f, C, iters):
    sys.path.insert(0, "/w/runs/pb47")
    import pb47_s3_dev as D
    rep = lambda t: ttnn.from_torch(
        t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    host0 = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

    gen = torch.Generator().manual_seed(C)
    h0 = (torch.randn(1, HC, C, H, generator=gen) * 0.5).to(torch.bfloat16)
    mo = (torch.randn(1, 1, C, H, generator=gen) * 0.3).to(torch.bfloat16)
    moe = (torch.randn(1, 1, C, H, generator=gen) * 0.3).to(torch.bfloat16)

    H0 = rep(h0)
    MO = rep(mo)
    MOE = rep(moe)

    # Baseline df43240 (PFL_HC_KERNEL=1 default, PFL_HC_PRE=0 default)
    # Note: hcpost_rows asserts MT <= 110, so for C=4096 (MT=128) baseline falls back to PFL_HC_KERNEL=0!
    os.environ["PFL_HC_PRE"] = "0"
    os.environ["PFL_HC_KERNEL"] = "1" if C <= 2048 else "0"
    bx0, bib0 = gr_rows(gr_a, H0)
    bh1 = inject_rows(H0, bib0, MO)
    bxm, bim = gr_rows(gr_m, bh1)
    bh2 = inject_rows(bh1, bim, MOE)
    bfx, _ = gr_rows(gr_f, bh2)
    ttnn.synchronize_device(mesh)

    # Verify flash_long.gr_rows + inject_rows wiring under PFL_HC_FAST=1
    os.environ["PFL_HC_FAST"] = "1"
    wx0, wiv0 = gr_rows(gr_a, H0)
    wh1 = inject_rows(H0, wiv0, MO)
    os.environ["PFL_HC_FAST"] = "0"
    ttnn.synchronize_device(mesh)
    assert pcc(host0(wx0), host0(bx0)) >= 0.9999 and pcc(host0(wh1), host0(bh1)) >= 0.9999

    # Standalone fast (separate gr_rows_fast + inj_fast)
    sx0, siv0 = HP.gr_rows_fast(gr_a, H0)
    sh1 = HP.inj_fast(H0, siv0, MO)
    sxm, sivm = HP.gr_rows_fast(gr_m, sh1)
    sh2 = HP.inj_fast(sh1, sivm, MOE)
    sfx, _ = HP.gr_rows_fast(gr_f, sh2)
    ttnn.synchronize_device(mesh)

    # Megafused fast (inject absorbed into next pre_fast!)
    fx0, fiv0 = HP.gr_rows_fast(gr_a, H0)
    fxm, fivm, fh1 = HP.gr_rows_fast(gr_m, H0, o_prev=MO, iv_prev=fiv0, write_h=True)
    ffx, _, _ = HP.gr_rows_fast(gr_f, fh1, o_prev=MOE, iv_prev=fivm, write_h=False)
    ttnn.synchronize_device(mesh)

    p_sx0 = pcc(host0(sx0), host0(bx0))
    p_sh1 = pcc(host0(sh1), host0(bh1))
    p_sxm = pcc(host0(sxm), host0(bxm))
    p_sfx = pcc(host0(sfx), host0(bfx))
    p_fh1 = pcc(host0(fh1), host0(bh1))
    p_fxm = pcc(host0(fxm), host0(bxm))
    p_ffx = pcc(host0(ffx), host0(bfx))
    print(f"C={C} PCC_SEP vs df43240:  x0={p_sx0:.6f} h1={p_sh1:.6f} xm={p_sxm:.6f} fx={p_sfx:.6f}", flush=True)
    print(f"C={C} PCC_MEGA vs df43240: h1={p_fh1:.6f} xm={p_fxm:.6f} fx={p_ffx:.6f}", flush=True)
    assert min(p_sx0, p_sh1, p_sxm, p_sfx, p_fh1, p_fxm, p_ffx) >= 0.999

    if os.environ.get("P3_TIME", "1") == "1":
        def fn_base_gr(): gr_rows(gr_a, H0)
        def fn_base_inj(): inject_rows(H0, bib0, MO)
        def fn_fast_gr(): HP.gr_rows_fast(gr_a, H0)
        def fn_fast_inj(): HP.inj_fast(H0, fiv0, MO)
        def fn_mega_hifi2(): HP.gr_rows_fast(gr_m, H0, o_prev=MO, iv_prev=fiv0, write_h=True, fid="HiFi2")
        def fn_mega_lofi(): HP.gr_rows_fast(gr_m, H0, o_prev=MO, iv_prev=fiv0, write_h=True, fid="LoFi")

        t_bgr = D.timeit_dev(mesh, fn_base_gr, iters)
        t_binj = D.timeit_dev(mesh, fn_base_inj, iters)
        t_fgr = D.timeit_dev(mesh, fn_fast_gr, iters)
        t_finj = D.timeit_dev(mesh, fn_fast_inj, iters)
        t_mega = D.timeit_dev(mesh, fn_mega_hifi2, iters)
        t_lofi = D.timeit_dev(mesh, fn_mega_lofi, iters)

        # Also check LoFi PCC
        lxm, _, _ = HP.gr_rows_fast(gr_m, H0, o_prev=MO, iv_prev=fiv0, write_h=True, fid="LoFi")
        ttnn.synchronize_device(mesh)
        p_lofi = pcc(host0(lxm), host0(bxm))

        sites = 320 if C == 2048 else 160  # 8k prefill = 4x2048 (320 sites) or 2x4096 (160 sites)
        base_tot = t_bgr + t_binj
        sep_tot = t_fgr + t_finj
        print(f"=== C={C} SUMMARY (8k = {sites} HC+inj sites, device profiler n={iters}) ===", flush=True)
        print(f"  baseline df43240: gr={t_bgr:.1f} us + inj={t_binj:.1f} us = {base_tot:.1f} us/site -> {base_tot*sites/1000:.1f} ms / 8k", flush=True)
        print(f"  fast separate:    gr={t_fgr:.1f} us + inj={t_finj:.1f} us = {sep_tot:.1f} us/site -> {sep_tot*sites/1000:.1f} ms / 8k (save {(base_tot-sep_tot)*sites/1000:.1f} ms)", flush=True)
        print(f"  MEGA HiFi2:       {t_mega:.1f} us/site -> {t_mega*sites/1000:.1f} ms / 8k (save {(base_tot-t_mega)*sites/1000:.1f} ms!)", flush=True)
        print(f"  MEGA LoFi:        {t_lofi:.1f} us/site -> {t_lofi*sites/1000:.1f} ms / 8k (PCC_xm={p_lofi:.6f})", flush=True)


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
        iters = int(os.environ.get("P3_ITERS", "6"))
        for C in [int(x) for x in os.environ.get("P3_CS", "2048,4096").split(",")]:
            bench_chunk(mesh, gr_a, gr_m, gr_f, C, iters)
        print("P3_HC_BENCH_DONE", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
