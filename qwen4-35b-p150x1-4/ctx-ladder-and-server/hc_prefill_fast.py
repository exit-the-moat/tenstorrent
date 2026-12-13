# p3_hc: Fused prefill HC Pre + Post + Inject megafusion (opt-in behind PFL_HC_FAST=1, default OFF).
# Targets C >= 2048 (tested at C=2048 and C=4096, works for any M % 32 == 0, H == 2048, HC == 4, LR == 256):
#   - hcp_pre:  1-pass L1-resident RMSNorm * nw + flat pack (110 cores; optional FUSE_INJ absorbs previous inject_rows!)
#   - mm1/mm2:  tuned 2D multicast HiFi2 matmuls with fused SIGMOID on mm2 (eliminates 32 MB sigmoid DRAM bounce!)
#   - hcp_post: 110-core pipelined post producing mixed [1,1,M,H] + compact 128 KB inj_v [1,1,M,32] (256x smaller than 32 MB injb!)
#   - hcp_inj:  110-core pipelined standalone inject (for L = PLE_LAYERS[0]-1 before PLE or standalone inject_rows)
import os
import struct
import torch
import ttnn

from flash_card import EPS, H, HC
from flash_cfg import HC_LOWRANK, HC_PAD, HC_ZW

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_hcp")
_CACHE = {}     # id(gr) -> dict(nw32, wdf)
_CKC = {}       # (fid, l1_acc) -> WormholeComputeKernelConfig
_PLAN_CACHE = {} # (key) -> cached static plan + RuntimeArgs
_RCFG = ttnn.ReaderConfigDescriptor()
_WCFG = ttnn.WriterConfigDescriptor()
_SAID = [False]


def _say_once():
    if not _SAID[0]:
        _SAID[0] = True
        print(f"[LEVER PFL_HC_FAST active] 110c fused HC pre+post+inject megafusion (fid={os.environ.get('PFL_HC_FID', 'HiFi2')})", flush=True)


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _ckc_hcp(fid=None, l1_acc=True):
    fid = (fid or os.environ.get("PFL_HC_FID", "HiFi2"))
    key = (fid, l1_acc)
    if key not in _CKC:
        _CKC[key] = ttnn.WormholeComputeKernelConfig(
            math_fidelity=getattr(ttnn.MathFidelity, fid),
            fp32_dest_acc_en=True,
            packer_l1_acc=l1_acc,
        )
    return _CKC[key]


def _cbd(crs, specs):
    fmts = {"bf": ttnn.bfloat16, "f32": ttnn.float32}
    return [ttnn.CBDescriptor(total_size=page * n, core_ranges=crs, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmts[f], page_size=page)])
        for (i, n, page, f) in specs]


def _work_split(total_units, grid):
    nc = min(total_units, grid.x * grid.y)
    cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(nc)]
    crs = ttnn.num_cores_to_corerangeset(nc, grid, True)
    base, rem = divmod(total_units, nc)
    ranges = []
    cur = 0
    for i in range(nc):
        cnt = base + (1 if i < rem else 0)
        ranges.append((cur, cur + cnt))
        cur += cnt
    return cores, crs, ranges


def _prep_gr(gr, dev):
    k = id(gr)
    if k not in _CACHE:
        rep = lambda t, dt: ttnn.from_torch(
            t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
        host0 = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()
        nw = host0(gr.nw).reshape(HC, H)
        nw32 = rep(nw.view(1, HC, 1, H).expand(1, HC, 32, H).to(torch.bfloat16), ttnn.bfloat16)
        if gr.wdi is not None:
            wdi = host0(gr.wdi).reshape(HC * H, -1)
            if gr.combine:
                wdf = torch.cat([wdi[:, :HC_LOWRANK] * 0.25, wdi[:, HC_LOWRANK:HC_ZW]], dim=1).contiguous()
            else:
                wdf = (wdi[:, :HC_LOWRANK] * 0.25).contiguous()
        else:
            import fl_hc
            hcf = fl_hc._INST[id(gr)]
            wd4 = host0(hcf.wd4).reshape(HC * H, HC_LOWRANK)
            if gr.combine:
                wi = host0(hcf.wi).reshape(HC * H, HC_PAD)
                wdf = torch.cat([wd4, wi], dim=1).contiguous()
            else:
                wdf = wd4.contiguous()
        _CACHE[k] = dict(nw32=nw32, wdf=rep(wdf, ttnn.bfloat8_b))
    return _CACHE[k]


def pre_fast(h, gr, o_prev=None, iv_prev=None, write_h=True):
    """Fused prefill HC pre (with optional fused inject h_new = h + iv_prev * o_prev).
    Returns hcat [1,1,M,4H] if o_prev is None, else (hcat, h_out_or_None)."""
    _say_once()
    dev = h.device()
    M, Hd = h.shape[-2], h.shape[-1]
    NT, MT = Hd // 32, M // 32
    KS = MT * NT
    grid = dev.compute_with_storage_grid_size()
    entry = _prep_gr(gr, dev)
    nw32 = entry["nw32"]

    fuse_inj = 1 if o_prev is not None else 0
    wh = 1 if (fuse_inj and write_h) else 0
    alloc = lambda shp: ttnn.allocate_tensor_on_device(
        ttnn.Shape(shp), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    hcat = alloc([1, 1, M, HC * Hd])
    hout = alloc([1, HC, M, Hd]) if wh else None

    total_units = HC * MT
    pk = ("pre", id(dev), NT, total_units, fuse_inj, wh)
    if pk not in _PLAN_CACHE:
        cores, crs, ranges = _work_split(total_units, grid)
        specs = [
            (1, 32, 2048, "bf"),   # cb_w (double-buffered 16-tile bursts)
            (2, 1, 2048, "bf"),    # cb_ones
            (7, NT if fuse_inj else 2 * NT, 2048, "bf"),  # cb_hrow (double-buffered across streams when FUSE_INJ=0!)
            (8, NT, 2048, "bf"),   # cb_sq
            (9, 1, 2048, "bf"),    # cb_r
            (16, 32, 2048, "bf"),  # cb_out (double-buffered 16-tile bursts)
        ]
        if fuse_inj:
            specs.extend([
                (0, NT, 2048, "bf"),   # cb_in (full-stream 64-tile prefetch buffer!)
                (3, NT, 2048, "bf"),   # cb_o (resident across consecutive streams of same row)
                (4, 1, 2048, "bf"),    # cb_l
                (5, 4, 2048, "bf"),    # cb_sel
                (6, 4, 2048, "bf"),    # cb_injb
            ])
            if wh:
                specs.append((17, 32, 2048, "bf"))  # cb_hw (double-buffered 16-tile bursts)
        cbs = _cbd(crs, specs)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False)
        rta = ttnn.RuntimeArgs()
        for c, (u0, u1) in zip(cores, ranges):
            rta[c.x][c.y] = [u0, u1]
        _PLAN_CACHE[pk] = (crs, rta, cbs, cc)
    crs, rta, cbs, cc = _PLAN_CACHE[pk]

    o_use = o_prev if fuse_inj else h
    l_use = iv_prev if fuse_inj else h
    ho_use = hout if wh else hcat

    cr_r = [h.buffer_address(), nw32.buffer_address(), o_use.buffer_address(), l_use.buffer_address()]
    cr_w = [hcat.buffer_address(), ho_use.buffer_address()]

    acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    kd = lambda src, ct, cr, cfg: ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs, compile_time_args=ct, runtime_args=rta, common_runtime_args=cr, config=cfg)

    kernels = [
        kd("hcp_pre_reader.cpp", [NT, KS, fuse_inj] + acc(h, nw32, o_use, l_use), cr_r, _RCFG),
        kd("hcp_pre_writer.cpp", [NT, KS, fuse_inj, wh] + acc(hcat, ho_use), cr_w, _WCFG),
        kd("hcp_pre_compute.cpp", [NT, _bits(1.0 / Hd), _bits(EPS), fuse_inj, wh], [], cc),
    ]
    io = [h, nw32, hcat]
    if fuse_inj:
        io.extend([o_prev, iv_prev])
        if wh:
            io.append(hout)
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return (hcat, hout) if fuse_inj else hcat


def _mm1_cfg(M, combine, grid):
    mt = M // 32
    nt = (HC_ZW if combine else HC_LOWRANK) // 32  # 9 or 8
    gy = min(grid.y, mt)  # 10 rows -> 90 cores (or 80 for final)
    gx = nt
    pcm = -(-mt // gy)
    osh = max(d for d in (4, 2, 1) if pcm % d == 0)
    act = None if combine else ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)
    bw = 16 if pcm <= 16 else 8
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
        in0_block_w=bw,
        out_subblock_h=osh,
        out_subblock_w=1,
        out_block_h=pcm,
        out_block_w=1,
        per_core_M=pcm,
        per_core_N=1,
        transpose_mcast=False,
        fused_activation=act,
    )


def _mm2_cfg(M, grid, gx=None):
    mt = M // 32
    nt = (HC * H) // 32  # 256
    if gx is None:
        gx = int(os.environ.get("PFL_HC_MM2_GX", "11"))
    gx = min(gx, grid.x)
    pcn = -(-nt // gx)
    gy = min(grid.y, mt)
    pcm = -(-mt // gy)
    if pcm * pcn > 168:
        min_obh = 2 if os.environ.get("PFL_HC_MM2_110", "0") == "1" else 4
        best = None
        for g in range(min(grid.y, mt), 0, -1):
            p = -(-mt // g)
            obhs = [d for d in range(1, p + 1) if p % d == 0 and d * pcn <= 168]
            if obhs and max(obhs) >= min_obh:
                best = (g, p, max(obhs))
                break
        if best is not None:
            gy, pcm, obh = best
        else:
            gy = max(d for d in range(1, min(grid.y, mt) + 1) if mt % d == 0)
            pcm = mt // gy
            obh = max(d for d in range(1, pcm + 1) if pcm % d == 0 and d * pcn <= 168)
    else:
        obh = max(d for d in range(1, pcm + 1) if pcm % d == 0 and d * pcn <= 168)
    osw = max(d for d in (4, 2, 1) if pcn % d == 0)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
        in0_block_w=HC_LOWRANK // 32,
        out_subblock_h=1,
        out_subblock_w=osw,
        out_block_h=obh,
        out_block_w=pcn,
        per_core_M=pcm,
        per_core_N=pcn,
        transpose_mcast=False,
        fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID),
    )


def post_fast(g, hcat, l, combine, l_stride=1, l_col=0):
    """110-core pipelined prefill HC post -> (mixed [1,1,M,H], inj_v [1,1,M,32] or None)."""
    dev = g.device()
    M, Hd = g.shape[-2], g.shape[-1] // HC
    NT, MT = Hd // 32, M // 32
    grid = dev.compute_with_storage_grid_size()
    comb = 1 if combine else 0
    alloc = lambda shp: ttnn.allocate_tensor_on_device(
        ttnn.Shape(shp), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    mixed = alloc([1, 1, M, Hd])
    iv = alloc([1, 1, M, 32]) if comb else None

    pk = ("post", id(dev), NT, 2 * MT, comb)
    if pk not in _PLAN_CACHE:
        cores, crs, ranges = _work_split(2 * MT, grid)
        specs = [
            (0, 16, 2048, "bf"),   # cb_g (double-buffered 2 col tiles x 4 streams)
            (1, 16, 2048, "bf"),   # cb_h
            (24, 8, 2048, "bf"),   # cb_p
            (16, 8, 2048, "bf"),   # cb_out (double-buffered 4-tile write bursts)
        ]
        if comb:
            specs.extend([(2, 2, 2048, "bf"), (17, 2, 2048, "bf")])
        cbs = _cbd(crs, specs)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False)
        rta = ttnn.RuntimeArgs()
        for c, (u0, u1) in zip(cores, ranges):
            rta[c.x][c.y] = [u0, u1]
        _PLAN_CACHE[pk] = (crs, rta, cbs, cc)
    crs, rta, cbs, cc = _PLAN_CACHE[pk]

    l_use = l if comb else g
    iv_use = iv if comb else mixed

    cr_r = [g.buffer_address(), hcat.buffer_address(), l_use.buffer_address()]
    cr_w = [mixed.buffer_address(), iv_use.buffer_address()]

    acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    kd = lambda src, ct, cr, cfg: ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs, compile_time_args=ct, runtime_args=rta, common_runtime_args=cr, config=cfg)

    kernels = [
        kd("hcp_post_reader.cpp", [NT, comb, l_stride, l_col] + acc(g, hcat, l_use), cr_r, _RCFG),
        kd("hcp_post_writer.cpp", [NT, comb] + acc(mixed, iv_use), cr_w, _WCFG),
        kd("hcp_post_compute.cpp", [NT, comb, _bits(0.25), _bits(2.0)], [], cc),
    ]
    io = [g, hcat, mixed] + ([l, iv] if comb else [])
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return mixed, iv


def inj_fast(h, iv, out):
    """110-core pipelined standalone prefill inject: h [1,4,M,H] + iv [1,1,M,32] * out [1,1,M,H] -> h_out [1,4,M,H]."""
    _say_once()
    dev = h.device()
    M, Hd = h.shape[-2], h.shape[-1]
    NT, MT = Hd // 32, M // 32
    KS = MT * NT
    grid = dev.compute_with_storage_grid_size()
    hout = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, HC, M, Hd]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    pk = ("inj", id(dev), NT, 2 * MT)
    if pk not in _PLAN_CACHE:
        cores, crs, ranges = _work_split(2 * MT, grid)
        specs = [
            (0, 16, 2048, "bf"),       # cb_in
            (1, NT // 2, 2048, "bf"),  # cb_o (32 tiles = 64 KB resident across 4 streams)
            (2, 1, 2048, "bf"),        # cb_l
            (3, 4, 2048, "bf"),        # cb_sel
            (4, 4, 2048, "bf"),        # cb_injb
            (5, 8, 2048, "bf"),        # cb_tmp
            (16, 16, 2048, "bf"),      # cb_out
        ]
        cbs = _cbd(crs, specs)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False)
        rta = ttnn.RuntimeArgs()
        for c, (u0, u1) in zip(cores, ranges):
            rta[c.x][c.y] = [u0, u1]
        _PLAN_CACHE[pk] = (crs, rta, cbs, cc)
    crs, rta, cbs, cc = _PLAN_CACHE[pk]

    cr_r = [h.buffer_address(), out.buffer_address(), iv.buffer_address()]
    cr_w = [hout.buffer_address()]

    acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    kd = lambda src, ct, cr, cfg: ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs, compile_time_args=ct, runtime_args=rta, common_runtime_args=cr, config=cfg)

    kernels = [
        kd("hcp_inj_reader.cpp", [NT, KS] + acc(h, out, iv), cr_r, _RCFG),
        kd("hcp_inj_writer.cpp", [NT, KS] + acc(hout), cr_w, _WCFG),
        kd("hcp_inj_compute.cpp", [NT], [], cc),
    ]
    ttnn.generic_op([h, out, iv, hout], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return hout


def gr_rows_fast(gr, h, o_prev=None, iv_prev=None, write_h=True, fid=None, mm2_gx=None, sh_fuse=None, out_bf8=False):
    """Full fused prefill HC (with optional fused inject from previous sub-block,
    and optional sh_fuse=(sh_o, sh_y, ex_or_None, sh_h) absorbed into hc_pf_1pass).
    - If o_prev is None and sh_fuse is None: returns (mixed, inj_v_or_None)
    - Otherwise: returns (mixed, inj_v_or_None, h_out_or_None)
    """
    if (os.environ.get("PFL_HC_1PASS", "0") == "1"
            and h.shape[-1] == H and H == 2048 and HC == 4 and HC_LOWRANK == 256 and h.shape[-2] % 32 == 0):
        import hc_pf_1pass
        return hc_pf_1pass.gr_rows_1pass(gr, h, o_prev=o_prev, iv_prev=iv_prev, write_h=write_h, fid=fid, sh_fuse=sh_fuse, out_bf8=out_bf8)
    if sh_fuse is not None:
        import fl_sh_pf
        sh_o, sh_y, sh_ex, sh_h = sh_fuse
        o_prev = fl_sh_pf.sh_gate_pf(sh_o, sh_y, ex=sh_ex, h=sh_h)
    _say_once()
    dev = h.device()
    M = h.shape[-2]
    grid = dev.compute_with_storage_grid_size()
    entry = _prep_gr(gr, dev)
    c_mm1 = _ckc_hcp(fid, l1_acc=True)
    c_mm2 = _ckc_hcp(fid, l1_acc=False)  # mm2 has in0_block_w == K_tiles (1 block -> no L1 intermed!)

    if o_prev is not None:
        hcat, hout = pre_fast(h, gr, o_prev=o_prev, iv_prev=iv_prev, write_h=write_h)
    else:
        hcat, hout = pre_fast(h, gr), None

    zl = ttnn.matmul(hcat, entry["wdf"], program_config=_mm1_cfg(M, gr.combine, grid),
                     compute_kernel_config=c_mm1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if gr.combine:
        z = ttnn.silu(ttnn.slice(zl, [0, 0, 0, 0], [1, 1, M, HC_LOWRANK]))
        g = ttnn.matmul(z, gr.wu, program_config=_mm2_cfg(M, grid, gx=mm2_gx),
                        compute_kernel_config=c_mm2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        mixed, iv = post_fast(g, hcat, zl, True, l_stride=HC_ZW // 32, l_col=HC_LOWRANK // 32)
    else:
        g = ttnn.matmul(zl, gr.wu, program_config=_mm2_cfg(M, grid, gx=mm2_gx),
                        compute_kernel_config=c_mm2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        mixed, iv = post_fast(g, hcat, None, False)
    return (mixed, iv, hout) if o_prev is not None else (mixed, iv)
