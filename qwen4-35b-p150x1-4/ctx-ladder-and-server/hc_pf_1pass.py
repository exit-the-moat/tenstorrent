# p4_hc: Single-Pass L1-Resident Prefill HC Megafusion (opt-in behind PFL_HC_1PASS=1, default OFF).
# Collapses prev_inj + pre (RMSNorm*nw) + mm1 (wd/wi) + silu/iv + mm2 (wu) + 0.25*sig6_lut + fp32 L1-acc post
# into ONE single streaming Tensix program:
#   - S=1 (C=2048 on 8x8, NITERS=1): 512 KB L1-resident hn, 4 pairwise-disjoint NOC quadrants.
#   - S=2, BATCH=2 (C>=4096 on 11x10, 55 vertical partner pairs): 256 KB half-width hn x 2 rows = 512 KB,
#     2-row weight reuse across w1_h/w2_h multicast waves (C=4096: 2 waves, C=8192: 3 waves!).
#   - Blackhole NOC_CMD_PATH_RESERVE safe: NOC_0 (+X,+Y) leader at (min_x, min_y); NOC_1 (-X,-Y) leader at (max_x, max_y).
#   - Static per-core RuntimeArgs + CompileTimeArgs cached once in _PLAN_CACHE; only dynamic buffer addresses
#     passed via common_runtime_args -> < 2 ms host dispatch across all 81 sites!
import os
import struct
import torch
import ttnn

from flash_card import EPS, H, HC
from flash_cfg import HC_LOWRANK

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_hc1p")
_W_CACHE = {}     # (id(gr), split) -> dict(nw_rm, w1, w2_pk)
_PLAN_CACHE = {}  # key -> cached static program pieces (crs, cbs, sems, cc, rr, rw, rc, dm0_ct, dm1_ct, cmp_ct)
_SAID = [False]


def _say_once():
    if not _SAID[0]:
        _SAID[0] = True
        fid = os.environ.get("PFL_HC_1P_FID", os.environ.get("PFL_HC_FID", "HiFi2"))
        sp = os.environ.get("PFL_HC_1P_SPLIT", "auto")
        print(f"[LEVER PFL_HC_1PASS active] 1-pass L1-resident prefill HC megafusion (fid={fid}, split={sp})", flush=True)


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _cbd(crs, specs):
    fmts = {"bf": ttnn.bfloat16, "f32": ttnn.float32, "bf8": ttnn.bfloat8_b}
    return [ttnn.CBDescriptor(total_size=page * n, core_ranges=crs, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmts[f], page_size=page)])
        for (i, n, page, f) in specs]


def _prep_gr_1pass(gr, dev, split):
    k = (id(gr), split)
    if k not in _W_CACHE:
        # Share nw_rm & w2_pk if the other split was already prepared for this gr
        other = _W_CACHE.get((id(gr), 3 - split))
        host0 = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()
        KT = (HC * H) // 32  # 256
        LR_T = HC_LOWRANK // 32  # 8
        NT = H // 32  # 64

        if other is not None:
            nw_rm, w2_pk = other["nw_rm"], other["w2_pk"]
        else:
            nw = host0(gr.nw).reshape(HC, H).to(torch.bfloat16).contiguous()
            nw_rm = ttnn.from_torch(
                nw, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
            wu = host0(gr.wu).reshape(LR_T, 32, HC, NT, 32)
            w2_pk_t = wu.permute(3, 0, 2, 1, 4).contiguous().view(NT * LR_T * HC * 32, 32)
            w2_pk = ttnn.from_torch(
                w2_pk_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))

        if gr.wdi is not None:
            wdi = host0(gr.wdi).reshape(HC * H, -1)
            wd4 = (wdi[:, :HC_LOWRANK] * 0.25).contiguous()
            wi = wdi[:, HC_LOWRANK:HC_LOWRANK + 32].contiguous() if gr.combine else None
        else:
            import fl_hc
            hcf = fl_hc._INST[id(gr)]
            wd4 = host0(hcf.wd4).reshape(HC * H, HC_LOWRANK).contiguous()
            wi = host0(hcf.wi).reshape(HC * H, 32).contiguous() if gr.combine else None

        if split == 1:
            wd_pk = wd4.view(KT, 32, LR_T, 32).permute(0, 2, 1, 3).contiguous().view(KT * LR_T * 32, 32)
            w1_t = torch.cat([wd_pk, wi.view(KT * 32, 32)], dim=0).contiguous() if gr.combine else wd_pk
        else:
            NT_H = NT // 2  # 32
            wd_h = wd4.view(HC, 2, NT_H, 32, LR_T, 32).permute(1, 0, 2, 4, 3, 5).contiguous().view(2, HC * NT_H * LR_T * 32, 32)
            if gr.combine:
                wi_h = wi.view(HC, 2, NT_H, 32, 32).permute(1, 0, 2, 3, 4).contiguous().view(2, HC * NT_H * 32, 32)
                w1_t = torch.cat([wd_h[0], wi_h[0], wd_h[1], wi_h[1]], dim=0).contiguous()
            else:
                w1_t = torch.cat([wd_h[0], wd_h[1]], dim=0).contiguous()

        w1 = ttnn.from_torch(
            w1_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
        _W_CACHE[k] = dict(nw_rm=nw_rm, w1=w1, w2_pk=w2_pk)
    return _W_CACHE[k]


def _pick_grid(MT, grid):
    ov = os.environ.get("PFL_HC_1P_GRID", "")
    if ov:
        gx, gy = [int(v) for v in ov.split("x")]
        return min(gx, grid.x), min(gy, grid.y)
    if MT <= 64 and grid.x >= 8 and grid.y >= 8:
        return 8, 8  # 64 cores -> NITERS=1 for C=2048!
    return grid.x, grid.y


def _build_quadrants(dev, gx, gy, qspec):
    qx, qy = [int(v) for v in qspec.split("x")]
    qx, qy = max(1, min(qx, gx)), max(1, min(qy, gy))

    def split_dim(n, k):
        base, rem = divmod(n, k)
        out, cur = [], 0
        for i in range(k):
            sz = base + (1 if i < rem else 0)
            out.append((cur, cur + sz - 1))
            cur += sz
        return out

    xs = split_dim(gx, qx)
    ys = split_dim(gy, qy)
    q_lists, q_meta = [], []
    for (y0, y1) in ys:
        for (x0, x1) in xs:
            q_id = len(q_meta)
            phys = [(x, y, dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y)))
                    for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
            min_x = min(c.x for _, _, c in phys)
            min_y = min(c.y for _, _, c in phys)
            max_x = max(c.x for _, _, c in phys)
            max_y = max(c.y for _, _, c in phys)
            q_nc = (x1 - x0 + 1) * (y1 - y0 + 1)
            assert len(phys) == q_nc
            for (_, _, ox0, oy0, ox1, oy1) in q_meta:
                assert (max_x < ox0 or min_x > ox1 or max_y < oy0 or min_y > oy1), "Overlapping physical quadrants!"
            q_meta.append((q_id, q_nc, min_x, min_y, max_x, max_y))
            ldr_members, wrk_members = [], []
            for x, y, c in phys:
                is_min = 1 if (c.x == min_x and c.y == min_y) else 0
                is_max = 1 if (c.x == max_x and c.y == max_y) else 0
                (ldr_members if (is_min or is_max) else wrk_members).append((x, y, is_min, is_max))
            assert sum(m[2] for m in ldr_members) == 1 and sum(m[3] for m in ldr_members) == 1
            q_lists.append(ldr_members + wrk_members)

    core_info = []
    cid = 0
    for idx in range(max(len(m) for m in q_lists)):
        for q_id, members in enumerate(q_lists):
            if idx < len(members):
                x, y, is_min, is_max = members[idx]
                _, q_nc, min_x, min_y, max_x, max_y = q_meta[q_id]
                core_info.append((ttnn.CoreCoord(x, y), cid, is_min, is_max, q_id, q_nc, min_x, min_y, max_x, max_y))
                cid += 1
    assert cid == gx * gy
    return core_info


def _build_s2_quadrants(dev, gx, gy):
    assert gy >= 2 and gy % 2 == 0
    gy_h = gy // 2
    x_mid = (gx + 1) // 2
    x_bands = [(0, x_mid - 1), (x_mid, gx - 1)] if gx >= 2 else [(0, gx - 1)]
    y_halves = [(0, gy_h - 1), (gy_h, gy - 1)]

    q_boxes, all_boxes = {}, []
    for h_half, (y0, y1) in enumerate(y_halves):
        for pqid, (x0, x1) in enumerate(x_bands):
            phys = [dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                    for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
            min_x, min_y = min(c.x for c in phys), min(c.y for c in phys)
            max_x, max_y = max(c.x for c in phys), max(c.y for c in phys)
            for (ox0, oy0, ox1, oy1) in all_boxes:
                assert (max_x < ox0 or min_x > ox1 or max_y < oy0 or min_y > oy1), "Overlapping S=2 quadrants!"
            all_boxes.append((min_x, min_y, max_x, max_y))
            q_boxes[(h_half, pqid)] = ((x1 - x0 + 1) * (y1 - y0 + 1), min_x, min_y, max_x, max_y)

    band_pairs = []
    for pqid, (x0, x1) in enumerate(x_bands):
        ldrs, wrks = [], []
        for y in range(0, gy_h):
            for x in range(x0, x1 + 1):
                c0 = dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                c1 = dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y + gy_h))
                _, mx0, my0, Mx0, My0 = q_boxes[(0, pqid)]
                _, mx1, my1, Mx1, My1 = q_boxes[(1, pqid)]
                is_l = (c0.x == mx0 and c0.y == my0) or (c0.x == Mx0 and c0.y == My0) or \
                       (c1.x == mx1 and c1.y == my1) or (c1.x == Mx1 and c1.y == My1)
                (ldrs if is_l else wrks).append((x, y, c0, c1))
        band_pairs.append(ldrs + wrks)

    core_info = []
    pid = 0
    for idx in range(max(len(b) for b in band_pairs)):
        for pqid, pairs in enumerate(band_pairs):
            if idx < len(pairs):
                x, y, c0, c1 = pairs[idx]
                q0, mx0, my0, Mx0, My0 = q_boxes[(0, pqid)]
                q1, mx1, my1, Mx1, My1 = q_boxes[(1, pqid)]
                core_info.append((
                    ttnn.CoreCoord(x, y), pid, 0,
                    1 if (c0.x == mx0 and c0.y == my0) else 0,
                    1 if (c0.x == Mx0 and c0.y == My0) else 0,
                    pqid, q0, mx0, my0, Mx0, My0, c1.x, c1.y,
                ))
                core_info.append((
                    ttnn.CoreCoord(x, y + gy_h), pid, 1,
                    1 if (c1.x == mx1 and c1.y == my1) else 0,
                    1 if (c1.x == Mx1 and c1.y == My1) else 0,
                    pqid, q1, mx1, my1, Mx1, My1, c0.x, c0.y,
                ))
                pid += 1
    assert pid == gx * gy_h
    return core_info, pid


def _acc(*ts):
    return [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]


def _get_plan_s1(dev, M, comb, fuse_inj, wh, fid, approx, sig_mode, qspec, t_dm0, t_dm1):
    MT, NT = M // 32, H // 32
    grid = dev.compute_with_storage_grid_size()
    gx, gy = _pick_grid(MT, grid)
    pk = ("s1", id(dev), MT, gx, gy, comb, fuse_inj, wh, fid, approx, sig_mode, qspec)
    if pk not in _PLAN_CACHE:
        nc = gx * gy
        niters = (MT + nc - 1) // nc
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
        core_info = _build_quadrants(dev, gx, gy, qspec)
        nt1 = 9 if comb else 8
        specs = [
            (0, 64, 1088, "bf8"),     # cb_w1a
            (1, 64, 1088, "bf8"),     # cb_w1b
            (2, 4 * NT, 2048, "bf"),  # cb_hn (512 KB)
            (3, NT, 2048, "bf"),      # cb_hupd (128 KB)
            (4, 8, 2048, "bf"),       # cb_nw (16 KB)
            (5, 1, 16384, "bf"),      # cb_nw_rm (16 KB)
            (6, 1, 2048, "bf"),       # cb_ones (2 KB)
            (7, 16, 2048, "bf"),      # cb_sq (32 KB)
            (8, 1, 2048, "bf"),       # cb_r (2 KB)
            (9, nt1, 4096, "f32"),    # cb_zl (36 KB)
            (10, 8, 2048, "bf"),      # cb_z (16 KB)
            (11, 32, 2048, "bf"),     # cb_g4 (64 KB)
            (16, 16, 2048, "bf"),     # cb_mix (32 KB, direct bf16 L1-acc!)
            (18, 1, 4096, "f32"),     # cb_r_acc (4 KB)
        ]
        if comb:
            specs.append((17, 1, 2048, "bf"))
        if fuse_inj:
            specs.extend([
                (20, 16, 2048, "bf"),
                (21, NT, 2048, "bf"),
                (22, 1, 2048, "bf"),
                (23, 4, 2048, "bf"),
                (24, 4, 2048, "bf"),
            ])
            if wh:
                specs.append((25, 16, 2048, "bf"))
        cbs = _cbd(crs, specs)
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=2, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=3, core_ranges=crs, initial_value=0),
        ]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=getattr(ttnn.MathFidelity, fid),
            fp32_dest_acc_en=True,
            math_approx_mode=bool(approx),
        )
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (9, 18):
            utd[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd

        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for (c, cid, is_min, is_max, q_id, q_nc, min_x, min_y, max_x, max_y) in core_info:
            qargs = [cid, is_min, is_max, q_id, q_nc, min_x, min_y, max_x, max_y]
            rr[c.x][c.y] = qargs
            rw[c.x][c.y] = qargs
            rc[c.x][c.y] = [cid]

        dm0_ct = [0, NT, MT, nc, niters, comb, fuse_inj, wh, 0, 1] + _acc(*t_dm0)
        dm1_ct = [1, NT, MT, nc, niters, comb, fuse_inj, wh, 2, 3] + _acc(*t_dm1)
        cmp_ct = [NT, MT, nc, niters, comb, fuse_inj, wh, _bits(1.0 / H), _bits(EPS), _bits(0.25), _bits(2.0), sig_mode]
        k_cmp = ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/hc1p_compute.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=cmp_ct, runtime_args=rc, config=cc)
        _PLAN_CACHE[pk] = (crs, cbs, sems, rr, rw, dm0_ct, dm1_ct, k_cmp)
    return _PLAN_CACHE[pk]


def _get_plan_s2(dev, M, comb, fuse_inj, wh, fid, approx, sig_mode, fuse_sh, nt_y, gate_col, out_bf8, o_bf8, t_dm0, t_dm1):
    MT = M // 32
    NT_H = (H // 32) // 2  # 32
    grid = dev.compute_with_storage_grid_size()
    gx, gy = grid.x, (grid.y // 2) * 2
    pk = ("s2b2", id(dev), MT, gx, gy, comb, fuse_inj, wh, fid, approx, sig_mode, fuse_sh, nt_y, gate_col, bool(out_bf8), bool(o_bf8))
    if pk not in _PLAN_CACHE:
        core_info, npairs = _build_s2_quadrants(dev, gx, gy)
        niters = (MT + npairs - 1) // npairs
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
        nt1 = 9 if comb else 8
        # Shared-L1-address CBs FIRST: cb_w1a(0), cb_w1b(1), cb_r_peer(13), cb_zl_peer(14)!
        specs = [
            (0, 64, 1088, "bf8"),           # cb_w1a (69.6 KB)
            (1, 64, 1088, "bf8"),           # cb_w1b (69.6 KB)
            (13, 1, 4096, "f32"),           # cb_r_peer (4 KB shared-addr partner recv)
            (14, 2 * nt1, 4096, "f32"),     # cb_zl_peer (72 KB shared-addr partner recv, BATCH=2)
            (2, 2 * 4 * NT_H, 2048, "bf"),  # cb_hn (512 KB = 2 rows resident in L1!)
            (3, NT_H, 2048, "bf"),          # cb_hupd (64 KB single-stream)
            (4, 16, 2048, "bf"),            # cb_nw (32 KB double-buffered 8-tile bursts)
            (5, 1, 16384, "bf"),            # cb_nw_rm (16 KB)
            (6, 1, 2048, "bf"),             # cb_ones (2 KB)
            (7, 16, 2048, "bf"),            # cb_sq (32 KB)
            (8, 1, 2048, "bf"),             # cb_r (2 KB)
            (9, 2 * nt1, 4096, "f32"),      # cb_zl (72 KB fp32 partial mm1, BATCH=2)
            (10, 16, 2048, "bf"),           # cb_z (32 KB, BATCH=2)
            (11, 32, 2048, "bf"),           # cb_g4 (64 KB, 4 cols x 4 streams x 2 rows)
            (16, 16, 1088 if out_bf8 else 2048, "bf8" if out_bf8 else "bf"),  # cb_mix
            (18, 1, 4096, "f32"),           # cb_r_part (4 KB)
        ]
        if comb:
            specs.append((17, 2, 2048, "bf"))  # cb_iv (4 KB, BATCH=2)
        if fuse_inj:
            specs.extend([
                (20, 16, 2048, "bf"),    # cb_h_in (32 KB)
                (21, NT_H, 1088 if o_bf8 else 2048, "bf8" if o_bf8 else "bf"),  # cb_o
                (22, 1, 2048, "bf"),     # cb_l (2 KB)
                (23, 4, 2048, "bf"),     # cb_sel (8 KB)
                (24, 4, 2048, "bf"),     # cb_injb (8 KB)
            ])
            if wh:
                specs.append((25, 16, 2048, "bf"))  # cb_hw (32 KB)
            if fuse_sh > 0:
                specs.extend([
                    (26, 2, 2048, "bf"),     # cb_sh_g (4 KB)
                    (27, 16, 2048, "bf"),    # cb_sh_o (32 KB)
                    (29, 2, 2048, "bf"),     # cb_sh_gsig (4 KB)
                ])
                if fuse_sh == 2:
                    specs.append((28, 16, 2048, "bf"))  # cb_ex (32 KB)
        cbs = _cbd(crs, specs)
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=2, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=3, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=4, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=5, core_ranges=crs, initial_value=0),
        ]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=getattr(ttnn.MathFidelity, fid),
            fp32_dest_acc_en=True,
            math_approx_mode=bool(approx),
        )
        if out_bf8:
            cc.bfp8_pack_precise = True
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (9, 13, 14, 18):
            utd[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd

        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for (c, pid, h_half, is_min, is_max, pqid, q_nc, min_x, min_y, max_x, max_y, px, py) in core_info:
            qargs = [pid, h_half, is_min, is_max, pqid, q_nc, min_x, min_y, max_x, max_y, px, py]
            rr[c.x][c.y] = qargs
            rw[c.x][c.y] = qargs
            rc[c.x][c.y] = [pid, h_half]

        dm0_ct = [0, MT, npairs, niters, comb, fuse_inj, wh, 0, 1, 4, 5, fuse_sh, nt_y, gate_col] + _acc(*t_dm0)
        dm1_ct = [1, MT, npairs, niters, comb, fuse_inj, wh, 2, 3, 4, 5, fuse_sh, nt_y, gate_col] + _acc(*t_dm1)
        cmp_ct = [MT, npairs, niters, comb, fuse_inj, wh, _bits(1.0 / H), _bits(EPS), _bits(0.25), _bits(2.0), sig_mode, fuse_sh]
        cdefs = []
        if out_bf8:
            cdefs.append(("HC1P_MIX_BF8", "1"))
        if o_bf8:
            cdefs.append(("HC1P_O_BF8", "1"))
        k_cmp = ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/hc1p_s2_compute.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=cmp_ct, runtime_args=rc, config=cc, defines=cdefs)
        _PLAN_CACHE[pk] = (crs, cbs, sems, rr, rw, dm0_ct, dm1_ct, k_cmp)
    return _PLAN_CACHE[pk]


def gr_rows_1pass(gr, h, o_prev=None, iv_prev=None, write_h=True, fid=None, sh_fuse=None, out_bf8=False):
    """Single-pass L1-resident prefill HC (with optional fused inject from previous sub-block,
    and optional fused sh_gate_pf: sh_fuse=(sh_o, sh_y, ex_or_None, sh_h) on split==2).
    - If o_prev is None and sh_fuse is None: returns (mixed, iv_or_None)
    - Otherwise: returns (mixed, iv_or_None, h_out_or_None)
    """
    _say_once()
    dev = h.device()
    M, Hd = h.shape[-2], h.shape[-1]
    assert Hd == H and H == 2048 and HC == 4 and M % 32 == 0
    assert h.dtype == ttnn.bfloat16 and h.layout == ttnn.TILE_LAYOUT, (h.dtype, h.layout)

    fid = fid or os.environ.get("PFL_HC_1P_FID", os.environ.get("PFL_HC_FID", "HiFi2"))
    approx = int(os.environ.get("PFL_HC_1P_APPROX", "0"))
    sig_mode = int(os.environ.get("PFL_HC_1P_SIGMODE", "3"))
    sp_env = os.environ.get("PFL_HC_1P_SPLIT", "auto")
    if sp_env == "auto":
        g = dev.compute_with_storage_grid_size()
        split = 2 if (M >= 2048 and g.y >= 2) else 1
    else:
        split = int(sp_env)

    fuse_sh, nt_y, gate_col = 0, 33, 32
    sh_y = None
    sh_ex = None
    if sh_fuse is not None:
        sh_o, sh_y, sh_ex, sh_h = sh_fuse
        if split != 2:
            import fl_sh_pf
            o_prev = fl_sh_pf.sh_gate_pf(sh_o, sh_y, ex=sh_ex, h=sh_h)
            sh_y, sh_ex = None, None
        else:
            o_prev = sh_o
            fuse_sh = 2 if sh_ex is not None else 1
            nt_y = int(sh_y.shape[-1]) // 32
            gate_col = (2 * int(sh_h)) // 32
            assert sh_y.dtype == ttnn.bfloat16 and sh_y.layout == ttnn.TILE_LAYOUT
            if sh_ex is not None:
                assert sh_ex.dtype == ttnn.bfloat16 and sh_ex.layout == ttnn.TILE_LAYOUT

    if o_prev is not None:
        assert o_prev.dtype in (ttnn.bfloat16, ttnn.bfloat8_b) and o_prev.layout == ttnn.TILE_LAYOUT, (o_prev.dtype, o_prev.layout)
        assert iv_prev is not None and iv_prev.shape[-1] == 32 and iv_prev.layout == ttnn.TILE_LAYOUT, (iv_prev.shape, iv_prev.layout)
        if o_prev.dtype == ttnn.bfloat8_b and (split != 2 or fuse_sh > 0):
            o_prev = ttnn.typecast(o_prev, ttnn.bfloat16)

    entry = _prep_gr_1pass(gr, dev, split)
    nw_rm, w1, w2_pk = entry["nw_rm"], entry["w1"], entry["w2_pk"]

    comb = 1 if gr.combine else 0
    fuse_inj = 1 if o_prev is not None else 0
    wh = 1 if (fuse_inj and write_h) else 0

    mix_bf8 = bool(out_bf8 and split == 2)
    o_bf8 = bool(fuse_inj and o_prev.dtype == ttnn.bfloat8_b and split == 2 and fuse_sh == 0)
    alloc = lambda shp, dt=ttnn.bfloat16: ttnn.allocate_tensor_on_device(
        ttnn.Shape(shp), dt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    mixed = alloc([1, 1, M, Hd], ttnn.bfloat8_b if mix_bf8 else ttnn.bfloat16)
    iv = alloc([1, 1, M, 32]) if comb else None
    hout = alloc([1, HC, M, Hd]) if wh else None

    o_use = o_prev if fuse_inj else h
    l_use = iv_prev if fuse_inj else h
    y_use = sh_y if fuse_sh > 0 else o_use
    ex_use = sh_ex if fuse_sh == 2 else o_use
    iv_use = iv if comb else mixed
    ho_use = hout if wh else mixed

    t_dm1 = (w1, w2_pk, mixed, iv_use, ho_use, mixed, mixed, mixed)

    if split == 2:
        t_dm0 = (h, nw_rm, w1, w2_pk, o_use, l_use, y_use, ex_use)
        crs, cbs, sems, rr, rw, dm0_ct, dm1_ct, k_cmp = _get_plan_s2(
            dev, M, comb, fuse_inj, wh, fid, approx, sig_mode, fuse_sh, nt_y, gate_col, mix_bf8, o_bf8, t_dm0, t_dm1)
        dm_src = f"{KDIR}/hc1p_s2_dm.cpp"
        dm0_cra = [h.buffer_address(), nw_rm.buffer_address(), w1.buffer_address(),
                   w2_pk.buffer_address(), o_use.buffer_address(), l_use.buffer_address(),
                   y_use.buffer_address(), ex_use.buffer_address()]
    else:
        t_dm0 = (h, nw_rm, w1, w2_pk, o_use, l_use)
        qspec = os.environ.get("PFL_HC_1P_Q", "2x2")
        crs, cbs, sems, rr, rw, dm0_ct, dm1_ct, k_cmp = _get_plan_s1(
            dev, M, comb, fuse_inj, wh, fid, approx, sig_mode, qspec, t_dm0, t_dm1)
        dm_src = f"{KDIR}/hc1p_dm.cpp"
        dm0_cra = [h.buffer_address(), nw_rm.buffer_address(), w1.buffer_address(),
                   w2_pk.buffer_address(), o_use.buffer_address(), l_use.buffer_address()]
    dm1_cra = [w1.buffer_address(), w2_pk.buffer_address(), mixed.buffer_address(),
               iv_use.buffer_address(), ho_use.buffer_address()]
    dm0_defs = [("HC1P_O_BF8", "1")] if o_bf8 else []
    dm1_defs = [("HC1P_MIX_BF8", "1")] if mix_bf8 else []

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=dm_src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=dm0_ct, runtime_args=rr, common_runtime_args=dm0_cra,
            config=ttnn.ReaderConfigDescriptor(), defines=dm0_defs),
        ttnn.KernelDescriptor(
            kernel_source=dm_src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=dm1_ct, runtime_args=rw, common_runtime_args=dm1_cra,
            config=ttnn.WriterConfigDescriptor(), defines=dm1_defs),
        k_cmp,
    ]
    io = [h, nw_rm, w1, w2_pk, mixed]
    if comb:
        io.append(iv)
    if fuse_inj:
        io.extend([o_prev, iv_prev])
        if fuse_sh >= 1:
            io.append(sh_y)
        if fuse_sh == 2:
            io.append(sh_ex)
        if wh:
            io.append(hout)
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
    return (mixed, iv, hout) if fuse_inj else (mixed, iv)
