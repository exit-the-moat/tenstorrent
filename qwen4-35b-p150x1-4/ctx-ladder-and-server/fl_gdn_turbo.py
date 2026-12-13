"""Phase-4 Heroic Prefill GDN Turbo Path (opt-in: PFL_GDN_TURBO=1, default OFF).

Replaces the 13-op Phase-3 GDN prefill path (~9.61 ms/L kernels, 10.67 ms/L span @ T=8192)
with a 6-op Blackhole-native turbo pipeline (~4.30 ms/L kernels = 129.1 ms across 30L, 2.46x speedup):
  1. 110-core 11x10 2D-mcast bf16->bf8_b in_proj (LoFi, subblock <= 8, bw=8 -> 1.13 ms/L, no typecast).
  2. firt2 (Zero-untilize/zero-tilize FPU Toeplitz-shift 4-tap causal conv1d + SiLU + balanced 16-head
     Q/K L2-norm with folded 1/sqrt(128) scale + direct TILE new_conv -> 1.02 ms/L).
  3. ab_bg_f32 (in-place a,b -> fp32 [1,T,32] beta/g with optional valid_len masking -> 0.020 ms/L;
     eliminates typecast + permute + 0.59 ms [32,NC,32,1] reshape).
  4. GdnTurboFused (96-core 1-program fused 64-producer + 32-receiver HiFi4/fp32 recurrence:
     block-diagonal Euler product (I+D)(I+D^2)(I+D^4)(I+D^8) + B8@N10@B8 WY inverse in 7 DST passes,
     VectorMode::C col-0 exp_tile, in-kernel zero initial-state fast path deleting the 1.035 ms
     build_zero_state stall -> 1.305 ms/L, 3.36x faster than stock chunk_gdn_fused!).
  5. gatek_norm2 (110-core bf16-DST RMSNorm(o) * w * sigmoid(z) -> flat bf8_b gated -> 0.451 ms/L).
  6. 110-core 11x10 2D-mcast bf8_b->bf16 out_proj (LoFi, bw=16, sub=(1,6) -> 0.378 ms/L).
"""
import math
import os
import struct
import torch
import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_gdn_pf")
_RCFG = ttnn.ReaderConfigDescriptor()
_WCFG = ttnn.WriterConfigDescriptor()

_SHIFT_CACHE = {}
_CONST_CACHE = {}
_PLAN_CACHE = {}
_CFG_CACHE = {}
_CK_CACHE = {}


def _f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _acc_ct(*ts):
    return [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]


def _ck_mm(dev):
    key = id(dev)
    if key not in _CK_CACHE:
        _CK_CACHE[key] = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=True,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
    return _CK_CACHE[key]


def cfg2d_turbo(dev, M, K, N, in0_dt, out_dt, max_bw=16):
    """Dynamic 110-core 2D-mcast config honoring exact Blackhole L1 CB budgets for ANY T."""
    bw32_m = os.environ.get("PFL_MM_BW32", "0")
    key = (id(dev), M, K, N, in0_dt, out_dt, max_bw, bw32_m)
    if key in _CFG_CACHE:
        return _CFG_CACHE[key]
    g = dev.compute_with_storage_grid_size()
    gx = g.x
    if bw32_m in ("1", "2") and gx == 11 and g.y == 10 and M == 8192 and K == 2048 and in0_dt == ttnn.bfloat8_b and max_bw >= 16:
        if N == 6208 and out_dt == ttnn.bfloat8_b and bw32_m == "1":
            pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
                in0_block_w=32, out_subblock_h=1, out_subblock_w=6,
                out_block_h=13, out_block_w=6, per_core_M=26, per_core_N=18,
                transpose_mcast=False, fused_activation=None,
            )
            _CFG_CACHE[key] = pc
            return pc
        if N == 2048 and out_dt == ttnn.bfloat8_b:
            pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
                in0_block_w=(32 if bw32_m == "1" else 16), out_subblock_h=1, out_subblock_w=6,
                out_block_h=13, out_block_w=6, per_core_M=26, per_core_N=6,
                transpose_mcast=False, fused_activation=None,
            )
            _CFG_CACHE[key] = pc
            return pc
        if N == 800 and out_dt == ttnn.bfloat16:
            pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
                in0_block_w=32, out_subblock_h=1, out_subblock_w=3,
                out_block_h=13, out_block_w=3, per_core_M=26, per_core_N=3,
                transpose_mcast=False, fused_activation=None,
            )
            _CFG_CACHE[key] = pc
            return pc
    mt, kt, nt = (M + 31) // 32, (K + 31) // 32, (N + 31) // 32
    gy = min(g.y, mt)
    pcm = (mt + gy - 1) // gy
    pcn = (nt + gx - 1) // gx

    tb0 = 1088 if in0_dt == ttnn.bfloat8_b else 2048
    tb1 = 1088  # bf8 weights
    tbo = 1088 if out_dt == ttnn.bfloat8_b else 2048
    tbi = 2048  # bf16 interm accumulator
    # When out_dt == bf16, tt-metal aliases cb_out and cb_interm; when bf8, both live in L1.
    out_tile_b = tbo if out_dt == ttnn.bfloat16 else (tbi + tbo)
    nd = dev.get_num_devices() if hasattr(dev, "get_num_devices") else 1
    l1_cap = (1440000 if out_dt == ttnn.bfloat16 else 1350000) - (64000 if nd > 1 else 0)
    if nd == 1 and os.environ.get("Q4_COMBFUSE", "0") == "1":
        l1_cap = min(l1_cap, 1200000)

    # Pick largest (bw, obh*obw, subblock) fitting L1; prefer larger bw (8 or 16) + wider subblock <= 8
    best = None
    bw_cands = [b for b in (16, 8, 4, 2, 1) if b <= max_bw and b <= kt and kt % b == 0]
    obh_cands = [d for d in range(pcm, 0, -1) if pcm % d == 0]
    obw_cands = [d for d in range(pcn, 0, -1) if pcn % d == 0]
    for bw in bw_cands:
        for obh in obh_cands:
            for obw in obw_cands:
                l1 = 2 * bw * (obh * tb0 + obw * tb1) + obh * obw * out_tile_b
                if l1 > l1_cap:
                    continue
                sh, sw = 1, 1
                for h_ in range(min(obh, 8), 0, -1):
                    if obh % h_:
                        continue
                    for w_ in range(min(obw, 8 // h_), 0, -1):
                        if obw % w_:
                            continue
                        if h_ * w_ > sh * sw or (h_ * w_ == sh * sw and w_ > sw):
                            sh, sw = h_, w_
                # Score: prefer subblock >= 4, then bw up to 8 (or 16 when ob == pc), then full obh*obw
                full_ob = int(obh == pcm and obw == pcn)
                bw_pref = min(bw, 16 if (full_ob or (max_bw >= 16 and in0_dt == ttnn.bfloat8_b and out_dt == ttnn.bfloat8_b and obh * obw >= 100)) else 8)
                score = (int(sh * sw >= 4 or (bw_pref == 16 and not full_ob)), bw_pref, obh * obw, sh * sw, sw)
                if best is None or score > best[0]:
                    best = (score, bw, obh, obw, sh, sw)
    assert best is not None, f"cfg2d_turbo: no L1-valid config for M={M},K={K},N={N}"
    _, bw, obh, obw, sh, sw = best
    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
        in0_block_w=bw,
        out_subblock_h=sh,
        out_subblock_w=sw,
        out_block_h=obh,
        out_block_w=obw,
        per_core_M=pcm,
        per_core_N=pcn,
        transpose_mcast=False,
        fused_activation=None,
    )
    _CFG_CACHE[key] = pc
    return pc


def _shift_tiles(dev, nshift=9):
    key = (id(dev), nshift)
    if key not in _SHIFT_CACHE:
        mats = [torch.eye(32, dtype=torch.bfloat16)]
        for k in (1, 2, 3):
            S = torch.zeros(32, 32, dtype=torch.bfloat16)
            for i in range(k, 32):
                S[i, i - k] = 1.0
            mats.append(S)
        for k in (1, 2, 3):
            P = torch.zeros(32, 32, dtype=torch.bfloat16)
            for i in range(k):
                P[i, 32 - k + i] = 1.0
            mats.append(P)
        C_save = torch.zeros(32, 32, dtype=torch.bfloat16)
        for i in range(3):
            C_save[i, 29 + i] = 1.0
        mats.append(C_save)
        C_init = torch.zeros(32, 32, dtype=torch.bfloat16)
        for i in range(3):
            C_init[29 + i, i] = 1.0
        mats.append(C_init)
        if nshift == 10:
            mats.append(torch.ones(32, 32, dtype=torch.bfloat16))
        cat = torch.cat(mats, dim=1).reshape(1, 1, 32, nshift * 32).contiguous()
        _SHIFT_CACHE[key] = ttnn.from_torch(
            cat, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
            mesh_mapper=ttnn.ReplicateTensorToMesh(dev), memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return _SHIFT_CACHE[key]


def _turbo_consts(dev):
    key = id(dev)
    if key not in _CONST_CACHE:
        eye = torch.eye(32, dtype=torch.float32)
        tril = torch.tril(torch.ones(32, 32, dtype=torch.float32))
        ones = torch.ones(32, 32, dtype=torch.float32)
        ii = torch.arange(32).unsqueeze(1)
        jj = torch.arange(32).unsqueeze(0)
        blk = lambda sz: ((ii // sz) == (jj // sz)).float()
        m2 = blk(2)
        m4 = blk(4) - m2
        m8 = blk(8) - blk(4)
        m16 = blk(16) - blk(8)
        m32 = 1.0 - blk(16)
        im1 = eye - 1.0
        const6 = torch.cat([eye, tril, ones, m2, m4, im1, m8, m16, m32], dim=1).reshape(1, 1, 32, 9 * 32).contiguous()
        ehs = []
        for h in range(32):
            e = torch.zeros(32, 32, dtype=torch.float32)
            e[h, 0] = 1.0
            ehs.append(e)
        col_sel = torch.cat(ehs, dim=1).reshape(1, 1, 32, 32 * 32).contiguous()
        rep = ttnn.ReplicateTensorToMesh(dev)
        _dram = ttnn.DRAM_MEMORY_CONFIG
        c6 = ttnn.from_torch(const6, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=rep, memory_config=_dram)
        eh = ttnn.from_torch(col_sel, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=rep, memory_config=_dram)
        _CONST_CACHE[key] = (c6, eh)
    return _CONST_CACHE[key]


def firt2_call(dev, taps_tile, qkvzab, conv_state, T, D, qk_dim, norm_qk=True, write_st=True, eps=1e-6, v2=False):
    """Zero-untilize FPU Toeplitz 4-tap conv1d + SiLU + balanced 16-head Q/K L2-norm + TILE new_conv."""
    W = 4
    NT, KT, NK, NR, NG = D // 32, qk_dim // 32, qk_dim // 128, T // 32, D // 128
    NQ = -(-int(qkvzab.shape[-1]) // 32)
    nshift = 10 if v2 else 9
    shift = _shift_tiles(dev, nshift=nshift)
    has_prev = conv_state is not None
    cs_in = conv_state if has_prev else shift
    _dram = ttnn.DRAM_MEMORY_CONFIG

    q = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, qk_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, _dram)
    k = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, qk_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, _dram)
    v = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, D - 2 * qk_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, _dram)
    st = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 3, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, _dram) if write_st else shift

    tb = 2048
    tbx = 1088 if qkvzab.dtype == ttnn.bfloat8_b else 2048
    pk = ("firt2", id(dev), NR, NG, NK, qkvzab.dtype, v2)
    plan = _PLAN_CACHE.get(pk)
    if plan is None:
        g = dev.compute_with_storage_grid_size()
        U_qk = (2 * NK) * NR
        U_v = (NG - 2 * NK) * NR
        nc = min(g.x * g.y, max(U_qk, U_v))
        coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
        cset = (ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
                if nc == g.x * g.y else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords]))
        rta = ttnn.RuntimeArgs()
        for i, c in enumerate(coords):
            q0 = i * U_qk // nc
            q1 = (i + 1) * U_qk // nc
            v0 = U_qk + i * U_v // nc
            v1 = U_qk + (i + 1) * U_v // nc
            rta[c.x][c.y] = [q0, q1, v0, v1, NR]
        cbs = [
            ttnn.CBDescriptor(total_size=2 * W * tbx, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(0, qkvzab.dtype, tbx)]),
            ttnn.CBDescriptor(total_size=4 * W * tb,  core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=nshift * tb, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(2, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=4 * W * tb,  core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(3, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=4 * W * tb,  core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(4, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=W * tb,      core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(5, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=W * tb,      core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(6, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=1 * tb,      core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(7, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=W * tb,      core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(9, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=2 * W * tb,  core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(16, ttnn.bfloat16, tb)]),
            ttnn.CBDescriptor(total_size=W * tb,      core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(17, ttnn.bfloat16, tb)]),
        ]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=(ttnn.MathFidelity.LoFi if v2 else ttnn.MathFidelity.HiFi2),
            fp32_dest_acc_en=False, math_approx_mode=True,
        )
        plan = (cset, rta, cbs, cc)
        _PLAN_CACHE[pk] = plan
    cset, rta, cbs, cc = plan

    scale_bits = _f32_bits(1.0 / math.sqrt(128.0))
    eps_bits = _f32_bits(eps)
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "firt2_v4_reader.cpp" if v2 else "firt2_reader.cpp"), core_ranges=cset,
            compile_time_args=[W, NT, NQ, tbx, int(has_prev)] + _acc_ct(qkvzab, cs_in, taps_tile, shift),
            common_runtime_args=[qkvzab.buffer_address(), cs_in.buffer_address(), taps_tile.buffer_address(), shift.buffer_address()],
            runtime_args=rta, config=_RCFG,
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "firt2_v4_compute.cpp" if v2 else "firt2_compute.cpp"), core_ranges=cset,
            compile_time_args=[W, int(has_prev), int(write_st), int(norm_qk), NK, scale_bits, eps_bits],
            runtime_args=rta, config=cc,
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "firt2_writer.cpp"), core_ranges=cset,
            compile_time_args=[W, NT, KT, int(write_st)] + _acc_ct(q, k, v, st),
            common_runtime_args=[q.buffer_address(), k.buffer_address(), v.buffer_address(), st.buffer_address()],
            runtime_args=rta, config=_WCFG,
        ),
    ]
    ttnn.generic_op([qkvzab, cs_in, taps_tile, shift, q, k, v, st], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return (q, k, v), (st if write_st else None)


def ab_bg_f32_call(dev, qkvzab, dtb_tile, aneg_tile, T, a_col, b_col, valid_mask=None):
    """In-place a, b -> fp32 [1, T, 32] beta & g (with optional valid_len mask)."""
    NR = T // 32
    NQ = -(-int(qkvzab.shape[-1]) // 32)
    TBQ = 1088 if qkvzab.dtype == ttnn.bfloat8_b else 2048
    has_mask = valid_mask is not None
    m_in = valid_mask if has_mask else dtb_tile
    _dram = ttnn.DRAM_MEMORY_CONFIG
    beta = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, _dram)
    gdec = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, _dram)

    pk = ("ab_bg_f32", id(dev), NR, qkvzab.dtype)
    plan = _PLAN_CACHE.get(pk)
    if plan is None:
        g = dev.compute_with_storage_grid_size()
        nc = min(g.x * g.y, NR)
        coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
        cset = (ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
                if nc == g.x * g.y else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords]))
        rrw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(coords):
            r0 = i * NR // nc
            r1 = (i + 1) * NR // nc
            rrw[c.x][c.y] = [r0, r1]
            rc[c.x][c.y] = [r1 - r0]
        tb_bf, tb_f32 = 2048, 4096
        cbs = [
            ttnn.CBDescriptor(total_size=2 * TBQ,    core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(0, qkvzab.dtype, TBQ)]),
            ttnn.CBDescriptor(total_size=2 * TBQ,    core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(1, qkvzab.dtype, TBQ)]),
            ttnn.CBDescriptor(total_size=1 * tb_bf,  core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(2, ttnn.bfloat16, tb_bf)]),
            ttnn.CBDescriptor(total_size=1 * tb_bf,  core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(3, ttnn.bfloat16, tb_bf)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(4, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(5, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(16, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(17, ttnn.float32, tb_f32)]),
        ]
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        plan = (cset, rrw, rc, cbs, cc)
        _PLAN_CACHE[pk] = plan
    cset, rrw, rc, cbs, cc = plan

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "ab_bg_f32_reader.cpp"), core_ranges=cset,
            compile_time_args=[NQ, a_col // 32, b_col // 32, TBQ, int(has_mask)] + _acc_ct(qkvzab, dtb_tile, aneg_tile, m_in),
            common_runtime_args=[qkvzab.buffer_address(), dtb_tile.buffer_address(), aneg_tile.buffer_address(), m_in.buffer_address()],
            runtime_args=rrw, config=_RCFG,
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "ab_bg_f32_compute.cpp"), core_ranges=cset,
            compile_time_args=[int(has_mask)], runtime_args=rc, config=cc,
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "ab_bg_f32_writer.cpp"), core_ranges=cset,
            compile_time_args=_acc_ct(beta, gdec),
            common_runtime_args=[beta.buffer_address(), gdec.buffer_address()],
            runtime_args=rrw, config=_WCFG,
        ),
    ]
    ttnn.generic_op([qkvzab, dtb_tile, aneg_tile, m_in, beta, gdec], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return beta, gdec


def gdn_turbo_fused_call(dev, q, k, v, g_dec, beta, init_state=None, o_dtype=ttnn.bfloat16, fid=ttnn.MathFidelity.HiFi4,
                         hk=16, hv=32):
    """Fused 1-program GDN prep -> scan (Euler WY inverse + VectorMode::C + in-L1 zero init).
    Supports both ND=1 (hk=16, hv=32 -> 96 cores, NP=2, NS=1) and
    ND=2 TP shard (hk=8, hv=16 -> 96 cores, NP=4 prep + NS=2 V-split scan per head!).
    """
    HK, HV, KT, VT_FULL = hk, hv, 4, 4
    if HV == 32:
        NP, NS = 2, 1
    else:
        NP = int(os.environ.get("PFL_GDN_TURBO_NP", "4"))
        NS = int(os.environ.get("PFL_GDN_TURBO_NS", "2"))
    assert NP in (2, 4) and NS in (1, 2) and HV in (16, 32)
    assert NP >= NS  # ensures cb_vbeta (NBUF * VT_S) >= VT_FULL
    VT_S = VT_FULL // NS
    T = int(q.shape[1])
    NC = T // 32
    TBO = 2048 if o_dtype == ttnn.bfloat16 else 4096
    o_bf16 = int(o_dtype == ttnn.bfloat16)
    const6, col_sel = _turbo_consts(dev)
    has_init = init_state is not None
    s0_in = init_state if has_init else const6
    if has_init and s0_in.dtype != ttnn.float32:
        s0_in = ttnn.typecast(s0_in, ttnn.float32)

    _dram = ttnn.DRAM_MEMORY_CONFIG
    o_out = ttnn.allocate_tensor_on_device(ttnn.Shape([HV, T, 128]), o_dtype, ttnn.TILE_LAYOUT, dev, _dram)
    final_s = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HV, 128, 128]), ttnn.float32, ttnn.TILE_LAYOUT, dev, _dram)

    scan_fid_name = os.environ.get("PFL_GDN_SCAN_FID", "HiFi4")
    scan_fid = getattr(ttnn.MathFidelity, scan_fid_name)
    gdn_approx = os.environ.get("PFL_GDN_TURBO_APPROX", "0") == "1"
    pk = ("gdn_turbo", id(dev), HK, HV, NP, NS, NC, o_dtype, fid, scan_fid, gdn_approx)
    plan = _PLAN_CACHE.get(pk)
    if plan is None:
        rcv_cores, prod_cores = [], []  # rcv_cores: (h, s, CoreCoord)
        if HV == 32:
            for h in range(30):
                row, x0 = h // 3, (h % 3) * 3
                rcv_cores.append((h, 0, ttnn.CoreCoord(x0, row)))
                prod_cores.append((h, 0, ttnn.CoreCoord(x0 + 1, row)))
                prod_cores.append((h, 1, ttnn.CoreCoord(x0 + 2, row)))
            rcv_cores.append((30, 0, ttnn.CoreCoord(9, 0)))
            prod_cores.append((30, 0, ttnn.CoreCoord(9, 1)))
            prod_cores.append((30, 1, ttnn.CoreCoord(10, 1)))
            rcv_cores.append((31, 0, ttnn.CoreCoord(9, 2)))
            prod_cores.append((31, 0, ttnn.CoreCoord(9, 3)))
            prod_cores.append((31, 1, ttnn.CoreCoord(10, 3)))
        elif HV == 16 and NS == 2 and NP == 4:
            # 16 heads x (2 V-split scan + 4 prep) = 96 cores: compact 1-hop 2x3 clusters!
            for h in range(15):
                y0, x0 = (h // 3) * 2, (h % 3) * 3
                rcv_cores.append((h, 0, ttnn.CoreCoord(x0, y0)))
                rcv_cores.append((h, 1, ttnn.CoreCoord(x0, y0 + 1)))
                prod_cores.append((h, 0, ttnn.CoreCoord(x0 + 1, y0)))
                prod_cores.append((h, 1, ttnn.CoreCoord(x0 + 2, y0)))
                prod_cores.append((h, 2, ttnn.CoreCoord(x0 + 1, y0 + 1)))
                prod_cores.append((h, 3, ttnn.CoreCoord(x0 + 2, y0 + 1)))
            rcv_cores.append((15, 0, ttnn.CoreCoord(9, 0)))
            rcv_cores.append((15, 1, ttnn.CoreCoord(10, 0)))
            prod_cores.append((15, 0, ttnn.CoreCoord(9, 1)))
            prod_cores.append((15, 1, ttnn.CoreCoord(10, 1)))
            prod_cores.append((15, 2, ttnn.CoreCoord(9, 2)))
            prod_cores.append((15, 3, ttnn.CoreCoord(10, 2)))
        elif HV == 16 and NS == 2 and NP == 2:
            # 16 heads x (2 scan + 2 prep) = 64 cores: 2x2 clusters
            for h in range(16):
                y0, x0 = (h // 5) * 2, (h % 5) * 2
                rcv_cores.append((h, 0, ttnn.CoreCoord(x0, y0)))
                rcv_cores.append((h, 1, ttnn.CoreCoord(x0, y0 + 1)))
                prod_cores.append((h, 0, ttnn.CoreCoord(x0 + 1, y0)))
                prod_cores.append((h, 1, ttnn.CoreCoord(x0 + 1, y0 + 1)))
        elif HV == 16 and NS == 1 and NP == 4:
            # 16 heads x (1 rcv + 4 prod) = 80 cores: 2 heads/row across rows 0..7
            for h in range(16):
                row, x0 = h >> 1, (h & 1) * 5
                rcv_cores.append((h, 0, ttnn.CoreCoord(x0, row)))
                for p in range(4):
                    prod_cores.append((h, p, ttnn.CoreCoord(x0 + 1 + p, row)))
        else:
            # 16 heads x (1 rcv + 2 prod) = 48 cores: 3 heads/row across rows 0..5
            for h in range(16):
                row, x0 = h // 3, (h % 3) * 3
                rcv_cores.append((h, 0, ttnn.CoreCoord(x0, row)))
                for p in range(2):
                    prod_cores.append((h, p, ttnn.CoreCoord(x0 + 1 + p, row)))

        rcv_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for _, _, c in rcv_cores])
        prod_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for _, _, c in prod_cores])
        union_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for _, _, c in rcv_cores] + [ttnn.CoreRange(c, c) for _, _, c in prod_cores])

        tb_f32, tb_bf, NBUF = 4096, 2048, NP
        cbs = [
            ttnn.CBDescriptor(total_size=NBUF * VT_S * tb_f32, core_ranges=union_set, format_descriptors=[ttnn.CBFormatDescriptor(14, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=NBUF * KT * tb_f32, core_ranges=union_set, format_descriptors=[ttnn.CBFormatDescriptor(18, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=NBUF * KT * tb_f32, core_ranges=union_set, format_descriptors=[ttnn.CBFormatDescriptor(19, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=NBUF * 1  * tb_f32, core_ranges=union_set, format_descriptors=[ttnn.CBFormatDescriptor(20, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=NBUF * KT * tb_f32, core_ranges=union_set, format_descriptors=[ttnn.CBFormatDescriptor(24, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=NBUF * 1  * tb_f32, core_ranges=union_set, format_descriptors=[ttnn.CBFormatDescriptor(22, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=NBUF * 1  * tb_f32, core_ranges=union_set, format_descriptors=[ttnn.CBFormatDescriptor(13, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * KT * tb_bf,  core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(0,  ttnn.bfloat16, tb_bf)]),
            ttnn.CBDescriptor(total_size=2 * KT * tb_bf,  core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(1,  ttnn.bfloat16, tb_bf)]),
            ttnn.CBDescriptor(total_size=2 * VT_FULL * tb_bf, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(2,  ttnn.bfloat16, tb_bf)]),
            ttnn.CBDescriptor(total_size=2 * 1  * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(3,  ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * 1  * tb_f32, core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(4,  ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=9 * tb_f32,      core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(5,  ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32,      core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(6,  ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32,      core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(7,  ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32,      core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(8,  ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32,      core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(9,  ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32,      core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(10, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32,      core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(11, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32,      core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(12, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=KT * tb_f32,     core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(15, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=KT * tb_f32,     core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(16, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32,      core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(17, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * tb_f32,      core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(21, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32,      core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(23, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32,      core_ranges=prod_set, format_descriptors=[ttnn.CBFormatDescriptor(26, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=KT * VT_S * tb_f32, core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(0,  ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=KT * VT_S * tb_f32, core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(1,  ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=KT * VT_S * tb_f32, core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(2,  ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=1 * tb_f32,         core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(3,  ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=VT_S * tb_f32,      core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(4,  ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=VT_S * tb_f32,      core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(5,  ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * VT_S * TBO,     core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(16, o_dtype,      TBO)]),
            ttnn.CBDescriptor(total_size=KT * VT_S * tb_f32, core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(17, ttnn.float32, tb_f32)]),
            ttnn.CBDescriptor(total_size=2 * tb_bf,          core_ranges=rcv_set, format_descriptors=[ttnn.CBFormatDescriptor(25, ttnn.bfloat16, tb_bf)]),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=union_set, initial_value=NS)] + [
            ttnn.SemaphoreDescriptor(id=1 + p, core_ranges=union_set, initial_value=0) for p in range(NP)
        ]
        rcv_by_hs = {(h, s): dev.worker_core_from_logical_core(c) for h, s, c in rcv_cores}
        prod_by_hp = {(h, p): dev.worker_core_from_logical_core(c) for h, p, c in prod_cores}
        pr_rt, pc_rt, pt_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for h, p, c in prod_cores:
            n_items = (NC - p + NP - 1) // NP if p < NC else 0
            pr_rt[c.x][c.y] = [NC, NP, p, h]
            pc_rt[c.x][c.y] = [n_items]
            r_coords = []
            for s in range(NS):
                rn = rcv_by_hs[(h, s)]
                r_coords.extend([rn.x, rn.y])
            pt_rt[c.x][c.y] = [NC, NP, p] + r_coords
        sr_rt, sc_rt, sw_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for h, s, c in rcv_cores:
            v_off = s * VT_S
            p_coords = []
            for p in range(NP):
                pn = prod_by_hp[(h, p)]
                p_coords.extend([pn.x, pn.y])
            sr_rt[c.x][c.y] = [NC, h, v_off] + p_coords
            sc_rt[c.x][c.y] = [NC]
            sw_rt[c.x][c.y] = [NC, h, v_off]
        cc_p = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=gdn_approx)
        cc_s = ttnn.ComputeConfigDescriptor(math_fidelity=scan_fid, fp32_dest_acc_en=True, math_approx_mode=gdn_approx)
        plan = (prod_set, rcv_set, cbs, sems, pr_rt, pc_rt, pt_rt, sr_rt, sc_rt, sw_rt, cc_p, cc_s)
        _PLAN_CACHE[pk] = plan
    prod_set, rcv_set, cbs, sems, pr_rt, pc_rt, pt_rt, sr_rt, sc_rt, sw_rt, cc_p, cc_s = plan

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gdn_turbo_prep_reader.cpp"), core_ranges=prod_set,
            compile_time_args=[HK, HV, KT, VT_FULL] + _acc_ct(q, k, v, g_dec, beta, const6, col_sel),
            common_runtime_args=[q.buffer_address(), k.buffer_address(), v.buffer_address(),
                                 g_dec.buffer_address(), beta.buffer_address(), const6.buffer_address(), col_sel.buffer_address()],
            runtime_args=pr_rt, config=_RCFG,
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gdn_turbo_prep_compute.cpp"), core_ranges=prod_set,
            compile_time_args=[KT, VT_FULL], runtime_args=pc_rt, config=cc_p,
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gdn_turbo_prep_tx.cpp"), core_ranges=prod_set,
            compile_time_args=[KT, VT_FULL, 0, 1, NS], runtime_args=pt_rt, config=_WCFG,
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gdn_turbo_scan_rx.cpp"), core_ranges=rcv_set,
            compile_time_args=[KT, VT_S, int(has_init), 0, 1, NP, VT_FULL] + _acc_ct(s0_in, const6),
            common_runtime_args=[s0_in.buffer_address(), const6.buffer_address()],
            runtime_args=sr_rt, config=_RCFG,
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gdn_turbo_scan_compute.cpp"), core_ranges=rcv_set,
            compile_time_args=[KT, VT_S, o_bf16], runtime_args=sc_rt, config=cc_s,
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gdn_turbo_scan_wr.cpp"), core_ranges=rcv_set,
            compile_time_args=[KT, VT_S, TBO, VT_FULL] + _acc_ct(o_out, final_s),
            common_runtime_args=[o_out.buffer_address(), final_s.buffer_address()],
            runtime_args=sw_rt, config=_WCFG,
        ),
    ]
    ttnn.generic_op([q, k, v, g_dec, beta, const6, col_sel, s0_in, o_out, final_s],
                    ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
    return o_out, final_s


def gatek_norm2_call(dev, o, qkvzab, w32, Nv=32, Dv=128, z_col=8192, eps=1e-6, sigmoid=True,
                     out_dtype=ttnn.bfloat8_b, fp32_acc=False, v2=False):
    """110-core RMSNorm(o) * w * sigmoid(z) -> flat [1, T, Nv*Dv] bf8_b/bf16."""
    T = int(o.shape[-2])
    NR, DT = T // 32, Dv // 32
    NQ = -(-int(qkvzab.shape[-1]) // 32)
    TBO = 4096 if o.dtype == ttnn.float32 else 2048
    TBZ = 1088 if qkvzab.dtype == ttnn.bfloat8_b else 2048
    TBOUT = 1088 if out_dtype == ttnn.bfloat8_b else 2048
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, Nv * Dv]), out_dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)

    pk = ("gatek_norm2", id(dev), NR, Nv, DT, o.dtype, qkvzab.dtype, out_dtype, fp32_acc, v2)
    plan = _PLAN_CACHE.get(pk)
    if plan is None:
        g = dev.compute_with_storage_grid_size()
        NU = NR * Nv
        nc = min(g.x * g.y, NU)
        coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
        cset = (ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
                if nc == g.x * g.y else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords]))
        rr, rc, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(coords):
            u0 = i * NU // nc
            u1 = (i + 1) * NU // nc
            rr[c.x][c.y] = [u0, u1, NR]
            rc[c.x][c.y] = [u1 - u0]
            rw[c.x][c.y] = [u0, u1]
        nb = 2 if (v2 and not fp32_acc) else 1
        cbs = [
            ttnn.CBDescriptor(total_size=n * ps, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(idx, dt, ps)])
            for idx, n, dt, ps in (
                (0, 8 * nb, o.dtype, TBO), (1, 8 * nb, qkvzab.dtype, TBZ),
                (2, DT, ttnn.bfloat16, 2048), (3, 1, ttnn.bfloat16, 2048),
                (4, DT * nb, ttnn.bfloat16, 2048), (5, nb, ttnn.bfloat16, 2048),
                (6, DT * nb, ttnn.bfloat16, 2048), (7, DT * nb, ttnn.bfloat16, 2048),
                (16, 8 * nb, out_dtype, TBOUT),
            )
        ]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=(ttnn.MathFidelity.LoFi if (v2 and not fp32_acc) else ttnn.MathFidelity.HiFi2),
            fp32_dest_acc_en=fp32_acc, math_approx_mode=(not fp32_acc),
        )
        plan = (cset, rr, rc, rw, cbs, cc)
        _PLAN_CACHE[pk] = plan
    cset, rr, rc, rw, cbs, cc = plan

    dfs = [("GATEK_SIGMOID", "1")] if sigmoid else []
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gatek_norm2_reader.cpp"), core_ranges=cset,
            compile_time_args=[Nv, DT, NQ, z_col // 32, TBO, TBZ] + _acc_ct(o, qkvzab, w32),
            common_runtime_args=[o.buffer_address(), qkvzab.buffer_address(), w32.buffer_address()],
            runtime_args=rr, config=_RCFG,
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gatek_norm2_v4_compute.cpp" if (v2 and not fp32_acc) else "gatek_norm2_compute.cpp"), core_ranges=cset,
            compile_time_args=[DT, _f32_bits(1.0 / Dv), _f32_bits(eps), int(o.dtype == ttnn.bfloat16), int(qkvzab.dtype == ttnn.bfloat8_b)],
            runtime_args=rc, defines=dfs, config=cc,
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gatek_norm_writer.cpp"), core_ranges=cset,
            compile_time_args=[DT, TBOUT] + _acc_ct(out),
            common_runtime_args=[out.buffer_address()],
            runtime_args=rw, config=_WCFG,
        ),
    ]
    ttnn.generic_op([o, qkvzab, w32, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


def gdn_turbo_forward(gpf, x, valid_len=None):
    """Full 6-op Phase-4 GDN Turbo prefill forward for GdnPrefillFast (PFL_GDN_TURBO=1)."""
    dev = gpf.dev
    g = gpf.g
    w = g.weights
    _dram = ttnn.DRAM_MEMORY_CONFIG
    is_4d = len(x.shape) == 4
    T = int(x.shape[-2])
    H_ = int(x.shape[-1])
    x3 = ttnn.reshape(x, (1, T, H_)) if is_4d else x

    qkv_bf16 = os.environ.get("PFL_GDN_TURBO_QKV_BF16", "0") == "1"
    o_fp32 = os.environ.get("PFL_GDN_TURBO_O_FP32", "0") == "1"
    turbo_v2 = os.environ.get("PFL_GDN_TURBO_V2", "0") == "1"
    fid_name = os.environ.get("PFL_GDN_TURBO_FID", "HiFi4")
    fid = getattr(ttnn.MathFidelity, fid_name)

    qkv_dt = ttnn.bfloat16 if qkv_bf16 else ttnn.bfloat8_b
    o_dt = ttnn.float32 if o_fp32 else ttnn.bfloat16
    ck_mm = _ck_mm(dev)

    # 1. Fast 110-core 2D-mcast bf16/bf8->bf8_b in_proj
    N_all = int(gpf.w_qkvzab.shape[-1])
    _default_bw = 16 if (turbo_v2 and x3.dtype == ttnn.bfloat8_b and qkv_dt == ttnn.bfloat8_b) else 8
    in_max_bw = int(os.environ.get("PFL_GDN_IN_BW", str(_default_bw)))
    qkvzab = ttnn.matmul(
        x3, gpf.w_qkvzab,
        program_config=cfg2d_turbo(dev, T, H_, N_all, x3.dtype, qkv_dt, max_bw=in_max_bw),
        compute_kernel_config=ck_mm,
        memory_config=_dram,
        dtype=qkv_dt,
    )

    # 2. Zero-untilize FPU Toeplitz 4-tap conv1d + SiLU + balanced 16-head Q/K L2-norm + TILE new_conv
    is_partial = valid_len is not None and valid_len < T
    (q, k, v), new_conv = firt2_call(
        dev, gpf.taps_tile, qkvzab, g.fused_conv_state, T, gpf.D, gpf.qk_dim,
        norm_qk=True, write_st=(not is_partial), eps=1e-6, v2=turbo_v2,
    )
    if is_partial:
        Km1 = 3
        sel_p_t = torch.zeros(1, Km1, Km1, dtype=torch.bfloat16)
        sel_x_t = torch.zeros(1, Km1, T, dtype=torch.bfloat16)
        for j in range(Km1):
            idx_ = valid_len + j
            if idx_ < Km1:
                sel_p_t[0, j, idx_] = 1.0
            else:
                sel_x_t[0, j, idx_ - Km1] = 1.0
        rep = ttnn.ReplicateTensorToMesh(dev)
        sel_p = ttnn.from_torch(sel_p_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=rep, memory_config=_dram)
        sel_x = ttnn.from_torch(sel_x_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=rep, memory_config=_dram)
        cs_t = g.fused_conv_state if g.fused_conv_state is not None else ttnn.zeros(
            [1, Km1, gpf.D], device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=_dram
        )
        ns_x = ttnn.slice(ttnn.matmul(sel_x, qkvzab, memory_config=_dram, dtype=ttnn.bfloat16), [0, 0, 0], [1, Km1, gpf.D], memory_config=_dram)
        ns_p = ttnn.matmul(sel_p, cs_t, memory_config=_dram)
        new_conv = ttnn.add(ns_x, ns_p, memory_config=_dram)
        ttnn.deallocate(sel_p); ttnn.deallocate(sel_x); ttnn.deallocate(ns_x); ttnn.deallocate(ns_p)

    # 3. Fused a, b -> fp32 [1, T, 32] beta & g (zeroed past valid_len when partial -> identity state update!)
    vmask = None
    if is_partial:
        mt = torch.zeros(1, T, 32, dtype=torch.float32)
        mt[:, :valid_len, :] = 1.0
        vmask = ttnn.from_torch(mt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                                mesh_mapper=ttnn.ReplicateTensorToMesh(dev), memory_config=_dram)
    beta, g_dec = ab_bg_f32_call(dev, qkvzab, gpf.dtb_tile, gpf.aneg_tile, T, gpf.a_col, gpf.b_col, valid_mask=vmask)
    if vmask is not None:
        ttnn.deallocate(vmask)

    # 4. 1-program GdnTurboFused (96c NP=2 at HV=32; 80c NP=4 at HV=16 TP=2!)
    o, new_state = gdn_turbo_fused_call(
        dev, q, k, v, g_dec, beta, init_state=g.recurrent_state, o_dtype=o_dt, fid=fid, hk=gpf.Nk, hv=gpf.Nv,
    )
    ttnn.deallocate(q); ttnn.deallocate(k); ttnn.deallocate(v); ttnn.deallocate(beta); ttnn.deallocate(g_dec)

    # 5. 110-core bf16-DST RMSNorm(o) * w * sigmoid(z) -> flat bf8_b gated
    if gpf._w_norm32 is None:
        wt = gpf.mc.host0(w.o_norm_weight).reshape(1, 1, 1, gpf.Dv).expand(1, 1, 32, gpf.Dv).to(torch.bfloat16).contiguous()
        gpf._w_norm32 = gpf.mc.rep(wt)
    gated = gatek_norm2_call(
        dev, o, qkvzab, gpf._w_norm32, gpf.Nv, gpf.Dv, gpf.z_col,
        eps=g.norm_eps, sigmoid=True, out_dtype=ttnn.bfloat8_b, fp32_acc=o_fp32, v2=turbo_v2,
    )
    ttnn.deallocate(o); ttnn.deallocate(qkvzab)

    # 6. Fast 110-core 2D-mcast bf8_b->bf16/bf8_b out_proj
    rs_bf8 = (os.environ.get("PFL_RS_BF8", "0") == "1" and hasattr(dev, "get_num_devices") and dev.get_num_devices() > 1 and T >= 4096)
    out_dt = ttnn.bfloat8_b if rs_bf8 else ttnn.bfloat16
    out = ttnn.matmul(
        gated, w.o_proj_weight,
        program_config=cfg2d_turbo(dev, T, gpf.v_dim, H_, ttnn.bfloat8_b, out_dt, max_bw=16),
        compute_kernel_config=ck_mm,
        memory_config=_dram,
        dtype=out_dt,
    )
    ttnn.deallocate(gated)

    # 7. State updates (preserving exact in-place semantics when _chunk_inplace_state is active)
    if g.recurrent_state is not None and new_state.dtype != g.recurrent_state.dtype:
        new_state = ttnn.typecast(new_state, g.recurrent_state.dtype)
    if getattr(g, "_chunk_inplace_state", False) and g.recurrent_state is not None:
        ttnn.copy(new_state, g.recurrent_state)
        ttnn.deallocate(new_state)
    else:
        g.recurrent_state = new_state
    if getattr(g, "_chunk_inplace_state", False) and g.fused_conv_state is not None:
        ttnn.copy(new_conv, g.fused_conv_state)
        ttnn.deallocate(new_conv)
    else:
        g.fused_conv_state = new_conv

    return ttnn.reshape(out, (1, 1, T, H_)) if is_4d else out
