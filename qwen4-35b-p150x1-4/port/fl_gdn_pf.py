"""Phase-3 GDN prefill fast path (opt-in: PFL_GDN_FAST=1, default OFF).

Eliminates all 5 slow non-tile reshapes, 2x repeat_interleave, unfused 4-tap conv1d,
separate qkv/z/ab projections, and head-concat/gate glue by combining:
  1. Single fused qkvzab [H, 12352] 2D-mcast HiFi2/LoFi matmul (Q|K|V|Z|A|B).
  2. Validated Blackhole FIR-T kernel (firt_reader/firt_compute/firk_writer): reads QKV
     in-place from TILE qkvzab, computes bit-identical 4-tap causal conv + SiLU + carry state,
     and outputs flat TILE q [1,T,2048], k [1,T,2048], v [1,T,4096].
  3. Direct flat_qkv=True + output_head_major=True call to ttnn.transformer.chunk_gated_delta_rule
     (in-kernel head split, 2x GVA repeat, and L2-norm; outputs head-major o [32,T,128]).
  4. Direct rms_norm on [32,T,128] + validated gatek kernel (reads n head-major and z in-place
     from qkvzab -> writes flat gated [1,T,4096] bf16 TILE directly for out_proj).
  5. 2D-mcast HiFi2/LoFi out_proj [1,T,4096] @ [4096,2048].
"""
import os
import struct
import time
import torch
import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_gdn_pf")
_ONE = 0x3F800000

_CFG2D_CACHE = {}
_CK_CACHE = {}
_FUSED_CONST_CACHE = {}
_GRID_CACHE = {}
_PLAN_CACHE = {}
_RCFG = ttnn.ReaderConfigDescriptor()
_WCFG = ttnn.WriterConfigDescriptor()

PFL_GDN_SEG = os.environ.get("PFL_GDN_SEG", "0") == "1"
GDN_SEG = {}


def _grid(dev):
    key = id(dev)
    if key not in _GRID_CACHE:
        g = dev.compute_with_storage_grid_size()
        cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        _GRID_CACHE[key] = (cores, crs)
    return _GRID_CACHE[key]


def cfg2d(dev, M, K, N, max_bw=8):
    key = (id(dev), M, K, N, max_bw)
    if key in _CFG2D_CACHE:
        return _CFG2D_CACHE[key]
    g = dev.compute_with_storage_grid_size()
    gx, gy = g.x, g.y
    mt, kt, nt = M // 32, K // 32, N // 32
    pcm = (mt + gy - 1) // gy
    pcn = (nt + gx - 1) // gx
    obh, obw = pcm, pcn
    if obh * obw > 220:
        best = None
        for g in range(min(gy, mt), 0, -1):
            p = (mt + g - 1) // g
            hs = [d for d in range(1, p + 1) if p % d == 0 and d * pcn <= 220]
            if hs and max(hs) >= 4:
                best = (g, p, max(hs))
                break
        if best is not None:
            gy, pcm, obh = best
        else:
            obh = max(d for d in range(1, pcm + 1) if pcm % d == 0 and d * pcn <= 220) if any(pcm % d == 0 and d * pcn <= 220 for d in range(1, pcm + 1)) else 1
            if obh * obw > 220:
                obw = max(d for d in range(1, pcn + 1) if pcn % d == 0 and obh * d <= 220)
    sh, sw = 1, 1
    for h_ in (4, 2, 1):
        if obh % h_ == 0:
            for w_ in (4, 2, 1):
                if obw % w_ == 0 and h_ * w_ <= 4:
                    sh, sw = h_, w_
                    break
            break
    bw = min(max_bw, kt)
    while bw > 1 and (kt % bw or (2 * bw * (obh + obw) + 2 * obh * obw) * 2048 > 1150000):
        bw -= 1
    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
        in0_block_w=bw, out_subblock_h=sh, out_subblock_w=sw,
        out_block_h=obh, out_block_w=obw, per_core_M=pcm, per_core_N=pcn,
        transpose_mcast=False, fused_activation=None,
    )
    _CFG2D_CACHE[key] = pc
    return pc


def ck_pf(dev, fid_name=None):
    fid_name = fid_name or os.environ.get("PFL_GDN_FID", "LoFi")
    key = (id(dev), fid_name)
    if key not in _CK_CACHE:
        fid = getattr(ttnn.MathFidelity, fid_name)
        _CK_CACHE[key] = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=fid, math_approx_mode=False,
            fp32_dest_acc_en=False, packer_l1_acc=True,
        )
    return _CK_CACHE[key]


def _fused_const(dev):
    key = id(dev)
    if key not in _FUSED_CONST_CACHE:
        from models.demos.blackhole.qwen36.tt.gdn.fused_chunk import _FUSED_CHUNK_SIZE, build_fused_const_tiles
        _FUSED_CONST_CACHE[key] = build_fused_const_tiles(dev, _FUSED_CHUNK_SIZE)
    return _FUSED_CONST_CACHE[key]


def fir_t_call(mesh, taps_tile, qkvzab, carry_rm, T, D, split, W=8):
    """Run firt_reader + firt_compute + firk_writer on TILE qkvzab [1, T, >=D] -> ((q, k, v), st_rm)."""
    NT = D // 32
    NR = T // 32
    NU = NR * (NT // W)
    KT = split // 32
    NQ = -(-int(qkvzab.shape[-1]) // 32)
    assert NT % W == 0 and split % (32 * W) == 0 and T % 32 == 0, (NT, split, W, T)

    def alloc(w):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, T, w]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )

    outs = [alloc(split), alloc(split), alloc(D - 2 * split)]
    st = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 3, D]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    pk = ("firt", id(mesh), NU, NR, W)
    plan = _PLAN_CACHE.get(pk)
    if plan is None:
        cores, crs = _grid(mesh)
        per, rem = divmod(NU, len(cores))
        rta = ttnn.RuntimeArgs()
        u = 0
        for i, c in enumerate(cores):
            n = per + (1 if i < rem else 0)
            rta[c.x][c.y] = [u, u + n, NR]
            u += n
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False)
        cbs = []
        def cb(i, nbytes, page=2048):
            cbs.append(ttnn.CBDescriptor(
                total_size=nbytes, core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=page)],
            ))
        for k in range(4):
            cb(k, W * 2048)
            cb(4 + k, W * 2048)
        cb(8, 4 * W * 2048)
        cb(9, 3 * W * 64, 3 * W * 64)
        cb(10, 2 * W * 2048)
        cb(11, 2 * W * 2048)
        cb(16, 2 * W * 2048)
        plan = (crs, rta, cbs, cc)
        _PLAN_CACHE[pk] = plan
    crs, rta, cbs, cc = plan
    acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]

    def kd(src, ct, cr, cfg):
        return ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, src),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rta, common_runtime_args=cr, config=cfg,
        )

    cr_r = [qkvzab.buffer_address(), carry_rm.buffer_address(), taps_tile.buffer_address(), st.buffer_address()]
    cr_w = [outs[0].buffer_address(), outs[1].buffer_address(), outs[2].buffer_address()]
    kernels = [
        kd("firt_reader.cpp", [W, NT, D * 2, NQ] + acc(qkvzab, carry_rm, taps_tile, st), cr_r, _RCFG),
        kd("firk_writer.cpp", [W, NT, KT] + acc(*outs), cr_w, _WCFG),
        kd("firt_compute.cpp", [W, _ONE, 0], [], cc),
    ]
    ttnn.generic_op([qkvzab, carry_rm, taps_tile, st] + outs, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return tuple(outs), st


def gatek_call(mesh, n, qkvzab, Nv, Dv, z_col, out_bf16=True, sigmoid=True):
    """Run gatek: gated[r, c] = n[h, r, d] * (sigmoid|silu)(z[r, c]) -> [1, T, Nv*Dv] TILE."""
    T = int(n.shape[-2])
    NR, DT, NC = T // 32, Dv // 32, Nv * Dv // 32
    NQ = -(-int(qkvzab.shape[-1]) // 32)
    assert z_col % 32 == 0 and T % 32 == 0 and Dv % 32 == 0 and z_col + Nv * Dv <= int(qkvzab.shape[-1])
    n_dt = n.dtype
    tbn = 4096 if n_dt == ttnn.float32 else 2048
    o_dt = ttnn.bfloat16 if out_bf16 else ttnn.float32
    tbo = 2048 if out_bf16 else 4096

    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, Nv * Dv]), o_dt, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    pk = ("gatek", id(mesh), NR, NC, n_dt, o_dt)
    plan = _PLAN_CACHE.get(pk)
    if plan is None:
        cores, crs = _grid(mesh)
        total = NR * NC
        per, rem = divmod(total, len(cores))
        rr, rc, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        t = 0
        for i, c in enumerate(cores):
            k = per + (1 if i < rem else 0)
            rr[c.x][c.y] = [t, t + k, NR]
            rc[c.x][c.y] = [k]
            rw[c.x][c.y] = [t, t + k]
            t += k
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[0] = utd[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        cbs = [
            ttnn.CBDescriptor(total_size=8 * ps, core_ranges=crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=ps)])
            for i, dt, ps in ((0, n_dt, tbn), (1, ttnn.bfloat16, 2048), (16, o_dt, tbo))
        ]
        plan = (crs, rr, rc, rw, cbs, cc)
        _PLAN_CACHE[pk] = plan
    crs, rr, rc, rw, cbs, cc = plan
    acc = lambda *ts: [a for x in ts for a in ttnn.TensorAccessorArgs(x).get_compile_time_args()]
    dfs = [("GATEK_SIGMOID", "1")] if sigmoid else []

    def kd(src, ct, rt, cr, cfg, defines=()):
        return ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, src),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt, common_runtime_args=cr, config=cfg, defines=list(defines),
        )

    kernels = [
        kd("gatek_reader.cpp", [NC, DT, NQ, z_col // 32, tbn] + acc(n, qkvzab), rr, [n.buffer_address(), qkvzab.buffer_address()], _RCFG),
        kd("gatek_writer.cpp", [tbo] + acc(out), rw, [out.buffer_address()], _WCFG),
        kd("gatek_compute.cpp", [], rc, [], cc, defines=dfs),
    ]
    ttnn.generic_op([n, qkvzab, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


def ab_bg_call(mesh, qkvzab, dtb_tile, aneg_tile, T, a_col, b_col):
    """Fused in-place a, b -> beta=sigmoid(b), g=A_neg*softplus(a+dt_bias) -> ([1,T,32], [1,T,32]) TILE bf16."""
    NR = T // 32
    NQ = -(-int(qkvzab.shape[-1]) // 32)
    assert a_col % 32 == 0 and b_col % 32 == 0 and T % 32 == 0
    beta = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    gout = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    pk = ("ab_bg", id(mesh), NR)
    plan = _PLAN_CACHE.get(pk)
    if plan is None:
        cores, crs = _grid(mesh)
        per, rem = divmod(NR, len(cores))
        rrw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        r = 0
        for i, c in enumerate(cores):
            n = per + (1 if i < rem else 0)
            rrw[c.x][c.y] = [r, r + n]
            rc[c.x][c.y] = [n]
            r += n
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False)
        cbs = [
            ttnn.CBDescriptor(total_size=nt * 2048, core_ranges=crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)])
            for i, nt in ((0, 2), (1, 2), (2, 1), (3, 1), (4, 1), (16, 2), (17, 2))
        ]
        plan = (crs, rrw, rc, cbs, cc)
        _PLAN_CACHE[pk] = plan
    crs, rrw, rc, cbs, cc = plan
    acc = lambda *ts: [a for x in ts for a in ttnn.TensorAccessorArgs(x).get_compile_time_args()]

    def kd(src, ct, rt, cr, cfg):
        return ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, src),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt, common_runtime_args=cr, config=cfg,
        )

    cr_r = [qkvzab.buffer_address(), dtb_tile.buffer_address(), aneg_tile.buffer_address()]
    cr_w = [beta.buffer_address(), gout.buffer_address()]
    kernels = [
        kd("ab_bg_reader.cpp", [NQ, a_col // 32, b_col // 32] + acc(qkvzab, dtb_tile, aneg_tile), rrw, cr_r, _RCFG),
        kd("ab_bg_writer.cpp", acc(beta, gout), rrw, cr_w, _WCFG),
        kd("ab_bg_compute.cpp", [], rc, [], cc),
    ]
    ttnn.generic_op([qkvzab, dtb_tile, aneg_tile, beta, gout], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return beta, gout


def _f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def gatek_norm_call(mesh, o, qkvzab, w32, Nv, Dv, z_col, eps=1e-6, sigmoid=True):
    """Fused 110-core RMSNorm(o) * w * (sigmoid|silu)(z) + head-concat -> [1, T, Nv*Dv] bf16 TILE."""
    T = int(o.shape[-2])
    NR, DT = T // 32, Dv // 32
    NQ = -(-int(qkvzab.shape[-1]) // 32)
    o_dt = o.dtype
    tbo = 4096 if o_dt == ttnn.float32 else 2048
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, Nv * Dv]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    pk = ("gatek_norm", id(mesh), NR, Nv, DT, o_dt)
    plan = _PLAN_CACHE.get(pk)
    if plan is None:
        cores, crs = _grid(mesh)
        NU = NR * Nv
        per, rem = divmod(NU, len(cores))
        rr, rc, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        u = 0
        for i, c in enumerate(cores):
            k = per + (1 if i < rem else 0)
            rr[c.x][c.y] = [u, u + k, NR]
            rc[c.x][c.y] = [k]
            rw[c.x][c.y] = [u, u + k]
            u += k
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        cbs = [
            ttnn.CBDescriptor(total_size=n * ps, core_ranges=crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=ps)])
            for i, n, dt, ps in (
                (0, 8, o_dt, tbo), (1, 8, ttnn.bfloat16, 2048),
                (2, DT, ttnn.bfloat16, 2048), (3, 1, ttnn.bfloat16, 2048),
                (4, DT, ttnn.bfloat16, 2048), (5, 1, ttnn.bfloat16, 2048),
                (6, DT, ttnn.bfloat16, 2048), (7, DT, ttnn.bfloat16, 2048),
                (16, 8, ttnn.bfloat16, 2048),
            )
        ]
        plan = (crs, rr, rc, rw, cbs, cc)
        _PLAN_CACHE[pk] = plan
    crs, rr, rc, rw, cbs, cc = plan
    acc = lambda *ts: [a for x in ts for a in ttnn.TensorAccessorArgs(x).get_compile_time_args()]
    dfs = [("GATEK_SIGMOID", "1")] if sigmoid else []
    def kd(src, ct, rt, cr, cfg, defines=()):
        return ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, src),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt, common_runtime_args=cr, config=cfg, defines=list(defines),
        )
    kernels = [
        kd("gatek_norm_reader.cpp", [Nv, DT, NQ, z_col // 32, tbo] + acc(o, qkvzab, w32), rr, [o.buffer_address(), qkvzab.buffer_address(), w32.buffer_address()], _RCFG),
        kd("gatek_norm_writer.cpp", [DT, 2048] + acc(out), rw, [out.buffer_address()], _WCFG),
        kd("gatek_norm_compute.cpp", [DT, _f32_bits(1.0 / Dv), _f32_bits(eps)], rc, [], cc, defines=dfs),
    ]
    ttnn.generic_op([o, qkvzab, w32, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


class GdnPrefillFast:
    def __init__(self, mc, g, w_qkvzab, taps_tile, dtb_tile, aneg_tile):
        self.mc = mc
        self.dev = mc.mesh
        self.g = g
        self.w_qkvzab = w_qkvzab
        self.taps_tile = taps_tile
        self.dtb_tile = dtb_tile
        self.aneg_tile = aneg_tile
        self.Nk = g.num_heads
        self.Dk = g.head_k_dim
        self.Nv = g.num_v_heads
        self.Dv = g.head_v_dim
        self.qk_dim = self.Nk * self.Dk
        self.v_dim = self.Nv * self.Dv
        self.D = 2 * self.qk_dim + self.v_dim
        self.z_col = self.D
        self.a_col = self.D + self.v_dim
        self.b_col = self.a_col + max(32, self.Nv)  # 32-col tile aligned (32 for both ND=1 Nv=32 & ND=2 Nv=16)
        self.W_fir = int(os.environ.get("PFL_GDN_FIR_W", "8"))
        self.out_bf16 = os.environ.get("PFL_GDN_GATE_BF16", "1") == "1"
        self.fuse_norm = os.environ.get("PFL_GDN_FUSE_NORM", "0") == "1"
        self.turbo = (
            os.environ.get("PFL_GDN_TURBO", "0") == "1"
            and self.Dk == 128 and self.Dv == 128
            and ((self.Nk == 16 and self.Nv == 32) or (self.Nk == 8 and self.Nv == 16))
        )
        self._w_norm32 = None

    def _seg(self, name, t0):
        if not PFL_GDN_SEG:
            return t0
        ttnn.synchronize_device(self.dev)
        t1 = time.perf_counter()
        GDN_SEG.setdefault(name, []).append((t1 - t0) * 1e3)
        return t1

    def __call__(self, x, valid_len=None):
        """x: [1, 1, T, H] or [1, T, H] bf16 TILE -> [1, 1, T, H] bf16 TILE."""
        if self.turbo and int(x.shape[-2]) % 32 == 0:
            from fl_gdn_turbo import gdn_turbo_forward
            return gdn_turbo_forward(self, x, valid_len=valid_len)
        from models.demos.blackhole.qwen36.tt.gdn.fused_chunk import chunk_gated_delta_rule_fused_adapter
        dev = self.dev
        g = self.g
        w = g.weights
        _dram = ttnn.DRAM_MEMORY_CONFIG
        is_4d = len(x.shape) == 4
        T = int(x.shape[-2])
        H_ = int(x.shape[-1])
        x3 = ttnn.reshape(x, (1, T, H_)) if is_4d else x

        if PFL_GDN_SEG:
            ttnn.synchronize_device(dev)
        t0 = time.perf_counter()

        # 1. Single fused QKV+Z+A+B projection (2D-mcast HiFi2/LoFi)
        ck = ck_pf(dev)
        N_all = int(self.w_qkvzab.shape[-1])
        qkvzab = ttnn.matmul(
            x3, self.w_qkvzab,
            program_config=cfg2d(dev, T, H_, N_all, max_bw=4),
            compute_kernel_config=ck,
            memory_config=_dram,
        )
        t0 = self._seg("in_proj", t0)

        # 2. Fused 4-tap causal conv1d + SiLU + Q/K/V split straight from TILE qkvzab
        if g.fused_conv_state is not None:
            pad_rm = ttnn.to_layout(g.fused_conv_state, ttnn.ROW_MAJOR_LAYOUT, memory_config=_dram)
        else:
            pad_rm = ttnn.zeros([1, 3, self.D], device=dev, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=_dram)
        (q, k, v), st_rm = fir_t_call(dev, self.taps_tile, qkvzab, pad_rm, T, self.D, self.qk_dim, W=self.W_fir)
        ttnn.deallocate(pad_rm)

        is_partial = valid_len is not None and valid_len < T
        if not is_partial:
            new_conv = ttnn.to_layout(st_rm, ttnn.TILE_LAYOUT, memory_config=_dram)
            ttnn.deallocate(st_rm)
        else:
            ttnn.deallocate(st_rm)
            Km1 = 3
            sel_p_t = torch.zeros(1, Km1, Km1, dtype=torch.bfloat16)
            sel_x_t = torch.zeros(1, Km1, T, dtype=torch.bfloat16)
            for j in range(Km1):
                idx_ = valid_len + j
                if idx_ < Km1:
                    sel_p_t[0, j, idx_] = 1.0
                else:
                    sel_x_t[0, j, idx_ - Km1] = 1.0
            sel_p = ttnn.from_torch(sel_p_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(dev), memory_config=_dram)
            sel_x = ttnn.from_torch(sel_x_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(dev), memory_config=_dram)
            cs_t = g.fused_conv_state if g.fused_conv_state is not None else ttnn.zeros(
                [1, Km1, self.D], device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=_dram)
            ns_x = ttnn.slice(ttnn.matmul(sel_x, qkvzab, memory_config=_dram), [0, 0, 0], [1, Km1, self.D], memory_config=_dram)
            ns_p = ttnn.matmul(sel_p, cs_t, memory_config=_dram)
            new_conv = ttnn.add(ns_x, ns_p, memory_config=_dram)
            ttnn.deallocate(sel_p); ttnn.deallocate(sel_x); ttnn.deallocate(ns_x); ttnn.deallocate(ns_p)
        t0 = self._seg("firt", t0)

        # 3. Fused in-place a, b -> beta, g kernel (replaces 6 TTNN ops: slice x2 + sigmoid + add + softplus + mul)
        if self.Nv == 32:
            beta, g_decay = ab_bg_call(dev, qkvzab, self.dtb_tile, self.aneg_tile, T, self.a_col, self.b_col)
        else:
            a = ttnn.slice(qkvzab, [0, 0, self.a_col], [1, T, self.a_col + self.Nv], memory_config=_dram)
            b = ttnn.slice(qkvzab, [0, 0, self.b_col], [1, T, self.b_col + self.Nv], memory_config=_dram)
            beta = ttnn.sigmoid(b, memory_config=_dram)
            g_decay = ttnn.multiply(w.A_neg, ttnn.softplus(ttnn.add(a, w.dt_bias, memory_config=_dram), memory_config=_dram), memory_config=_dram)
            ttnn.deallocate(a); ttnn.deallocate(b)
        t0 = self._seg("beta_g", t0)

        # 4. Fused chunk GDN recurrence (flat_qkv=True: in-kernel head-split + 2x GVA repeat + L2-norm;
        #    output_head_major=True: outputs o [Nv, T, Dv] directly in TILE!)
        o, new_state = chunk_gated_delta_rule_fused_adapter(
            q, k, v, beta, g_decay,
            chunk_size=32,
            initial_state=g.recurrent_state,
            device=dev,
            valid_len=valid_len if is_partial else None,
            qkv_head_dims=(self.Nk, self.Dk, self.Nv, self.Dv),
            const_tiles=_fused_const(dev),
            return_o_bh=True,
        )
        ttnn.deallocate(q); ttnn.deallocate(k); ttnn.deallocate(v); ttnn.deallocate(beta); ttnn.deallocate(g_decay)
        t0 = self._seg("chunk_gdn", t0)

        # 5. RMSNorm + output gate + head concat (fused 1-pass kernel when PFL_GDN_FUSE_NORM=1!)
        if self.fuse_norm and self.Dv == 128:
            if self._w_norm32 is None:
                wt = self.mc.host0(w.o_norm_weight).reshape(1, 1, 1, self.Dv).expand(1, 1, 32, self.Dv).to(torch.bfloat16).contiguous()
                self._w_norm32 = self.mc.rep(wt)
            gated = gatek_norm_call(dev, o, qkvzab, self._w_norm32, self.Nv, self.Dv, self.z_col, eps=g.norm_eps)
            ttnn.deallocate(o); ttnn.deallocate(qkvzab)
            t0 = self._seg("gatek", t0)
        else:
            o4 = ttnn.reshape(o, (1, self.Nv, T, self.Dv))
            n = ttnn.rms_norm(o4, weight=w.o_norm_weight, epsilon=g.norm_eps, memory_config=_dram)
            ttnn.deallocate(o)
            t0 = self._seg("rms_norm", t0)

            gated = gatek_call(dev, n, qkvzab, self.Nv, self.Dv, self.z_col, out_bf16=self.out_bf16)
            ttnn.deallocate(n); ttnn.deallocate(qkvzab)
            t0 = self._seg("gatek", t0)

        # 6. Fast 2D-mcast out_proj
        out = ttnn.matmul(
            gated, w.o_proj_weight,
            program_config=cfg2d(dev, T, self.v_dim, H_, max_bw=4),
            compute_kernel_config=ck,
            memory_config=_dram,
        )
        ttnn.deallocate(gated)
        t0 = self._seg("out_proj", t0)

        # 7. State updates (in-place when _chunk_inplace_state is active)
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
        self._seg("state_upd", t0)

        return ttnn.reshape(out, (1, 1, T, H_)) if is_4d else out


def build_gdn_pf(mc, g, sd, la, cdir=None, shard_idx=None, nd_override=None):
    """Build GdnPrefillFast for ND=1 or ND=2 (TP head-sharded) GDN layer.
    When ND=2, shards qkv/z/a/b/conv/dt_bias/A_log identically to build_gdn_tp (padding a/b/dtb/aneg 16->32
    for tile alignment -> per-card w_qkvzab shape [2048, 6208]).
    Optional shard_idx (0 or 1) + nd_override=2 allows 1-card standalone TP=2 shard parity testing!
    """
    dev = mc.mesh
    import flash_cfg as C_
    nd = nd_override if nd_override is not None else int(C_.ND)

    def _make_part(c):
        if nd == 1:
            qkv = sd[la + "in_proj_qkv.weight"].T
            z = sd[la + "in_proj_z.weight"].T
            a = sd[la + "in_proj_a.weight"].T
            b = sd[la + "in_proj_b.weight"].T
            w_all = torch.cat([qkv, z, a, b], dim=1).contiguous()
            conv_c = sd[la + "conv1d.weight"]  # [D, 1, 4]
            dtb_v = sd[la + "dt_bias"].float()
            aneg_v = -torch.exp(sd[la + "A_log"].float())
        else:
            QK = C_.GDN_KH // nd * C_.GDN_DK
            V = C_.GDN_VH // nd * C_.GDN_DV
            QKT = C_.GDN_KH * C_.GDN_DK
            vh = C_.GDN_VH // nd
            R_c = torch.cat([
                torch.arange(c * QK, (c + 1) * QK),
                torch.arange(QKT + c * QK, QKT + (c + 1) * QK),
                torch.arange(2 * QKT + c * V, 2 * QKT + (c + 1) * V),
            ])
            qkv = sd[la + "in_proj_qkv.weight"][R_c].T
            z = sd[la + "in_proj_z.weight"][c * V : (c + 1) * V].T
            a_raw = sd[la + "in_proj_a.weight"][c * vh : (c + 1) * vh].T
            b_raw = sd[la + "in_proj_b.weight"][c * vh : (c + 1) * vh].T
            pad_ab = max(0, 32 - vh)
            if pad_ab > 0:
                a = torch.nn.functional.pad(a_raw, (0, pad_ab))
                b = torch.nn.functional.pad(b_raw, (0, pad_ab))
            else:
                a, b = a_raw, b_raw
            w_all = torch.cat([qkv, z, a, b], dim=1).contiguous()  # [2048, 6208] at ND=2
            conv_c = sd[la + "conv1d.weight"][R_c]
            dtb_v = sd[la + "dt_bias"][c * vh : (c + 1) * vh].float()
            aneg_v = -torch.exp(sd[la + "A_log"][c * vh : (c + 1) * vh].float())
            if pad_ab > 0:
                dtb_v = torch.nn.functional.pad(dtb_v, (0, pad_ab))
                aneg_v = torch.nn.functional.pad(aneg_v, (0, pad_ab))

        D_c = int(conv_c.shape[0])
        rows = [conv_c[:, 0, k].to(torch.bfloat16).reshape(1, D_c).expand(32, D_c) for k in range(4)]
        taps_t = torch.cat(rows, dim=0).reshape(1, 1, 4 * 32, D_c).contiguous()
        dtb_t = dtb_v.reshape(1, -1).expand(32, -1).to(torch.bfloat16).reshape(1, 32, -1).contiguous()
        aneg_t = aneg_v.reshape(1, -1).expand(32, -1).to(torch.bfloat16).reshape(1, 32, -1).contiguous()
        return w_all, taps_t, dtb_t, aneg_t

    if nd == 1 or shard_idx is not None:
        c = 0 if shard_idx is None else shard_idx
        w_all, taps_t, dtb_t, aneg_t = _make_part(c)
        rep = ttnn.ReplicateTensorToMesh(dev)
        w_qkvzab = ttnn.as_tensor(
            w_all, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
            cache_file_name=str(cdir / "gdn.pf_qkvzab") if cdir is not None else None,
        )
        taps_tile = ttnn.as_tensor(
            taps_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
            cache_file_name=str(cdir / "gdn.pf_taps") if cdir is not None else None,
        )
        dtb_tile = ttnn.from_torch(dtb_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                   mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        aneg_tile = ttnn.from_torch(aneg_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                    mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    else:
        parts = [_make_part(c) for c in range(nd)]
        w_qkvzab = mc.shard([p[0] for p in parts], dtype=ttnn.bfloat8_b,
                            cache=(cdir / "gdn.pf_qkvzab") if cdir is not None else None)
        taps_tile = mc.shard([p[1] for p in parts], dtype=ttnn.bfloat16,
                             cache=(cdir / "gdn.pf_taps") if cdir is not None else None)
        dtb_tile = mc.shard([p[2] for p in parts], dtype=ttnn.bfloat16)
        aneg_tile = mc.shard([p[3] for p in parts], dtype=ttnn.bfloat16)
    return GdnPrefillFast(mc, g, w_qkvzab, taps_tile, dtb_tile, aneg_tile)
