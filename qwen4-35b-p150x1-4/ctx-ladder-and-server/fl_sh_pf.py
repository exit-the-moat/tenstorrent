# PFL_SH_FAST: 110-core fused shared-expert prefill ops (sh_swiglu_pf + sh_gate_pf / sh_gate_add_pf).
# Prebuilds static per-core RuntimeArgs + CBDescriptors ONCE; updates only common_runtime_args per call!
import os
from pathlib import Path
import ttnn
import mmcfg

_KDIR = Path(__file__).resolve().parent / "kernels_sh_pf"
_TB = 2048
_GRID_CACHE = {}
_CK_CACHE = {}
_SWIGLU_PLAN = {}
_GATE_PLAN = {}


def _grid_cores(dev):
    k = id(dev)
    if k not in _GRID_CACHE:
        g = dev.compute_with_storage_grid_size()
        gx, gy = g.x, g.y
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        cores = [ttnn.CoreCoord(x, y) for y in range(gy) for x in range(gx)]
        _GRID_CACHE[k] = (cr, cores)
    return _GRID_CACHE[k]


def _split_work(total, ncores):
    base, rem = divmod(total, ncores)
    out = []
    cur = 0
    for i in range(ncores):
        n = base + (1 if i < rem else 0)
        out.append((cur, cur + n))
        cur += n
    return out


def _sh_ck(dev):
    fid_name = os.environ.get("PFL_SH_FID", os.environ.get("PFL_MM2D_FID", "HiFi2"))
    key = (id(dev), fid_name)
    if key not in _CK_CACHE:
        fid = getattr(ttnn.MathFidelity, fid_name)
        _CK_CACHE[key] = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=fid, math_approx_mode=False,
            fp32_dest_acc_en=False, packer_l1_acc=True,
        )
    return _CK_CACHE[key]


def sh_swiglu_pf(y, h=512, out_bf8=False):
    """Fused silu(y[..., :h]) * y[..., h:2*h] -> [1, 1, C, h] TILE bf16/bf8_b on 110 cores."""
    dev = y.device()
    C = int(y.shape[-2])
    NY = int(y.shape[-1])
    MT, NT_H, NT_Y = C // 32, h // 32, NY // 32
    o_dt, o_pg = (ttnn.bfloat8_b, 1088) if out_bf8 else (ttnn.bfloat16, _TB)

    a = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, C, h]), o_dt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )

    pk = (id(dev), C, h, NY, out_bf8)
    plan = _SWIGLU_PLAN.get(pk)
    if plan is None:
        cr, cores = _grid_cores(dev)
        ranges = _split_work(MT * NT_H, len(cores))
        rta_rw = ttnn.RuntimeArgs()
        rta_c = ttnn.RuntimeArgs()
        for c, (s, e) in zip(cores, ranges):
            rta_rw[c.x][c.y] = [s, e]
            rta_c[c.x][c.y] = [e - s]
        cbs = [
            ttnn.CBDescriptor(16 * _TB, cr, [ttnn.CBFormatDescriptor(0, ttnn.bfloat16, _TB)]),
            ttnn.CBDescriptor(16 * _TB, cr, [ttnn.CBFormatDescriptor(1, ttnn.bfloat16, _TB)]),
            ttnn.CBDescriptor(16 * o_pg, cr, [ttnn.CBFormatDescriptor(16, o_dt, o_pg)]),
        ]
        ct_r = [NT_H, NT_Y, *ttnn.TensorAccessorArgs(y).get_compile_time_args()]
        ct_w = [*ttnn.TensorAccessorArgs(a).get_compile_time_args()]
        cfg_r = ttnn.ReaderConfigDescriptor()
        cfg_c = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, dst_full_sync_en=False,
        )
        if out_bf8:
            cfg_c.bfp8_pack_precise = True
        cfg_w = ttnn.WriterConfigDescriptor()
        kd_c = ttnn.KernelDescriptor(
            kernel_source=str(_KDIR / "sh_swiglu_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cr, compile_time_args=[], runtime_args=rta_c, config=cfg_c,
        )
        w_src = "sh_swiglu_writer_bf8.cpp" if out_bf8 else "sh_swiglu_writer.cpp"
        plan = (cr, rta_rw, cbs, ct_r, ct_w, cfg_r, kd_c, cfg_w,
                str(_KDIR / "sh_swiglu_reader.cpp"), str(_KDIR / w_src))
        _SWIGLU_PLAN[pk] = plan

    cr, rta_rw, cbs, ct_r, ct_w, cfg_r, kd_c, cfg_w, src_r, src_w = plan
    kd_r = ttnn.KernelDescriptor(
        kernel_source=src_r, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cr, compile_time_args=ct_r, runtime_args=rta_rw,
        common_runtime_args=[y.buffer_address()], config=cfg_r,
    )
    kd_w = ttnn.KernelDescriptor(
        kernel_source=src_w, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cr, compile_time_args=ct_w, runtime_args=rta_rw,
        common_runtime_args=[a.buffer_address()], config=cfg_w,
    )
    prog = ttnn.ProgramDescriptor(kernels=[kd_r, kd_c, kd_w], semaphores=[], cbs=cbs)
    return ttnn.generic_op([y, a], prog)


def sh_gate_pf(o, y, ex=None, h=512):
    """Fused o * sigmoid(y[..., 2*h:2*h+1]) [+ ex] -> [1, 1, C, H] TILE bf16 on 110 cores."""
    if o.dtype != ttnn.bfloat16:
        o = ttnn.typecast(o, ttnn.bfloat16)
    dev = o.device()
    C = int(o.shape[-2])
    H = int(o.shape[-1])
    NY = int(y.shape[-1])
    MT, NT, NT_Y = C // 32, H // 32, NY // 32
    GATE_COL = (2 * h) // 32
    HAS_ADD = 1 if ex is not None else 0
    ex_t = ex if ex is not None else o

    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, C, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )

    pk = (id(dev), C, H, NY, h, HAS_ADD)
    plan = _GATE_PLAN.get(pk)
    if plan is None:
        cr, cores = _grid_cores(dev)
        ranges = _split_work(MT * 2, len(cores))
        rta = ttnn.RuntimeArgs()
        for c, (s, e) in zip(cores, ranges):
            rta[c.x][c.y] = [s, e]
        cbs = [
            ttnn.CBDescriptor(2 * _TB, cr, [ttnn.CBFormatDescriptor(0, ttnn.bfloat16, _TB)]),
            ttnn.CBDescriptor(16 * _TB, cr, [ttnn.CBFormatDescriptor(1, ttnn.bfloat16, _TB)]),
            ttnn.CBDescriptor(2 * _TB, cr, [ttnn.CBFormatDescriptor(3, ttnn.bfloat16, _TB)]),
            ttnn.CBDescriptor(16 * _TB, cr, [ttnn.CBFormatDescriptor(16, ttnn.bfloat16, _TB)]),
        ]
        if HAS_ADD:
            cbs.append(ttnn.CBDescriptor(16 * _TB, cr, [ttnn.CBFormatDescriptor(2, ttnn.bfloat16, _TB)]))
            cbs.append(ttnn.CBDescriptor(16 * _TB, cr, [ttnn.CBFormatDescriptor(4, ttnn.bfloat16, _TB)]))
        ct_r = [
            NT, NT_Y, GATE_COL, HAS_ADD,
            *ttnn.TensorAccessorArgs(o).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(y).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(ex_t).get_compile_time_args(),
        ]
        ct_w = [NT, *ttnn.TensorAccessorArgs(out).get_compile_time_args()]
        cfg_r = ttnn.ReaderConfigDescriptor()
        cfg_c = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=False, dst_full_sync_en=False,
        )
        cfg_w = ttnn.WriterConfigDescriptor()
        kd_c = ttnn.KernelDescriptor(
            kernel_source=str(_KDIR / "sh_gate_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cr, compile_time_args=[NT, HAS_ADD], runtime_args=rta, config=cfg_c,
        )
        plan = (cr, rta, cbs, ct_r, ct_w, cfg_r, kd_c, cfg_w,
                str(_KDIR / "sh_gate_reader.cpp"), str(_KDIR / "sh_gate_writer.cpp"))
        _GATE_PLAN[pk] = plan

    cr, rta, cbs, ct_r, ct_w, cfg_r, kd_c, cfg_w, src_r, src_w = plan
    kd_r = ttnn.KernelDescriptor(
        kernel_source=src_r, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cr, compile_time_args=ct_r, runtime_args=rta,
        common_runtime_args=[o.buffer_address(), y.buffer_address(), ex_t.buffer_address()], config=cfg_r,
    )
    kd_w = ttnn.KernelDescriptor(
        kernel_source=src_w, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cr, compile_time_args=ct_w, runtime_args=rta,
        common_runtime_args=[out.buffer_address()], config=cfg_w,
    )
    prog = ttnn.ProgramDescriptor(kernels=[kd_r, kd_c, kd_w], semaphores=[], cbs=cbs)
    io = [o, y, ex_t, out] if HAS_ADD else [o, y, out]
    return ttnn.generic_op(io, prog)


def sh_pre_gate(sh_mod, x):
    """Run gate|up|sg 2D-mcast -> sh_swiglu_pf -> down 2D-mcast; returns (o, y)."""
    dev = x.device()
    M, K = int(x.shape[-2]), int(x.shape[-1])
    Ny = int(sh_mod.f.shape[-1])
    h = sh_mod.h
    ck = _sh_ck(dev)
    if os.environ.get("PFL_SH_V2", "0") == "1" and M >= 1024:
        from fl_gdn_turbo import cfg2d_turbo
        pc_f = cfg2d_turbo(dev, M, K, Ny, x.dtype, ttnn.bfloat16, max_bw=16)
        y = ttnn.matmul(x, sh_mod.f, program_config=pc_f, compute_kernel_config=ck, dtype=ttnn.bfloat16)
        a = sh_swiglu_pf(y, h=h, out_bf8=True)
        o_bf8 = (os.environ.get("PFL_SH_O_BF8", "0") == "1" and os.environ.get("PFL_MOE_SHFUSE", "0") == "1" and M >= 4096)
        o_dt = ttnn.bfloat8_b if o_bf8 else ttnn.bfloat16
        pc_d = cfg2d_turbo(dev, M, h, K, ttnn.bfloat8_b, o_dt, max_bw=min(16, h // 32))
        o = ttnn.matmul(a, sh_mod.d, program_config=pc_d, compute_kernel_config=ck, dtype=o_dt)
        ttnn.deallocate(a)
        return o, y
    y = ttnn.matmul(x, sh_mod.f, program_config=mmcfg.cfg2d(dev, M, K, Ny), compute_kernel_config=ck)
    a = sh_swiglu_pf(y, h=h)
    o = ttnn.matmul(a, sh_mod.d, program_config=mmcfg.cfg2d(dev, M, h, K), compute_kernel_config=ck)
    return o, y


def sh_from_y(sh_mod, y):
    """Run sh_swiglu_pf + down 2D-mcast from precomputed gate|up|sg (or fused sh_f|router) y; returns (o, y)."""
    dev = y.device()
    M = int(y.shape[-2])
    K = int(sh_mod.d.shape[-1])
    h = sh_mod.h
    ck = _sh_ck(dev)
    from fl_gdn_turbo import cfg2d_turbo
    a = sh_swiglu_pf(y, h=h, out_bf8=True)
    o_bf8 = (os.environ.get("PFL_SH_O_BF8", "0") == "1" and os.environ.get("PFL_MOE_SHFUSE", "0") == "1" and M >= 4096)
    o_dt = ttnn.bfloat8_b if o_bf8 else ttnn.bfloat16
    pc_d = cfg2d_turbo(dev, M, h, K, ttnn.bfloat8_b, o_dt, max_bw=min(16, h // 32))
    o = ttnn.matmul(a, sh_mod.d, program_config=pc_d, compute_kernel_config=ck, dtype=o_dt)
    ttnn.deallocate(a)
    return o, y


def sh_forward(sh_mod, x, ex=None):
    """Full fast shared expert prefill (+ optional fused routed-expert add)."""
    o, y = sh_pre_gate(sh_mod, x)
    return sh_gate_pf(o, y, ex=ex, h=sh_mod.h)
