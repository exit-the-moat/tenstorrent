# PFL_EMB_FUSE: 110-core Dual-NOC fused embedding gather + hardware tilize + HC=4 stream broadcast.
# Replaces ttnn.embedding + ttnn.tilize + ttnn.repeat (7.52 ms -> ~0.35 ms = -7.1 ms!).
import os
from pathlib import Path
import ttnn

_KDIR = Path(__file__).resolve().parent / "bsfp4" / "prefill"
_PLAN = {}


def _get_plan(dev, ht, blk):
    key = (id(dev), ht, blk)
    p = _PLAN.get(key)
    if p is not None:
        return p
    g = dev.compute_with_storage_grid_size()
    gx, gy = g.x, g.y
    nc = gx * gy
    cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(nc)]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    crs_la = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx // 2 - 1, gy - 1))])
    crs_lb = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(gx // 2, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    ra, rb, rf = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rf[c.x][c.y] = [i]
        if c.x < gx // 2:
            ra[c.x][c.y] = [i]
        else:
            rb[c.x][c.y] = [i]
    dm_r0_n0 = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)
    dm_r0_n1 = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1)
    dm_r1_n1 = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)
    dm_r1_n0 = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)
    cbs = [
        ttnn.CBDescriptor(total_size=2 * blk * 2048, core_ranges=crs,
                          format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.bfloat16, 2048)]),
        ttnn.CBDescriptor(total_size=128, core_ranges=crs,
                          format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.uint32, 128)]),
        ttnn.CBDescriptor(total_size=2 * blk * 2048, core_ranges=crs,
                          format_descriptors=[ttnn.CBFormatDescriptor(16, ttnn.bfloat16, 2048)]),
    ]
    cc = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False, math_approx_mode=False
    )
    p = (nc, crs, crs_la, crs_lb, ra, rb, rf, dm_r0_n0, dm_r0_n1, dm_r1_n1, dm_r1_n0, cbs, cc)
    _PLAN[key] = p
    return p


def embed_hc4_tile(emb_dev, ids_d, c_loc, hc=4, h_dim=2048):
    """Fused emb_dev[ids_d] -> tilize -> broadcast HC streams [1, hc, c_loc, h_dim] bf16 TILE."""
    dev = emb_dev.device()
    mt = c_loc // 32
    ht = h_dim // 32
    blk = 16 if (ht % 16 == 0) else 8
    nc, crs, crs_la, crs_lb, ra, rb, rf, dm_r0_n0, dm_r0_n1, dm_r1_n1, dm_r1_n0, cbs, cc = _get_plan(dev, ht, blk)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, hc, c_loc, h_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    acc = [v for t in (emb_dev, ids_d, out) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    ct0 = [0, ht, blk, hc, nc] + acc
    ct1 = [1, ht, blk, hc, nc] + acc
    crta = [emb_dev.buffer_address(), ids_d.buffer_address(), out.buffer_address(), mt]
    dm_src = str(_KDIR / "embed_hc4_dm.cpp")
    cp_src = str(_KDIR / "embed_hc4_compute.cpp")
    mk = lambda c_, ct_, r_, cfg_: ttnn.KernelDescriptor(
        kernel_source=dm_src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=c_, compile_time_args=ct_, runtime_args=r_, common_runtime_args=crta, config=cfg_,
    )
    cp = ttnn.KernelDescriptor(
        kernel_source=cp_src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs, compile_time_args=[ht, blk, nc], runtime_args=rf, common_runtime_args=[mt], config=cc,
    )
    pd = ttnn.ProgramDescriptor(
        kernels=[mk(crs_la, ct0, ra, dm_r0_n0), mk(crs_lb, ct0, rb, dm_r0_n1),
                 mk(crs_la, ct1, ra, dm_r1_n1), mk(crs_lb, ct1, rb, dm_r1_n0), cp],
        semaphores=[],
        cbs=cbs,
    )
    ttnn.generic_op([emb_dev, ids_d, out], pd)
    return out
