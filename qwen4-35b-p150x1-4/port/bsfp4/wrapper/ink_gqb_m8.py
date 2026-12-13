"""110-core dense M<=8 bsfp4 GEMM wrapper (opt-in via Q4_DF2_GQB_M8=1, default OFF).
Reuses GqbLin's already-resident bsfp4 BsW weights (ZERO extra DRAM!) to replace ipds_bf8 (66.5 us -> 62.0 us)
and write directly to 110-bank L1 interleaved output (accelerating gdnq6c 54.5 -> 47.2 us/L!).
"""
import os
from pathlib import Path
import ttnn
import fl_bsfp4
import ink_emmv_q4 as emq

_KDIR = Path(os.path.dirname(os.path.abspath(__file__))).parent / "kernels"
TILE, L1 = ttnn.TILE_LAYOUT, ttnn.L1_MEMORY_CONFIG


class GqbM8:
    """110-core dense M<=8 bsfp4 GEMM: x [1,1,M,K] bf16 L1 -> [1,1,M,N] bf16 L1 (reusing BsW)."""

    def __init__(self, device, M=8, D=6, RB=12, sel_dev=None):
        assert 1 <= M <= 8, f"GqbM8 requires 1 <= M <= 8, got {M}"
        self.dev = device
        self.M, self.D, self.RB = M, D, RB
        g = device.compute_with_storage_grid_size()
        self.nc = g.x * g.y
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        self.sel = sel_dev if sel_dev is not None else emq.make_bsfp4_sel_bf4(device)
        cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(self.nc)]
        nocs = [device.worker_core_from_logical_core(c) for c in cores]
        xs, ys = [n.x for n in nocs], [n.y for n in nocs]
        self.geom = [xs[0], ys[0], min(xs), min(ys), max(xs), max(ys)]
        self.rt = ttnn.RuntimeArgs()
        for i in range(self.nc):
            self.rt[i % g.x][i // g.x] = [i]

    def __call__(self, x_l1, bsw, out=None, nt_act=None):
        KT = bsw.KT
        BT = fl_bsfp4.B.BT
        NSO = KT // 16
        nt_use = bsw.NT if nt_act is None else nt_act
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, bsw.N]), ttnn.bfloat16, TILE, self.dev, L1)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        ct_dm = [self.M, self.D, self.RB, BT, self.nc, KT, nt_use, bsw.spg, bsw.goff] + acc(
            bsw.codes, bsw.scales, self.sel, x_l1, out
        )
        crta = [
            bsw.codes.buffer_address(), bsw.scales.buffer_address(), self.sel.buffer_address(),
            x_l1.buffer_address(), out.buffer_address(),
        ] + self.geom
        kd = lambda src, ct, cfg, common=None: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=str(_KDIR / src),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=ct, runtime_args=self.rt,
            common_runtime_args=common or [], config=cfg,
        )
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        kernels = [
            kd("gqb_m8_dm.cpp", [0] + ct_dm, ttnn.ReaderConfigDescriptor(), crta),
            kd("gqb_m8_dm.cpp", [1] + ct_dm, ttnn.WriterConfigDescriptor(), crta),
            kd("gqb_m8_compute.cpp", [KT, nt_use, self.nc], ccfg),
        ]
        cb = lambda i, n, fmt, pg: ttnn.CBDescriptor(  # noqa: E731
            total_size=pg * n, core_ranges=self.crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=pg)],
        )
        cbs = [
            cb(0, BT * self.RB, ttnn.bfloat4_b, 512),
            cb(1, 3 * NSO, ttnn.DataType.FP8_E4M3, 1024),
            cb(2, KT, ttnn.bfloat16, 2048),
            cb(3, 4, ttnn.bfloat16, 2048),
            cb(8, 16, ttnn.bfloat4_b, 576),
            cb(16, max(4, (nt_use + self.nc - 1) // self.nc), ttnn.bfloat16, 2048),
            cb(24, KT, ttnn.bfloat8_b, 1088),
            cb(25, NSO, ttnn.bfloat8_b, 1088),
            cb(26, 16, ttnn.bfloat8_b, 1088),
            cb(27, 16, ttnn.bfloat8_b, 1088),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(2)]
        ttnn.generic_op(
            [bsw.codes, bsw.scales, self.sel, x_l1, out],
            ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs),
        )
        return out
