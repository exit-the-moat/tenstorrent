# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B DFlash2 R=8 deduped bsfp4 MoE verify + on-card router + fused Phase-3 HC inject.

Opt-in levers (ALL default OFF):
  - Q4_DF2_MOE=1    : enables ExpertMMVQ4 + Route8Verify + fast_router_mm_cfg.
  - Q4_DF2_MOE_FS=1 : enables ExpertMMVFSQ4 (110-core K-split P1 + zero-bubble continuous NCRISC P1->P2
                      + bfp8-exact SEP_MUL + 1-pass HiFi2 A@W^T + sum+SwiGLU + Combine+Inject; ~155 us/L @ U=21).
  - Q4_RT9_M8=1     : enables Router9M8Fused (72-core 9x8 single-program M<=8 Router9 + 64-way parallel Top-8
                      + 8-way parallel Merge/Softmax/Sigmoid -> direct L1 ids & wts; ~18 us/L traced).
Components:
  - Route8Verify: 8-core pure RISC-V on-card router (bsfp4/kernels/route8v_dm.cpp):
      integer-key top-8 + exact fp32 softmax + optional 9th-slot shared-expert sigmoid gate -> L1 ids & wts.
      Zero host round-trip, trace-safe.
  - ExpertMMVQ4: 110-core (11x10) fused deduped bsfp4 verify MoE (bsfp4/kernels/emmv_{dm,compute}.cpp):
      * Supports K=8 (routed only) and K=9 (routed + shared expert as e=256 read ONCE for all M=8 rows).
      * Qwen4 optimizations: EMMV_SLIMRT + HW NOC multicast barrier, RMAX=4, WD1=15/WR1=45, WD2=10/WR2=30,
        EMMV_TRID (true D-in-flight DRAM reads), BS_FORCEON, EMMV_FASTSILU, EMMV_HOIST_LUT, EMMV_N1FAST,
        EMMV_FASTFIN, EMMV_N1ZERO, EMMV_N1_INREG (zero cb_gt spill for n==1), EMMV_STAGGER_A, EMMV_FASTCOMB.
      * Optional fused Phase-3 HC inject (EMMV_TAIL_INJ): computes h_out[s,t,:] = h[s,t,:] + injb[s,t,:] * y[t,:]
        (s=0..3, t=0..M-1) directly on the 64 H-tile cores inside vcombine/ccombine, eliminating addcmul.
  - fast_router_mm_cfg: 9-core 1D multicast matmul ProgramConfig for [M, 2048] @ [2048, 288] (router + sh_gate).
"""
import math
import os
from pathlib import Path

import torch
import ttnn

Q4_DF2_MOE = os.environ.get("Q4_DF2_MOE", "0") == "1"
Q4_DF2_MOE_FS = os.environ.get("Q4_DF2_MOE_FS", "0") == "1"
Q4_DF2_MOE_OPT = os.environ.get("Q4_DF2_MOE_OPT", "0") == "1"
Q4_RT9_M8 = os.environ.get("Q4_RT9_M8", "0") == "1"

_KDIR = Path(__file__).resolve().parent.parent / "kernels"
_BT = 4


def fast_router_mm_cfg(n_cols=288, k_dim=2048, m_tiles=1):
    """1D multicast MatmulProgramConfig for [M<=32, K] @ [K, n_cols] (1 N-tile per core across n_cols/32 cores)."""
    nt = n_cols // 32
    kt = k_dim // 32
    in0_bw = 8 if kt % 8 == 0 else (4 if kt % 4 == 0 else 1)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(nt, 1),
        in0_block_w=in0_bw,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=m_tiles,
        out_block_w=1,
        per_core_M=m_tiles,
        per_core_N=1,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )


class Route8Verify:
    """8-core on-card R=8 router (top-8 + exact fp32 softmax + optional shared-expert sigmoid -> L1 ids & wts)."""

    def __init__(self, device, M=8, K=9, E_routed=256):
        self.device = device
        self.M = M
        self.K = K
        self.E_routed = E_routed
        g = device.compute_with_storage_grid_size()
        self._cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(M)]
        self._crs = ttnn.num_cores_to_corerangeset(M, g, True)
        self._c0 = device.worker_core_from_logical_core(self._cores[0])
        self._src = str(_KDIR / "route8v_dm.cpp")

    def alloc_outputs(self):
        ns = self.K * self.M
        npad = ((ns + 31) // 32) * 32
        ids = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, npad]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
        )
        wts = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, ns, 1]), ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
        )
        return ids, wts

    def __call__(self, lg_dev, ids_dev, wts_dev):
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        nt_lg = (self.E_routed // 32) + (1 if self.K > 8 else 0)
        nwt = (self.K * self.M + 31) // 32
        ct = [self.M, self.K, self.E_routed] + acc(lg_dev, ids_dev, wts_dev)
        crta = [lg_dev.buffer_address(), ids_dev.buffer_address(), wts_dev.buffer_address(), self._c0.x, self._c0.y]
        rr = ttnn.RuntimeArgs()
        for i, c in enumerate(self._cores):
            rr[c.x][c.y] = [i]
        cb = lambda idx, pg: ttnn.CBDescriptor(
            total_size=pg,
            core_ranges=self._crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.uint32, page_size=pg)],
        )
        pd = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=self._src,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self._crs,
                    compile_time_args=ct,
                    runtime_args=rr,
                    common_runtime_args=crta,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=self._crs, initial_value=0)],
            cbs=[cb(0, nt_lg * 128), cb(1, self.M * 64), cb(2, (((2 * self.K * self.M + 63) // 64) * 64) + nwt * 4096)],
        )
        return ttnn.generic_op([lg_dev, ids_dev, wts_dev], pd)


class ExpertMMVQ4:
    """Qwen4 R=8 deduped bsfp4 MoE verify op (11x10=110 cores) with K=8/9 (+shared e=256) & optional fused HC inject."""

    def __init__(
        self,
        device,
        M=8,
        K=9,
        E_max=257,
        rect="11x10",
        D=2,
        RB=24,
        RMAX=4,
        WD1=15,
        WR1=45,
        WD2=10,
        WR2=30,
        fidelity="LoFi",
    ):
        self.device = device
        self.M = M
        self.K = K
        self.E_max = E_max
        self.D = D
        self.RB = RB
        self.RMAX = RMAX
        self.WD1, self.WR1 = WD1, WR1
        self.WD2, self.WR2 = WD2, WR2
        self.fid_enum = getattr(ttnn.MathFidelity, fidelity)
        self.w_, self.h_ = (int(v) for v in rect.split("x"))
        self.nc = self.w_ * self.h_
        self._cores = [ttnn.CoreCoord(i % self.w_, i // self.w_) for i in range(self.nc)]
        self._crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.w_ - 1, self.h_ - 1))])
        nocs = [device.worker_core_from_logical_core(c) for c in self._cores]
        xs = [n.x for n in nocs]
        ys = [n.y for n in nocs]
        self._c0x, self._c0y = xs[0], ys[0]
        self._xlo, self._ylo, self._xhi, self._yhi = min(xs), min(ys), max(xs), max(ys)
        self._dm_src = str(_KDIR / "emmv_dm.cpp")
        self._cp_src = str(_KDIR / "emmv_compute.cpp")

    def alloc_scratch(self, I=512, H=2048):
        ns = self.K * self.M
        mid = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, ns, I]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
        )
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, ns, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
        )
        y = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
        )
        return mid, out, y

    def __call__(self, x, w_gu, w_dn, ids_dev, wts_dev, mid, out, y, h_in=None, injb_in=None, h_out=None):
        do_inj = h_in is not None
        assert (not do_inj) or (injb_in is not None and h_out is not None)
        M, K, BT, PK = self.M, self.K, _BT, 2
        NS = K * M
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        phases = [(x, w_gu, mid, True), (mid, w_dn, out, False)]
        blocks = [[w.KT, w.NT, int(act), w.spg, w.goff] + acc(w.codes, w.scales, a, o) for (a, w, o, act) in phases]
        ida = acc(ids_dev)
        P1 = 14 + len(ida)
        P2 = P1 + len(blocks[0])
        PC = P2 + len(blocks[1])
        HT = w_dn.NT
        cblk = [HT] + acc(out, wts_dev, y) + (acc(h_in, injb_in, h_out) if do_inj else [])
        ct = [M, self.D, self.RB, BT, self.nc, self.WD1, self.WR1, PK, self.w_, 1, P1, P2, PC] + ida + blocks[0] + blocks[1] + cblk

        rr, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        crta = [0, K, 1, 0, ids_dev.buffer_address(), self._c0x, self._c0y, self._xlo, self._ylo, self._xhi, self._yhi]
        for (a, w, o, act) in phases:
            crta += [w.codes.buffer_address(), w.scales.buffer_address(), a.buffer_address(), o.buffer_address()]
        crta += [out.buffer_address(), wts_dev.buffer_address(), y.buffer_address()]
        if do_inj:
            crta += [h_in.buffer_address(), injb_in.buffer_address(), h_out.buffer_address()]
        for i, c in enumerate(self._cores):
            rr[c.x][c.y] = [i]
            rc[c.x][c.y] = [M if i < HT else 0]

        defs = [
            ("BS_SILU", "1"),
            ("BS_ROWACT", "1"),
            ("BS_SA2_HOIST", "1"),
            ("BS_MMI1", "1"),
            ("BS_SA2_NOZ", "1"),
            ("BS_SA2_ZA", "1"),
            ("EMMV_WPASS", "1"),
            ("EMMV_PACK", "1"),
            ("EMMV_SLIMRT", "1"),
            ("EMMV_FASTSILU", "1"),
            ("EMMV_HOIST_LUT", "1"),
            ("EMMV_FASTCOMB", "1"),
            ("BS_FORCEON", "1"),
            ("EMMV_N1FAST", "1"),
            ("EMMV_STAGGER_A", "1"),
            ("EMMV_TRID", "1"),
            ("EMMV_FASTFIN", "1"),
            ("EMMV_N1ZERO", "1"),
            ("EMMV_N1_INREG", "1"),
            ("EMMV_K", str(K)),
            ("EMMV_EMAX", str(self.E_max)),
            ("EMMV_RMAX", str(self.RMAX)),
            ("EMMV_WD2", str(self.WD2)),
            ("EMMV_WR2", str(self.WR2)),
        ]
        if do_inj:
            defs.append(("EMMV_TAIL_INJ", "1"))

        kd = lambda src, cta, rt, cr, cfg: ttnn.KernelDescriptor(
            kernel_source=src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self._crs,
            compile_time_args=cta,
            runtime_args=rt,
            common_runtime_args=cr,
            config=cfg,
            defines=defs,
        )

        kts = [w_gu.KT, w_dn.KT]
        nso = [(k + 15) // 16 for k in kts]
        nsub = [2, 1]
        PM = -(-min(M, self.RMAX) // PK)
        dec = math.lcm(*[s * k for s, k in zip(nsub, kts)])
        sbs = math.lcm(*[s * n for s, n in zip(nsub, nso)])
        scs = 2 * math.lcm(*nso)
        id_bytes = ((2 * NS + 63) // 64) * 64
        cb = lambda idx, n, fmt, pg: ttnn.CBDescriptor(
            total_size=pg * n,
            core_ranges=self._crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=pg)],
        )
        cbs = [
            cb(0, BT * self.RB, ttnn.bfloat4_b, 512),
            cb(1, scs, ttnn.DataType.FP8_E4M3, 1024),
            cb(2, PM * max(kts), ttnn.bfloat16, 2048),
            cb(3, 4, ttnn.bfloat16, 2048),
            cb(5, 1, ttnn.uint32, 4096),
            cb(6, 1, ttnn.uint16, id_bytes),
            cb(7, 1, ttnn.uint16, id_bytes),
            cb(16, 4, ttnn.bfloat16, 2048),
            cb(24, dec, ttnn.bfloat16, 2048),
            cb(25, sbs, ttnn.bfloat16, 2048),
            cb(26, 2, ttnn.bfloat16, 2048),
            cb(12, 2, ttnn.bfloat16, 2048),
            cb(13, 2, ttnn.float32, 4096),
            cb(14, 2, ttnn.bfloat16, 2048),
            cb(15, 1, ttnn.float32, 4096 * max(3, -(-NS // 32) + 1)),
            cb(17, 1, ttnn.bfloat16, 2048),
        ]
        if do_inj:
            cbs += [
                cb(19, 4, ttnn.bfloat16, 2048),
                cb(20, 4, ttnn.bfloat16, 2048),
                cb(21, 2, ttnn.bfloat16, 2048),
            ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self._crs, initial_value=0) for i in range(5)]
        io = [ids_dev, x, w_gu.codes, w_gu.scales, mid, mid, w_dn.codes, w_dn.scales, out, wts_dev, y]
        if do_inj:
            io += [h_in, injb_in, h_out]
        pd = ttnn.ProgramDescriptor(
            kernels=[
                kd(self._dm_src, [0] + ct, rr, crta, ttnn.ReaderConfigDescriptor()),
                kd(self._dm_src, [1] + ct, rr, crta, ttnn.WriterConfigDescriptor()),
                kd(
                    self._cp_src,
                    [BT, 1, PK, M, 1, w_gu.KT, 1, w_dn.KT, 1],
                    rc,
                    [],
                    ttnn.ComputeConfigDescriptor(
                        math_fidelity=self.fid_enum, fp32_dest_acc_en=True, math_approx_mode=False
                    ),
                ),
            ],
            semaphores=sems,
            cbs=cbs,
        )
        return ttnn.generic_op(io, pd)


def make_bsfp4_sel(device):
    """Build 16 selector tiles [1,1,32,512] bf16 TILE in L1 for expanding cb_sb -> cb_sx via mmfb(cb_sb, cb_sel)."""
    sel = torch.zeros(16, 32, 32, dtype=torch.bfloat16)
    for k in range(16):
        sel[k, :16, 2 * k] = 1.0
        sel[k, 16:, 2 * k + 1] = 1.0
    t = sel.permute(1, 0, 2).reshape(1, 1, 32, 512).contiguous()
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(device))


def make_bsfp4_sel_bf4(device):
    """Build 16 selector tiles [1,1,32,512] bfloat4_b TILE in L1 (576 B/tile, bit-exact for {0,1}, 3.5x less L1 traffic)."""
    sel = torch.zeros(16, 32, 32, dtype=torch.bfloat16)
    for k in range(16):
        sel[k, :16, 2 * k] = 1.0
        sel[k, 16:, 2 * k + 1] = 1.0
    t = sel.permute(1, 0, 2).reshape(1, 1, 32, 512).contiguous()
    return ttnn.from_torch(t, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(device))


_EP_CFG_N = {}


def make_ep_cfg(device, ep_n=2, card_id=None):
    """Create 64-B per-card EP config tensor: [card_id, has_shared, ep_n, 0, ...].
    - card_id is None: ep_n-device mesh -> sharded [ep_n, 16] uint32 RM (Card 0: [0,1,ep_n], Card c>0: [c,0,ep_n]).
    - card_id in 0..ep_n-1: 1-device simulated test -> [1, 16] uint32 RM.
    """
    assert ep_n in (2, 4), f"ep_n must be 2 or 4, got {ep_n}"
    if card_id is None:
        cfg = torch.zeros(ep_n, 16, dtype=torch.int64)
        for c_ in range(ep_n):
            cfg[c_, 0] = c_
            cfg[c_, 1] = 1 if c_ == 0 else 0
            cfg[c_, 2] = ep_n
        t = ttnn.from_torch(
            cfg.to(torch.uint32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0),
        )
    else:
        cfg = torch.zeros(1, 16, dtype=torch.int64)
        cfg[0, 0] = int(card_id)
        cfg[0, 1] = 1 if int(card_id) == 0 else 0
        cfg[0, 2] = ep_n
        t = ttnn.from_torch(
            cfg.to(torch.uint32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    _EP_CFG_N[id(t)] = int(ep_n)
    return t


def make_ep2_cfg(device, card_id=None):
    return make_ep_cfg(device, ep_n=2, card_id=card_id)


class ExpertMMVFSQ4:
    """Opt-in Q4_DF2_MOE_FS=1: 110-core K-split P1 (KT=32) + continuous NCRISC P1->P2 + bfp8-exact SEP_MUL + 1-pass A@W^T.

    Drop-in API-compatible with ExpertMMVQ4:
      mid, out, y = op.alloc_scratch(I=512, H=2048)
      op(x, w_gu, w_dn, ids_dev, wts_dev, mid, out, y, h_in=..., injb_in=..., h_out=...)
    """

    def __init__(
        self,
        device,
        M=8,
        K=9,
        E_max=257,
        rect="11x10",
        D=6,
        RB=12,
        fidelity="HiFi2",
        sel_dev=None,
        zones=False,
        opt=None,
    ):
        assert 1 <= M <= 8, f"ExpertMMVFSQ4 requires M<=8, got {M}"
        self.device = device
        self.M = M
        self.K = K
        self.E_max = E_max
        self.D = D
        self.RB = RB
        self.fidelity = fidelity
        self.fid_enum = getattr(ttnn.MathFidelity, fidelity)
        self.zones = zones
        self.opt = (os.environ.get("Q4_DF2_MOE_OPT", "0") == "1") if opt is None else bool(opt)
        self.w_, self.h_ = (int(v) for v in rect.split("x"))
        self.nc = self.w_ * self.h_
        self._cores = [ttnn.CoreCoord(i % self.w_, i // self.w_) for i in range(self.nc)]
        self._crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.w_ - 1, self.h_ - 1))])
        nocs = [device.worker_core_from_logical_core(c) for c in self._cores]
        xs = [n.x for n in nocs]
        ys = [n.y for n in nocs]
        self._c0x, self._c0y = xs[0], ys[0]
        self._xlo, self._ylo, self._xhi, self._yhi = min(xs), min(ys), max(xs), max(ys)
        if self.opt:
            self._dm_src = str(_KDIR / "emmv_fsk_opt_dm.cpp")
            self._cp_src = str(_KDIR / "emmv_fsk_opt_compute.cpp")
            print("[LEVER DF2_MOE_OPT active] bfp4_b sel + linked Core-0 x-mcast + O(NS) LUT dedup + tail-R + prezero COMB", flush=True)
        else:
            self._dm_src = str(_KDIR / "emmv_fsk_dm.cpp")
            self._cp_src = str(_KDIR / "emmv_fsk_compute.cpp")
        self._owns_sel = sel_dev is None
        if sel_dev is not None:
            self.sel_dev = sel_dev
        else:
            self.sel_dev = make_bsfp4_sel_bf4(device) if self.opt else make_bsfp4_sel(device)
        self._gu_halves = {}

    def _get_gu_halves(self, I):
        if I not in self._gu_halves:
            ns = self.K * self.M
            n_rows = ((ns + 31) // 32) * 32
            self._gu_halves[I] = tuple(
                ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, n_rows, I]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
                )
                for _ in range(4)
            )
        return self._gu_halves[I]

    def alloc_scratch(self, I=512, H=2048):
        ns = self.K * self.M
        n_rows = ((ns + 31) // 32) * 32
        self._get_gu_halves(I)
        mid = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, n_rows, I]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
        )
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, n_rows, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
        )
        y = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
        )
        return mid, out, y

    def deallocate_internal(self):
        for tup in self._gu_halves.values():
            for t in tup:
                ttnn.deallocate(t)
        self._gu_halves.clear()
        if self._owns_sel and self.sel_dev is not None:
            ttnn.deallocate(self.sel_dev)
            self.sel_dev = None

    def __call__(self, x, w_gu, w_dn, ids_dev, wts_dev, mid, out, y, h_in=None, injb_in=None, h_out=None, ep_cfg=None):
        do_inj = h_in is not None
        do_ep2 = ep_cfg is not None
        assert (not do_inj) or (injb_in is not None and h_out is not None)
        assert (not do_ep2) or self.opt, "ep_cfg requires ExpertMMVFSQ4(opt=True)"
        M, K, BT = self.M, self.K, _BT
        NS = K * M
        I = w_dn.KT * 32
        HT = w_dn.NT
        n_rows = ((NS + 31) // 32) * 32
        nmid = (n_rows // 32) * w_dn.KT
        assert nmid <= self.nc, f"nmid={nmid} > nc={self.nc}"
        mg0, mg1, mu0, mu1 = self._get_gu_halves(I)

        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ta_ids = acc(ids_dev)
        ta_sel = acc(self.sel_dev)
        ta_ep = acc(ep_cfg) if do_ep2 else []
        ta_p1 = [w_gu.KT, w_gu.NT, w_gu.spg, w_gu.goff] + acc(w_gu.codes, w_gu.scales, x, mg0, mg1, mu0, mu1)
        ta_pa = [nmid] + acc(mg0, mg1, mu0, mu1, mid)
        ta_p2 = [w_dn.KT, w_dn.NT, w_dn.spg, w_dn.goff] + acc(w_dn.codes, w_dn.scales, mid, out, out, out, out)
        ta_pc = [HT] + acc(out, wts_dev, y) + (acc(h_in, injb_in, h_out) if do_inj else [])

        P1 = 10 + len(ta_ids) + len(ta_sel) + len(ta_ep)
        PA = P1 + len(ta_p1)
        P2 = PA + len(ta_pa)
        PC = P2 + len(ta_p2)
        ct = [M, self.D, self.RB, BT, self.nc, P1, PA, P2, PC] + ta_ids + ta_sel + ta_ep + ta_p1 + ta_pa + ta_p2 + ta_pc

        crta = [
            ids_dev.buffer_address(), self._c0x, self._c0y, self._xlo, self._ylo, self._xhi, self._yhi,
            self.sel_dev.buffer_address(),
            w_gu.codes.buffer_address(), w_gu.scales.buffer_address(), x.buffer_address(),
            mg0.buffer_address(), mg1.buffer_address(), mu0.buffer_address(), mu1.buffer_address(),
            mg0.buffer_address(), mg1.buffer_address(), mu0.buffer_address(), mu1.buffer_address(), mid.buffer_address(),
            w_dn.codes.buffer_address(), w_dn.scales.buffer_address(), mid.buffer_address(),
            out.buffer_address(), out.buffer_address(), out.buffer_address(), out.buffer_address(),
            out.buffer_address(), wts_dev.buffer_address(), y.buffer_address(),
        ]
        if do_inj:
            crta += [h_in.buffer_address(), injb_in.buffer_address(), h_out.buffer_address()]
        if do_ep2:
            crta += [ep_cfg.buffer_address()]

        rr = ttnn.RuntimeArgs()
        for i, c in enumerate(self._cores):
            rr[c.x][c.y] = [i]

        sel_is_bf4 = self.sel_dev.dtype == ttnn.bfloat4_b
        sel_pg = 576 if sel_is_bf4 else 2048
        sel_dt = ttnn.bfloat4_b if sel_is_bf4 else ttnn.bfloat16
        defs = [("EMMV_K", str(K)), ("EMMV_EMAX", str(self.E_max))]
        if self.opt:
            defs += [("SEL_PAGE", str(sel_pg)), ("USE_XMCAST", "1"), ("SORT_R", "1")]
        if do_inj:
            defs.append(("EMMV_TAIL_INJ", "1"))
        if do_ep2:
            ep_n = int(_EP_CFG_N.get(id(ep_cfg), 2))
            ep_sh = 1 if ep_n == 2 else 2
            defs += [
                ("EMMV_EP2", "1"),
                ("EMMV_EP_N", str(ep_n)),
                ("EMMV_EP_SHIFT", str(ep_sh)),
                ("EMMV_EP_MASK", str(ep_n - 1)),
                ("EMMV_SH_LOC", str(256 // ep_n)),
            ]
        if self.fidelity == "HiFi2":
            defs.append(("FS_HIFI2", "1"))
        if self.zones:
            defs.append(("BS_ZONES", "1"))

        id_bytes = ((2 * NS + 63) // 64) * 64
        cb = lambda idx, n, fmt, pg: ttnn.CBDescriptor(
            total_size=pg * n,
            core_ranges=self._crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=pg)],
        )
        cbs = [
            cb(0, BT * self.RB, ttnn.bfloat4_b, 512),
            cb(1, 16, ttnn.DataType.FP8_E4M3, 1024),
            cb(2, w_gu.KT, ttnn.bfloat16, 2048),
            cb(3, 8, ttnn.bfloat16, 2048),
            cb(5, 2, ttnn.uint32, 4096),
            cb(6, 1, ttnn.uint16, id_bytes + (64 if do_ep2 else 0)),
            cb(7, 1, ttnn.uint16, id_bytes + (64 if do_ep2 else 0)),
            cb(8, 16, sel_dt, sel_pg),
            cb(9, 1, ttnn.bfloat16, 2048),
            cb(10, 1, ttnn.bfloat16, 2048),
            cb(11, 1, ttnn.bfloat16, 2048),
            cb(18, 1, ttnn.bfloat16, 2048),
            cb(22, 1, ttnn.bfloat16, 2048),
            cb(12, 2, ttnn.bfloat16, 2048),
            cb(13, 2, ttnn.float32, 4096),
            cb(14, 2, ttnn.bfloat16, 2048),
            cb(15, 1, ttnn.float32, 4096 * max(3, -(-NS // 32) + 1)),
            cb(16, 4, ttnn.bfloat16, 2048),
            cb(17, 1, ttnn.bfloat16, 2048),
            cb(24, w_gu.KT // 2, ttnn.bfloat8_b, 1088),
            cb(25, 4, ttnn.bfloat16, 2048),
            cb(26, 16, ttnn.bfloat8_b, 1088),
            cb(27, 16, ttnn.bfloat8_b, 1088),
        ]
        if do_inj:
            cbs += [
                cb(19, 4, ttnn.bfloat16, 2048),
                cb(20, 4, ttnn.bfloat16, 2048),
                cb(21, 2, ttnn.bfloat16, 2048),
            ]
        n_sems = 5 if self.opt else 3
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self._crs, initial_value=0) for i in range(n_sems)]
        kd = lambda src, cta, rt, cr, cfg: ttnn.KernelDescriptor(
            kernel_source=src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self._crs,
            compile_time_args=cta,
            runtime_args=rt,
            common_runtime_args=cr,
            config=cfg,
            defines=defs,
        )
        io = [ids_dev, self.sel_dev, x, w_gu.codes, w_gu.scales, mg0, mg1, mu0, mu1, mid, w_dn.codes, w_dn.scales, out, wts_dev, y]
        if do_inj:
            io += [h_in, injb_in, h_out]
        if do_ep2:
            io += [ep_cfg]
        pd = ttnn.ProgramDescriptor(
            kernels=[
                kd(self._dm_src, [0] + ct, rr, crta, ttnn.ReaderConfigDescriptor()),
                kd(self._dm_src, [1] + ct, rr, crta, ttnn.WriterConfigDescriptor()),
                kd(
                    self._cp_src,
                    [w_gu.KT, w_dn.KT, M, nmid, HT],
                    rr,
                    [],
                    ttnn.ComputeConfigDescriptor(
                        math_fidelity=self.fid_enum, fp32_dest_acc_en=True, math_approx_mode=False
                    ),
                ),
            ],
            semaphores=sems,
            cbs=cbs,
        )
        return ttnn.generic_op(io, pd)


def make_verify_moe(device, **kwargs):
    """Factory selecting ExpertMMVFSQ4 when Q4_DF2_MOE_FS=1, else baseline ExpertMMVQ4."""
    if os.environ.get("Q4_DF2_MOE_FS", "0") == "1":
        fs_keys = {k: v for k, v in kwargs.items() if k in ("M", "K", "E_max", "rect", "D", "RB", "fidelity", "sel_dev", "zones")}
        return ExpertMMVFSQ4(device, **fs_keys)
    return ExpertMMVQ4(device, **kwargs)


def pack_w_rt9_m8(w_2048x288):
    """Pack [2048, 288] (KT=64, NT=9) into N-major tile stream [1, 1, 32, 576*32] (shared with M=1 Q4_RT9_FUSE)."""
    assert tuple(w_2048x288.shape) == (2048, 288), w_2048x288.shape
    t = w_2048x288.reshape(64, 32, 9, 32).permute(2, 0, 1, 3).contiguous()
    return t.reshape(576, 32, 32).permute(1, 0, 2).reshape(1, 1, 32, 576 * 32).contiguous()


class Router9M8Fused:
    """Opt-in Q4_RT9_M8=1: 72-core (9x8) single-program M<=8 Router9 + 64-way parallel Top-8 + 8-way parallel Softmax+Sigmoid.

    Outputs directly into L1 ExpertMMVQ4 / ExpertMMVFSQ4 format:
      - ids [1, 1, 1, pad32(9*M)] uint16 ROW_MAJOR L1
      - wts [1, 1, 9*M, 1] float32 TILE L1
    """

    def __init__(self, device, M=8, dtype=None, fid=None, ks=8, k_out=9):
        assert 1 <= M <= 8 and ks == 8 and k_out in (8, 9), (M, ks, k_out)
        self.device = device
        self.M = M
        self.k_out = int(k_out)
        self.dtype = dtype if dtype is not None else (
            ttnn.bfloat8_b if os.environ.get("Q4_RT9_BF8", "1") == "1" else ttnn.bfloat16
        )
        self.wpage = 1088 if self.dtype == ttnn.bfloat8_b else 2048
        if fid is None:
            self.fid = getattr(ttnn.MathFidelity, os.environ.get("Q4_RT9_FID", "HiFi2"))
        elif isinstance(fid, str):
            self.fid = getattr(ttnn.MathFidelity, fid)
        else:
            self.fid = fid
        self.ks = ks
        self.half = 32 // ks
        self.ns = self.k_out * M
        self.id_pad = ((self.ns + 31) // 32) * 32
        self.id_bytes = self.id_pad * 2
        self.nwt = (self.ns + 31) // 32
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(8, ks - 1))])
        self.reds = [device.worker_core_from_logical_core(ttnn.CoreCoord(nt, 0)) for nt in range(9)]
        self.col_y = [device.worker_core_from_logical_core(ttnn.CoreCoord(0, k)).y for k in range(ks)]
        for nt in range(8):
            for k in range(ks):
                wc = device.worker_core_from_logical_core(ttnn.CoreCoord(nt, k))
                assert wc.x == self.reds[nt].x and wc.y == self.col_y[k]
        self._dm_src = str(_KDIR / "rt9m8_dm.cpp")
        self._cp_src = str(_KDIR / "rt9m8_compute.cpp")

    def alloc_outputs(self):
        ids = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, self.id_pad]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
        )
        wts = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.ns, 1]), ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
        )
        return ids, wts

    def __call__(self, xm, w_pk, ids_out=None, wts_out=None):
        if ids_out is None or wts_out is None:
            ids_out, wts_out = self.alloc_outputs()
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ct_base = [self.wpage, self.ks, self.M, self.id_bytes, self.nwt] + acc(xm, w_pk, wts_out, ids_out)
        crta = [xm.buffer_address(), w_pk.buffer_address(), wts_out.buffer_address(), ids_out.buffer_address()]
        for nt in range(8):
            crta += [self.reds[nt].x, self.reds[nt].y]
        crta += self.col_y

        rt_dm = ttnn.RuntimeArgs()
        rt_c = ttnn.RuntimeArgs()
        for nt in range(9):
            rx, ry = self.reds[nt].x, self.reds[nt].y
            for k in range(self.ks):
                rt_dm[nt][k] = [nt, k, rx, ry]
                rt_c[nt][k] = [nt, k]

        a_bf8 = (xm.dtype == ttnn.bfloat8_b)
        dm_defs = [("RT9_K_OUT", str(self.k_out))] if self.k_out != 9 else []
        if a_bf8:
            dm_defs.append(("RT9_A_BF8", "1"))
        kdd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(
            kernel_source=src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=ct,
            runtime_args=rt,
            common_runtime_args=crta,
            defines=dm_defs,
            config=cfg,
        )
        kdc = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(
            kernel_source=src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=ct,
            runtime_args=rt,
            config=cfg,
        )
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, fp32_dest_acc_en=True, math_approx_mode=False)
        kernels = [
            kdd(self._dm_src, [0] + ct_base, rt_dm, ttnn.ReaderConfigDescriptor()),
            kdd(self._dm_src, [1] + ct_base, rt_dm, ttnn.WriterConfigDescriptor()),
            kdc(self._cp_src, [self.ks, self.M], rt_c, ccfg),
        ]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(
            total_size=page * n,
            core_ranges=self.crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)],
        )
        bf = ttnn.bfloat16
        cbs = [
            cb(0, self.half, xm.dtype, 1088 if a_bf8 else 2048),
            cb(1, self.half, xm.dtype, 1088 if a_bf8 else 2048),
            cb(2, self.half, self.dtype, self.wpage),
            cb(3, self.half, self.dtype, self.wpage),
            cb(4, 1, bf, 2048),
            cb(5, self.ks - 1, bf, 2048),
            cb(6, 1, bf, 2048),
            cb(7, 1, bf, 2048),
            cb(8, 1, ttnn.uint16, self.id_bytes),
            cb(9, 1, bf, 2048),
            cb(10, 1, bf, 2048),
            cb(11, 1, bf, 2048),
            cb(12, 1, bf, 2048),
            cb(14, 1, bf, 2048),
            cb(15, 1, bf, 2048),
            cb(16, 1, bf, 2048),
            cb(17, self.nwt, ttnn.float32, 4096),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(4)]
        ttnn.generic_op([xm, w_pk, wts_out, ids_out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return ids_out, wts_out
