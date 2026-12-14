"""Phase 1 Milestone 1: 1-Card 1-Program GDN Layer Megakernel (Q4_MEGA_GDN=1, default OFF).

Collapses all 7 ops of a 1-card Plain B=1 (native bf4_bf8, Q4_QSA_BSFP4=0) Qwen4 GDN laye
(gdn_in -> gdnq5 -> gdn_out -> hc2_inj1 -> rt9 -> emmv_bf -> hc2_inj2) into 1 single Tensix
ProgramDescriptor using deepseek_v3_b1's UnifiedKernelDescriptor + CircularBufferIdManager +
build_cb_reconfig_tensor + NoC/L1 semaphores.
"""
import os
import sys

import ttnn

ENABLED = os.environ.get("Q4_MEGA_GDN", "0") == "1"
FULL_PERSISTENT = os.environ.get("Q4_MEGA_FULL", "0") == "1"
KDIR_MEGA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_mega")

_D3B_ROOT = os.path.join(
    os.environ.get("TT_METAL_HOME", "/home/container_app_user/tt-metal"),
    "models", "demos", "deepseek_v3_b1",
)
if _D3B_ROOT not in sys.path:
    sys.path.insert(0, _D3B_ROOT)

from unified_kernel_descriptor import (
    PerCoreCompileTimeDescriptor,
    PerCorePositionalCTADescriptor,
    PerCoreRuntimeArgsDescriptor,
    UnifiedCompileTimeCoreDescriptor,
    UnifiedKernelDescriptor,
)
from circular_buffer_utils import (
    CircularBufferIdManager,
    build_cb_reconfig_tensor,
)


def _alloc_l1_scratch_arena(dev, full_grid, bytes_per_core=458752):
    """Allocate a single HEIGHT_SHARDED L1 scratch arena (default 448 KB/core) shared across all 7 stages."""
    all_cores = ttnn.corerange_to_cores(full_grid, row_wise=True)
    num_cores = len(all_cores)
    words_per_core = bytes_per_core // 4
    shard_spec = ttnn.ShardSpec(full_grid, (1, words_per_core), ttnn.ShardOrientation.ROW_MAJOR)
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([num_cores, words_per_core]),
        ttnn.uint32,
        ttnn.ROW_MAJOR_LAYOUT,
        dev,
        mem_config,
    )


def _make_stage_cb_metadata(arena_addr, specs, core_ranges):
    """Pack a list of (cb_id, num_pages, page_size) sequentially into arena_addr."""
    meta = {}
    off = 0
    for cb_id, num_pages, page_size in specs:
        total_size = num_pages * page_size
        off = (off + 31) & ~31
        meta[cb_id] = [(arena_addr + off, total_size, num_pages, page_size, core_ranges)]
        off += total_size
    return meta, off


def _addr(t):
    return t.buffer_address() if t is not None else 0


class MegaGDNLayer:
    """1-Card 1-Program Fused GDN Layer (Plain B=1, native bf4_bf8)."""

    def __init__(self, dev, layer_idx=0, gdn_in_kt=64, gdn_in_nt_bank=49, gdn_out_kt=128, gdn_out_nt_bank=8, stage_mask=0x7F, num_layers=1):
        self.dev = dev
        self.layer_idx = layer_idx
        self.gdn_in_kt = gdn_in_kt
        self.gdn_in_nt_bank = gdn_in_nt_bank
        self.gdn_out_kt = gdn_out_kt
        self.gdn_out_nt_bank = gdn_out_nt_bank
        self.stage_mask = int(stage_mask)
        self.num_layers = int(num_layers)

        g = dev.compute_with_storage_grid_size()
        assert g.x >= 11 and g.y >= 10, f"Expected >=11x10 Blackhole grid, got {g.x}x{g.y}"
        self.gx, self.gy = 11, 10
        self.num_cores = self.gx * self.gy

        # Core range sets for each of the 7 stages
        # Optimal 1-hop DRAM-adjacent cores (8 distinct rows, 1 per Blackhole DRAM bank!)
        self.opt_dram_cores = list(dev.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0))
        self.full_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))])
        self.dram_mm_grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.opt_dram_cores])
        self.gdnq5_grid = ttnn.num_cores_to_corerangeset(64, g, True)
        self.hc2_w_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        self.hc2_r_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(8, 1))])
        self.rt9_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(8, 7))])
        self.coord_core = ttnn.CoreCoord(0, 0)

        # Physical NoC coordinates for global barrie
        p_coord = dev.worker_core_from_logical_core(self.coord_core)
        p_tl = dev.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        p_br = dev.worker_core_from_logical_core(ttnn.CoreCoord(10, 9))
        self.coord_noc = (p_coord.x, p_coord.y)
        self.mcast_box = (
            min(p_tl.x, p_br.x), min(p_tl.y, p_br.y),
            max(p_tl.x, p_br.x), max(p_tl.y, p_br.y),
        )

        # Shared L1 scratch arena (only needed if stages use reconfig_cb_interfaces)
        arena_bytes = 4096 if ((self.stage_mask & ~0x07) == 0 or self.stage_mask in (0x08, 0x10, 0x20, 0x30)) else 458752
        self.scratch_arena = _alloc_l1_scratch_arena(dev, self.full_grid, bytes_per_core=arena_bytes)
        arena_addr = self.scratch_arena.buffer_address()

        mm_meta, _ = _make_stage_cb_metadata(
            arena_addr,
            [(0, max(gdn_in_kt, gdn_out_kt), 2048), (1, 8, 1088), (16, 4, 2048)],
            self.dram_mm_grid,
        )
        gdn_meta, _ = _make_stage_cb_metadata(
            arena_addr,
            [
                (0, 1, 2048), (1, 3, 2048), (2, 4, 2048), (3, 2, 2048), (4, 1, 2048), (5, 1, 2048),
                (6, 1, 2048), (7, 1, 2048), (9, 2, 2048), (10, 1, 2048), (12, 1, 2048), (13, 8, 2048),
                (14, 2, 4096), (15, 1, 2048), (16, 2, 2048), (17, 8, 2048), (18, 1, 4096), (19, 10, 2048),
                (20, 2, 4096), (21, 4, 4096), (22, 4, 4096), (23, 4, 4096), (25, 2, 4096), (26, 2, 4096),
                (28, 4, 4096), (30, 1, 4096), (31, 1, 4096), (32, 1, 2048), (33, 1, 2048),
            ],
            self.gdnq5_grid,
        )
        hc2_meta, _ = _make_stage_cb_metadata(
            arena_addr,
            [(0, 4, 2048), (1, 4, 2048), (3, 20, 1088), (4, 16, 1088), (18, 16, 1088), (19, 16, 1088), (24, 4, 2048), (25, 1, 2048)],
            self.hc2_w_grid.merge(self.hc2_r_grid),
        )
        rt9_meta, _ = _make_stage_cb_metadata(
            arena_addr,
            [(0, 8, 2048), (1, 8, 2048), (2, 8, 1088), (3, 8, 1088), (8, 1, 64), (16, 1, 2048)],
            self.rt9_grid,
        )
        emmv_meta, _ = _make_stage_cb_metadata(
            arena_addr,
            [(0, 64, 1088), (1, 64, 576), (2, 64, 1088), (3, 2, 2048), (4, 2, 2048), (5, 4, 1088), (6, 32, 1088), (8, 2, 64), (9, 1, 24576), (16, 2, 2048)],
            self.full_grid,
        )

        self.cb_cfg_mm = build_cb_reconfig_tensor(cb_metadata=mm_meta, full_device_grid=self.full_grid, mesh_device=dev)
        self.cb_cfg_gdn = build_cb_reconfig_tensor(cb_metadata=gdn_meta, full_device_grid=self.full_grid, mesh_device=dev)
        self.cb_cfg_hc2 = build_cb_reconfig_tensor(cb_metadata=hc2_meta, full_device_grid=self.full_grid, mesh_device=dev)
        self.cb_cfg_rt9 = build_cb_reconfig_tensor(cb_metadata=rt9_meta, full_device_grid=self.full_grid, mesh_device=dev)
        self.cb_cfg_emmv = build_cb_reconfig_tensor(cb_metadata=emmv_meta, full_device_grid=self.full_grid, mesh_device=dev)

        # Static disjoint CBs 0..37 for 0x07 (gdn_in + gdnq5 + gdn_out) with ZERO reconfig overhead!
        #   0..33: gdnq5 CBS5 (bf16 + fp32)
        #   34:    DRAM-MM cb_in1 (128p bfp8)
        #   35:    gdn_in  cb_in0 (64p bf16)
        #   36:    gdn_out cb_in0 (128p bf16)
        #   37:    DRAM-MM cb_out (8p bf16)
        t32 = ttnn.TileDescriptor(ttnn.Tile((32, 32)))
        if self.stage_mask == 0x10:
            # Exact static CBs 0..16 for standalone Stage 5 (rt9) bring-up
            rt9_specs = [
                (0, 4, ttnn.bfloat16, 2048), (1, 4, ttnn.bfloat16, 2048),
                (2, 4, ttnn.bfloat8_b, 1088), (3, 4, ttnn.bfloat8_b, 1088),
                (4, 1, ttnn.bfloat16, 2048), (5, 7, ttnn.bfloat16, 2048),
                (6, 1, ttnn.bfloat16, 2048), (7, 1, ttnn.bfloat16, 2048),
                (8, 1, ttnn.uint16, 64), (9, 1, ttnn.bfloat16, 2048),
                (10, 1, ttnn.bfloat16, 2048), (11, 1, ttnn.bfloat16, 2048),
                (12, 1, ttnn.bfloat16, 2048), (14, 1, ttnn.bfloat16, 2048),
                (15, 1, ttnn.bfloat16, 2048), (16, 1, ttnn.bfloat16, 2048),
            ]
            self.dummy_cbs = []
            for cb_id, npages, dt, ps in rt9_specs:
                fmt = ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=dt, page_size=ps)
                desc = ttnn.CBDescriptor()
                desc.total_size = ps * npages
                desc.core_ranges = self.full_grid
                desc.format_descriptors = [fmt]
                self.dummy_cbs.append(desc)
        else:
            fp32_cbs = {14, 18, 20, 21, 22, 23, 25, 26, 28, 30, 31}
            bfp8_cbs = {34}
            mm_pages = {
                0: 1, 1: 3, 2: 4, 3: 2, 4: 1, 5: 1, 6: 1, 7: 1, 9: 2, 10: 1, 12: 1, 13: 8,
                14: 2, 15: 1, 16: 2, 17: 8, 18: 1, 19: 10, 20: 2, 21: 4, 22: 4, 23: 4,
                25: 2, 26: 2, 28: 4, 30: 1, 31: 1, 32: 1, 33: 1,
                34: 128, 35: gdn_in_kt, 36: gdn_out_kt, 37: 8,
            }
            self.dummy_cbs = []
            for cb_id in range(38):
                if cb_id in bfp8_cbs:
                    dt, ps = ttnn.bfloat8_b, 1088
                elif cb_id in fp32_cbs:
                    dt, ps = ttnn.float32, 4096
                else:
                    dt, ps = ttnn.bfloat16, 2048
                npages = mm_pages.get(cb_id, 1)
                fmt = ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=dt, page_size=ps, tile=t32)
                desc = ttnn.CBDescriptor()
                desc.total_size = ps * npages
                desc.core_ranges = self.full_grid
                desc.format_descriptors = [fmt]
                self.dummy_cbs.append(desc)

        # 12 L1 semaphores: 0..7 for emmv_bf, 8..9 for global barrier, 10..11 dedicated to rt9
        self.sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.full_grid, initial_value=0) for i in range(12)]

        # Pre-allocate intermediate L1 activation buffers (all kept in L1 between stages)
        l1 = ttnn.L1_MEMORY_CONFIG
        H = gdn_out_nt_bank * 8 * 32
        self.u_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, gdn_in_nt_bank * 8 * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, l1)
        self.o_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, gdn_out_kt * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, l1)
        self.mo_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, l1)
        self.xm_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, l1)
        self.injm_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 4, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, l1)
        self.h_mid_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 4, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, l1)
        self.val_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 9]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, l1)
        self.idx_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 9]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, dev, l1)
        self.y_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, l1)
        self.x_next_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, l1)
        self.injb_next_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 4, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, l1)
        self.h_out_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 4, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, l1)

    def build_program(
        self,
        x_l1,
        w_in_dram,
        w_out_dram,
        conv_pk=None,
        wpk5_rm=None,
        onw=None,
        rec=None,
        h_in=None,
        injb_in=None,
        w1_grm=None,
        w2_grm=None,
        rt9_w=None,
        w_gu=None,
        w_dn=None,
        w1_gra=None,
        w2_gra=None,
        **kwargs,
    ):
        """Build the single 110-core ProgramDescriptor via UnifiedKernelDescriptor."""
        named_ct = [
            ("stage_mask", self.stage_mask),
            ("num_layers", self.num_layers),
            ("num_cores", self.num_cores),
            ("coord_noc_x", self.coord_noc[0]),
            ("coord_noc_y", self.coord_noc[1]),
            ("mcast_x0", self.mcast_box[0]),
            ("mcast_y0", self.mcast_box[1]),
            ("mcast_x1", self.mcast_box[2]),
            ("mcast_y1", self.mcast_box[3]),
            ("gdn_in_kt", self.gdn_in_kt),
            ("gdn_in_nt_bank", self.gdn_in_nt_bank),
            ("gdn_out_kt", self.gdn_out_kt),
            ("gdn_out_nt_bank", self.gdn_out_nt_bank),
        ]

        common_rt = [
            self.cb_cfg_mm.buffer_address(),
            self.cb_cfg_gdn.buffer_address(),
            self.cb_cfg_hc2.buffer_address(),
            self.cb_cfg_rt9.buffer_address(),
            self.cb_cfg_emmv.buffer_address(),
            _addr(x_l1),
            _addr(w_in_dram),
            _addr(self.u_l1),
            _addr(self.o_l1),
            _addr(w_out_dram),
            _addr(self.mo_l1),
            self.gdn_in_kt,
            self.gdn_in_nt_bank,
            self.gdn_out_kt,
            self.gdn_out_nt_bank,
            _addr(conv_pk),
            _addr(wpk5_rm),
            _addr(onw),
            _addr(rec),
            _addr(h_in),
            _addr(injb_in),
            _addr(w1_grm),
            _addr(w2_grm),
            _addr(self.xm_l1),
            _addr(self.injm_l1),
            _addr(self.h_mid_l1),
            _addr(rt9_w),
            _addr(self.val_l1),
            _addr(self.idx_l1),
            _addr(w_gu),
            _addr(w_dn),
            _addr(self.y_l1),
            _addr(w1_gra),
            _addr(w2_gra),
            _addr(self.x_next_l1),
            _addr(self.injb_next_l1),
            _addr(self.h_out_l1),
            # RT9_CRTA_BASE = 37: [xm, w_pk, val, idx]
            _addr(self.xm_l1),
            _addr(rt9_w),
            _addr(self.val_l1),
            _addr(self.idx_l1),
        ]

        emmv_runner = kwargs.get("emmv_runner", None)
        emmv_rta_map = None
        if emmv_runner is not None and self.stage_mask in (0x20, 0x30):
            ids_t = kwargs.get("ids_t", self.idx_l1)
            wt_t = kwargs.get("wt_t", self.val_l1)
            ids_bytes = int(ids_t.shape[-1]) * 2
            common_rt += [
                _addr(self.xm_l1), _addr(w_gu), _addr(w_dn),
                _addr(ids_t), _addr(wt_t), _addr(emmv_runner.cxy),
                _addr(emmv_runner.mid_w), _addr(self.y_l1), _addr(self.y_l1),
                ids_bytes,
            ] + list(emmv_runner._mbox) + list(emmv_runner._v2_a_crta)
            if isinstance(emmv_runner._rta, list):
                emmv_rta_map = {(cc.x, cc.y): list(a) for cc, a in emmv_runner._rta}
            else:
                emmv_rta_map = {(c.x, c.y): list(emmv_runner._rta[c.x][c.y]) for c in ttnn.corerange_to_cores(self.full_grid, row_wise=True)}

        hc2_cfg = kwargs.get("hc2_cfg", None)
        all_cores = ttnn.corerange_to_cores(self.full_grid, row_wise=True)
        g5_cores = ttnn.corerange_to_cores(self.gdnq5_grid, row_wise=True)
        g5_idx = {(c.x, c.y): i for i, c in enumerate(g5_cores)}
        g5_noc = [self.dev.worker_core_from_logical_core(c) for c in g5_cores]
        rt9_reds = [self.dev.worker_core_from_logical_core(ttnn.CoreCoord(nt, 0)) for nt in range(9)]
        dtb_aneg = kwargs.get("dtb_aneg_packed", None)

        nc_rt, br_rt, tr_rt = [], [], []
        for c in all_cores:
            base = [c.y * self.gx + c.x, c.x, c.y]
            key = (c.x, c.y)
            if self.stage_mask == 0x30 and emmv_rta_map is not None:
                rx, ry = (rt9_reds[c.x].x, rt9_reds[c.x].y) if (c.x < 9 and c.y < 8) else (0, 0)
                er = emmv_rta_map[key]
                nc_rt.append((c, base + [c.x, c.y, rx, ry] + er))
                br_rt.append((c, base + [c.x, c.y, rx, ry] + er))
                tr_rt.append((c, base + [c.x, c.y]))
            elif self.stage_mask == 0x20 and emmv_rta_map is not None:
                er = emmv_rta_map[key]
                nc_rt.append((c, base + er))
                br_rt.append((c, base + er))
                tr_rt.append((c, base))
            elif self.stage_mask == 0x08 and hc2_cfg is not None:
                if key in hc2_cfg["w_rt"]:
                    nc_rt.append((c, base + hc2_cfg["w_rt"][key]))
                    br_rt.append((c, base + hc2_cfg["w_rt"][key]))
                    tr_rt.append((c, base + hc2_cfg["wc_rt"][key]))
                elif key in hc2_cfg["r0_rt"]:
                    nc_rt.append((c, base + hc2_cfg["r0_rt"][key]))
                    br_rt.append((c, base + hc2_cfg["r1_rt"][key]))
                    tr_rt.append((c, base + hc2_cfg["rc_rt"][key]))
                else:
                    nc_rt.append((c, base))
                    br_rt.append((c, base))
                    tr_rt.append((c, base))
            elif self.stage_mask == 0x10 and c.x < 9 and c.y < 8:
                rx, ry = rt9_reds[c.x].x, rt9_reds[c.x].y
                nc_rt.append((c, base + [c.x, c.y, rx, ry]))
                br_rt.append((c, base + [c.x, c.y, rx, ry]))
                tr_rt.append((c, base + [c.x, c.y]))
            elif key in g5_idx:
                gi = g5_idx[key]
                hv, ci = (gi // 2) % 32, gi % 2
                peer = g5_noc[hv * 2 + (1 - ci)]
                da_val = int(dtb_aneg[hv]) if dtb_aneg is not None else 0
                nc_rt.append((c, base + [gi, hv, ci, _addr(self.u_l1), _addr(conv_pk), _addr(wpk5_rm), _addr(onw)]))
                br_rt.append((c, base + [hv, ci, _addr(rec), _addr(self.o_l1), _addr(self.u_l1), da_val, peer.x, peer.y]))
                tr_rt.append((c, base + [ci * 2]))
            else:
                nc_rt.append((c, base))
                br_rt.append((c, base))
                tr_rt.append((c, base))
        rt_desc = PerCoreRuntimeArgsDescriptor(
            ncrisc_args=nc_rt,
            brisc_args=br_rt,
            trisc_args=tr_rt,
        )

        mf = ttnn.MathFidelity.LoFi if os.environ.get("Q4_MEGA_LOFI", "0") == "1" else ttnn.MathFidelity.HiFi2
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=mf,
            fp32_dest_acc_en=True,
            math_approx_mode=False,
        )
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[31] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = utd

        full_all = os.environ.get("Q4_MEGA_FULL_ALL", "0") == "1"
        use_g5 = full_all or os.environ.get("Q4_MEGA_FULL_GDNQ5", "0") == "1"
        use_hc2 = full_all or os.environ.get("Q4_MEGA_FULL_HC2", "0") == "1"
        use_rt9 = full_all or os.environ.get("Q4_MEGA_FULL_RT9", "0") == "1"
        use_emmv = full_all or os.environ.get("Q4_MEGA_FULL_EMMV", "0") == "1"

        defines = []
        if os.environ.get("Q4_MEGA_NO_RECONFIG", "0") == "1" or (self.stage_mask & ~0x07) == 0 or self.stage_mask in (0x08, 0x10, 0x20, 0x30):
            defines.append(("MEGA_NO_RECONFIG", "1"))
        nc_cta, br_cta, tr_cta = [], [], []
        pos_cta_desc = None
        def _acc_args(*ts):
            out = []
            for t in ts:
                out += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            return out

        if use_g5:
            defines.append(("MEGA_USE_FULL_GDNQ5", "1"))
            t_cpk = conv_pk if conv_pk is not None else w_in_dram
            t_wpk = wpk5_rm if wpk5_rm is not None else w_in_dram
            t_onw = onw if onw is not None else w_in_dram
            t_rec = rec if rec is not None else w_in_dram
            nc_cta = [16, 32, 256, 2] + _acc_args(self.u_l1, t_cpk, t_wpk, t_onw)
            br_cta = [32, 2, 1, 384, 385, 0] + _acc_args(t_rec, self.o_l1, self.u_l1)
            tr_cta = [0x3DB504F3, 0x358637BD, 0x3F800000, 0x3C000000, 0x3727C5AC, 0x41A00000, 2]
        elif use_hc2:
            defines.append(("MEGA_USE_FULL_HC2", "1"))
            if hc2_cfg is not None:
                pos_cta_desc = hc2_cfg["pos_cta_desc"]
            else:
                t_d, t_l = w_in_dram, self.u_l1
                acc9 = _acc_args(t_l, t_d, t_d, t_d, t_l, t_l, t_l, t_l, t_l)
                nc_cta = [0, 1, 1, 1] + acc9
                br_cta = [1, 1, 1, 1] + acc9
                tr_cta = [1, 1, 0x3B000000, 0x3727C5AC, 1]
        elif use_rt9 and use_emmv:
            defines.extend([("MEGA_USE_FULL_RT9", "1"), ("MEGA_USE_FULL_EMMV", "1"), ("RT9_CB_OFF", "17")])
            t_w = rt9_w if rt9_w is not None else w_in_dram
            acc4 = _acc_args(self.xm_l1, t_w, self.val_l1, self.idx_l1)
            r9_nc = [0, 1088, self.coord_noc[0], self.coord_noc[1], 8] + acc4
            r9_br = [1, 1088, self.coord_noc[0], self.coord_noc[1], 8] + acc4
            r9_tr = [8]
            defines.extend([("EMMV_DM_CTA_BASE", str(len(r9_nc))), ("EMMV_CP_CTA_BASE", str(len(r9_tr)))])
            ids_t = kwargs.get("ids_t", self.idx_l1)
            wt_t = kwargs.get("wt_t", self.val_l1)
            acc9 = _acc_args(self.xm_l1, w_gu, w_dn, ids_t, wt_t, emmv_runner.cxy, emmv_runner.mid_w, self.y_l1, self.y_l1)
            base_cta = [1, int(emmv_runner.k), emmv_runner.ep_n, 1088, 4, 0, 0, emmv_runner.nc, emmv_runner.a_fol, int(emmv_runner.mid_bf8), 2]
            nc_cta = r9_nc + [0] + base_cta + acc9
            br_cta = r9_br + [1] + base_cta + acc9
            tr_cta = r9_tr + [0]
        elif use_rt9:
            defines.append(("MEGA_USE_FULL_RT9", "1"))
            t_w = rt9_w if rt9_w is not None else w_in_dram
            acc4 = _acc_args(self.xm_l1, t_w, self.val_l1, self.idx_l1)
            nc_cta = [0, 1088, self.coord_noc[0], self.coord_noc[1], 8] + acc4
            br_cta = [1, 1088, self.coord_noc[0], self.coord_noc[1], 8] + acc4
            tr_cta = [8]
        elif use_emmv:
            defines.append(("MEGA_USE_FULL_EMMV", "1"))
            if emmv_runner is not None:
                ids_t = kwargs.get("ids_t", self.idx_l1)
                wt_t = kwargs.get("wt_t", self.val_l1)
                acc9 = _acc_args(self.xm_l1, w_gu, w_dn, ids_t, wt_t, emmv_runner.cxy, emmv_runner.mid_w, self.y_l1, self.y_l1)
                base_cta = [1, int(emmv_runner.k), emmv_runner.ep_n, 1088, 4, 0, 0, emmv_runner.nc, emmv_runner.a_fol, int(emmv_runner.mid_bf8), 2]
                nc_cta = [0] + base_cta + acc9
                br_cta = [1] + base_cta + acc9
                tr_cta = [0]
            else:
                t_d, t_l = w_in_dram, self.xm_l1
                acc9 = _acc_args(t_l, t_d, t_d, self.idx_l1, self.val_l1, t_d, t_d, t_l, self.y_l1)
                nc_cta = [0, 1, 8, 1, 1088, 4352, 0, 0, 110, 10, 0, 2] + acc9
                br_cta = [1, 1, 8, 1, 1088, 4352, 0, 0, 110, 10, 0, 2] + acc9
                tr_cta = [0]

        ukd = UnifiedKernelDescriptor(
            kernel_source=os.path.join(KDIR_MEGA, "mega_gdn_kernel.cpp"),
            core_ranges=self.full_grid,
            ncrisc_compile_time_args=nc_cta,
            brisc_compile_time_args=br_cta,
            trisc_compile_time_args=tr_cta,
            ncrisc_named_compile_time_args=named_ct,
            brisc_named_compile_time_args=named_ct,
            trisc_named_compile_time_args=named_ct,
            ncrisc_common_runtime_args=common_rt,
            brisc_common_runtime_args=common_rt,
            trisc_common_runtime_args=common_rt,
            trisc_compute_config=ccfg,
            defines=defines,
            unified_compile_time_core_descriptors=[
                UnifiedCompileTimeCoreDescriptor("is_dram_mm_core", self.dram_mm_grid, 1, 0),
                UnifiedCompileTimeCoreDescriptor("is_gdnq5_core", self.gdnq5_grid, 1, 0),
                UnifiedCompileTimeCoreDescriptor("is_hc2_w_core", self.hc2_w_grid, 1, 0),
                UnifiedCompileTimeCoreDescriptor("is_hc2_r_core", self.hc2_r_grid, 1, 0),
                UnifiedCompileTimeCoreDescriptor("is_rt9_core", self.rt9_grid, 1, 0),
                UnifiedCompileTimeCoreDescriptor("is_emmv_core", self.full_grid, 1, 0),
                UnifiedCompileTimeCoreDescriptor("is_coord_core", self.coord_core, 1, 0),
            ],
            per_core_compile_time_descriptors=[
                PerCoreCompileTimeDescriptor("dram_bank_id", [(c, b) for b, c in enumerate(self.opt_dram_cores)], 0),
            ],
            per_core_positional_cta_descriptor=pos_cta_desc,
            per_core_runtime_args_descriptor=rt_desc,
        )
        if emmv_runner is not None and self.stage_mask == 0x30:
            rt9_off_specs = [
                (17 + 0, 4, ttnn.bfloat16, 2048), (17 + 1, 4, ttnn.bfloat16, 2048),
                (17 + 2, 4, ttnn.bfloat8_b, 1088), (17 + 3, 4, ttnn.bfloat8_b, 1088),
                (17 + 4, 1, ttnn.bfloat16, 2048), (17 + 5, 7, ttnn.bfloat16, 2048),
                (17 + 6, 1, ttnn.bfloat16, 2048), (17 + 7, 1, ttnn.bfloat16, 2048),
                (17 + 8, 1, ttnn.uint16, 64), (17 + 9, 1, ttnn.bfloat16, 2048),
                (17 + 10, 1, ttnn.bfloat16, 2048), (17 + 11, 1, ttnn.bfloat16, 2048),
                (17 + 12, 1, ttnn.bfloat16, 2048), (17 + 14, 1, ttnn.bfloat16, 2048),
                (17 + 15, 1, ttnn.bfloat16, 2048), (17 + 16, 1, ttnn.bfloat16, 2048),
            ]
            rt9_cbs = [
                ttnn.CBDescriptor(total_size=ps * npages, core_ranges=self.full_grid, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=dt, page_size=ps)])
                for cb_id, npages, dt, ps in rt9_off_specs
            ]
            cbs_use = list(emmv_runner._make_cbs(0, 0, 2, 1)) + rt9_cbs
        elif emmv_runner is not None and self.stage_mask == 0x20:
            cbs_use = emmv_runner._make_cbs(0, 0, 2, 1)
        elif hc2_cfg is not None and self.stage_mask == 0x08:
            cbs_use = hc2_cfg["cbs"]
        else:
            cbs_use = self.dummy_cbs
        res = ukd.get_kernel_descriptors()
        return ttnn.ProgramDescriptor(kernels=res.kernels, semaphores=self.sems, cbs=cbs_use)

    def __call__(self, x_l1, w_in_dram, w_out_dram, io_tensors=None, **kwargs):
        """Execute the fused GDN layer as 1 single Tensix program."""
        prog = self.build_program(x_l1, w_in_dram, w_out_dram, **kwargs)
        tensors = [x_l1, w_in_dram, w_out_dram, self.u_l1, self.o_l1, self.mo_l1]
        if io_tensors:
            tensors.extend(io_tensors)
        ttnn.generic_op(tensors, prog)
        return self.u_l1, self.o_l1, self.mo_l1
