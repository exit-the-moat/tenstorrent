# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# bsfp4/wrapper/emmv_bf.py: Single-Copy Native BF4/BF8 ExpertMMV v5 (M=1..32, K=8/9, EP=1/2/4).
# Directly consumes PfgMoE's native packed DRAM weight buffers (w_gu bfloat4_b 4608B/pg, w_dn bfloat8_b 4352B/pg or bf4 4608B/pg).
# Supports direct L1/DRAM router outputs from Router9M8Fused, Route8Verify, RouterTopK8, and pack_ids_wt!
# Opt-in via Q4_EMMV_BF4BF8=1 (default OFF).

import os
import torch
import ttnn

_KDIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels"))


def emmv_bf4bf8_enabled() -> bool:
    """Opt-in flag (default OFF) for single-copy native BF4/BF8 ExpertMMV (M=1..32, EP=1/2/4)."""
    return os.environ.get("Q4_EMMV_BF4BF8", "0") == "1"


def _acc(*ts):
    out = []
    for t in ts:
        out.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    return out


class ExpertMMV_BF4BF8:
    """Single-copy native BF4/BF8 Multi-Row Union MoE (M=1..32, K=8/9, EP=1/2/4).

    True Dual-NOC Blackhole Architecture:
      - ROLE 0 (NCRISC, NOC_0 @ 442 GB/s): 10-row A_MCAST overlapped with w_gu prefetch -> 110c P1_GU
        (4-page bursts, 10-row West/East interleaved job partition) -> 64c P2_WDN on exact spread10.
      - ROLE 1 (BRISC,  NOC_1): P1_MIDW -> 10-row-leader unicast P2_MID (bf8 17.4 KB/exp, hidden
        behind NOC_0 w_dn reads, zero NOC_1 multicast!) -> optional sh read -> P2_OUT.
    """

    def __init__(
        self,
        dev,
        ep_n: int = 1,
        sim_card: int = 0,
        fid: str = "HiFi2",
        fp32_acc: bool = True,
        k: int = 8,
        a_strip_h: int = 1,
        m_strip_h: int = 1,
        mid_bf8: bool = True,
        tp_moe: int = 1,
        k4_rep2: bool = False,
    ):
        self.dev = dev
        self.tp_moe = int(tp_moe)
        assert self.tp_moe in (1, 4), f"tp_moe must be 1 or 4, got {self.tp_moe}"
        self.ep_n = int(ep_n)
        if self.tp_moe > 1:
            assert self.ep_n == 1, "tp_moe > 1 expects ep_n=1 (all experts sliced on I)"
        self.k4_rep2 = bool(k4_rep2)
        if self.k4_rep2:
            assert self.tp_moe == 1, "k4_rep2 is mutually exclusive with tp_moe > 1"
            assert self.ep_n == 4, f"k4_rep2 requires ep_n=4, got {self.ep_n}"
            assert int(k) == 8, f"k4_rep2 requires k=8 (SH9=0), got k={k}"
        self.sim_card = int(sim_card)
        self.fid = os.environ.get("Q4_EMMV_FID", str(fid))
        self.fp32_acc = bool(fp32_acc)
        self.k = int(k)
        self.mid_bf8 = bool(mid_bf8)
        assert self.ep_n in (1, 2, 4)
        assert self.k in (8, 9)
        assert a_strip_h in (1, 2, 5, 10)
        self.a_strip_h = int(a_strip_h)

        g = dev.compute_with_storage_grid_size()
        assert g.x >= 11 and g.y >= 10, f"Expected >=11x10 grid on Blackhole, got {g.x}x{g.y}"
        self.gx, self.gy = 11, 10
        self.nc = self.gx * self.gy
        self.crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))})
        self.a_fol = self.gx * self.a_strip_h - 1

        def phys(x, y):
            c = dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            return c.x, c.y

        # Exact spread10 layout (proven 441.9 GB/s on Blackhole p150a NOC_0!):
        #   rows 0..3: cols [0, 1, 2, 7, 8, 9, 10] (7 cores/row, leader x=0, 6 followers)
        #   rows 4..9: cols [0, 1, 2, 7, 8, 9]     (6 cores/row, leader x=0, 5 followers)
        self.tp4_v2 = os.environ.get("Q4_EMMV_TP4_V2", "0") == "1"
        tp4_opt = (self.tp_moe == 4 and os.environ.get("Q4_EMMV_TP4_OPT", "0") == "1") or self.tp4_v2
        p1_0 = phys(6, 9) if tp4_opt else phys(0, 0)
        self._mbox = [p1_0[0], p1_0[1]]
        row_cols = {}
        p2_map = {}
        ht_cur = 0
        for y in range(10):
            cols = [0, 1, 2, 7, 8, 9, 10] if y < 4 else [0, 1, 2, 7, 8, 9]
            row_cols[y] = cols
            lx, ly = phys(cols[0], y)
            self._mbox.extend([lx, ly])
            for x in cols:
                p2_map[(x, y)] = ht_cur
                ht_cur += 1
        assert ht_cur == 64

        me_map = {}
        if tp4_opt:
            # Put all 46 non-is_p2 cores at me=0..45 (with (6,9) at me=0 for P1_BAR) so Wave-1 is_p2 cores prefetch P2_WDN!
            non_p2 = [(6, 9)] + [
                (cx, cy) for cx in (3, 4, 5, 6, 10) for cy in range(self.gy)
                if (cx, cy) not in p2_map and (cx, cy) != (6, 9)
            ]
            p2_list = [(cx, cy) for cx in (0, 7, 1, 8, 2, 9, 10) for cy in range(self.gy) if (cx, cy) in p2_map]
            assert len(non_p2) == 46 and len(p2_list) == 64
            for idx, kxy in enumerate(non_p2 + p2_list):
                me_map[kxy] = idx
        else:
            # 10-row West/East interleaved Phase-1 me assignment (keeps (0,0) strictly at me == 0!)
            cols_order = [0, 7, 1, 8, 2, 9, 3, 10, 4, 5, 6]
            idx = 0
            for cx in cols_order:
                for cy in range(self.gy):
                    me_map[(cx, cy)] = idx
                    idx += 1
            assert me_map[(0, 0)] == 0

        self._v2_a_crta = []
        if self.tp4_v2:
            full_set = {phys(x, y) for x in range(self.gx) for y in range(self.gy)}
            x_runs = []
            for px in sorted({p[0] for p in full_set}):
                if x_runs and px == x_runs[-1][1] + 1:
                    x_runs[-1][1] = px
                else:
                    x_runs.append([px, px])
            a_rects = []
            for xa, xb in x_runs:
                ys = [py for (px, py) in full_set if xa <= px <= xb]
                a_rects.append((xa, min(ys), xb, max(ys), (xb - xa + 1) * (max(ys) - min(ys) + 1)))
            assert 1 <= len(a_rects) <= 3 and sum(r[4] for r in a_rects) == self.nc, a_rects
            l0p, l1p = phys(0, 0), phys(0, 1)
            assert a_rects[0][0] <= l0p[0] <= a_rects[0][2] and a_rects[0][1] <= l0p[1] <= a_rects[0][3]
            assert a_rects[0][0] <= l1p[0] <= a_rects[0][2] and a_rects[0][1] <= l1p[1] <= a_rects[0][3]
            self._v2_a_crta = [l0p[0], l0p[1], l1p[0], l1p[1], len(a_rects)]
            for ri in range(3):
                self._v2_a_crta.extend(a_rects[ri] if ri < len(a_rects) else (0, 0, 0, 0, 0))

        rta = []
        for y in range(self.gy):
            ay_lo = (y // self.a_strip_h) * self.a_strip_h
            ay_hi = ay_lo + self.a_strip_h - 1
            ax0, ay0 = phys(0, ay_lo)
            ax1, ay1 = phys(self.gx - 1, ay_hi)
            assert ax0 <= ax1 and ay0 <= ay1

            cols = row_cols[y]
            m_lx, m_ly = phys(cols[0], y)
            fol_pts = [phys(cx, y) for cx in cols[1:]]
            assert all(p[1] == m_ly for p in fol_pts)
            m_fol = len(fol_pts)
            if self.tp4_v2:
                fx_runs = []
                for px in sorted(p[0] for p in fol_pts):
                    if fx_runs and px == fx_runs[-1][1] + 1:
                        fx_runs[-1][1] = px
                    else:
                        fx_runs.append([px, px])
                assert 1 <= len(fx_runs) <= 2, (y, fx_runs)
                r0 = fx_runs[0]
                r1 = fx_runs[1] if len(fx_runs) > 1 else [0, 0]
                fol_pad = [r0[0], r0[1], r0[1] - r0[0] + 1, r1[0], r1[1], (r1[1] - r1[0] + 1) if len(fx_runs) > 1 else 0]
            else:
                fol_pad = [p[0] for p in fol_pts] + [0] * (6 - m_fol)

            for x in range(self.gx):
                is_p2 = 1 if (x, y) in p2_map else 0
                ht = p2_map.get((x, y), 0)
                if self.tp4_v2:
                    is_a_ldr = 1 if (x == 0 and y == 0) else (2 if (x == 0 and y == 1) else 0)
                else:
                    is_a_ldr = 1 if (x == 0 and y == ay_lo) else 0
                is_m_ldr = 1 if (is_p2 and x == cols[0]) else 0
                rta.append((ttnn.CoreCoord(x, y), [
                    me_map[(x, y)], is_p2, ht,
                    is_a_ldr, ax0, ay0, ax1, ay1,
                    is_m_ldr, m_lx, m_ly, m_fol,
                ] + fol_pad))
        self._rta = rta

        # Scratch mid_w: for tp_moe==4 (I_loc=128), compact 128-wide L1 buffer (2.8 KB/core across 110 banks for M<=8; 10 KB/core max)
        dt_mid = ttnn.bfloat8_b if self.mid_bf8 else ttnn.bfloat16
        if self.tp_moe == 4 and os.environ.get("Q4_TP_MOE_L1_MID", "1") == "1":
            self.mid_w = ttnn.empty((1, 1, 257 * 32, 128), dtype=dt_mid, layout=ttnn.TILE_LAYOUT,
                                    device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            self.bu_u = int(os.environ.get("Q4_EMMV_BU_U", "4" if self.tp4_v2 else ("8" if tp4_opt else "4")))
            assert self.bu_u in (2, 4, 8)
        else:
            self.mid_w = ttnn.empty((1, 1, 257 * 32, 512), dtype=dt_mid, layout=ttnn.TILE_LAYOUT,
                                    device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self.bu_u = int(os.environ.get("Q4_EMMV_BU_U", "4" if (self.k4_rep2 and self.tp4_v2) else "1"))
            assert self.bu_u in (1, 2, 4)
        self._out_buf = ttnn.empty((1, 1, 32, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                   device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        nd = dev.get_num_devices() if hasattr(dev, "get_num_devices") else 1
        if self.k4_rep2:
            from fl_bf4bf8 import build_k4_rep2_layout
            _, k4_luts = build_k4_rep2_layout(256)
        else:
            k4_luts = None
        if nd > 1 and self.ep_n > 1:
            rows = []
            for d in range(nd):
                v = torch.zeros((1, 128), dtype=torch.int32)
                if k4_luts is not None:
                    v.view(torch.uint8)[0, :256] = torch.from_numpy(k4_luts[d % 4])
                v[0, 127] = d % self.ep_n
                rows.append(v)
            self.cxy = ttnn.from_torch(
                torch.cat(rows, dim=0), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
            )
        else:
            v = torch.zeros((1, 128), dtype=torch.int32)
            if k4_luts is not None:
                v.view(torch.uint8)[0, :256] = torch.from_numpy(k4_luts[self.sim_card % 4])
            v[0, 127] = self.sim_card % self.ep_n
            self.cxy = ttnn.from_torch(
                v, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self._sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(8)]
        self._dm_src = os.path.join(_KDIR, "emmv_bf_dm.cpp")
        self._cp_src = os.path.join(_KDIR, "emmv_bf_compute.cpp")

    @staticmethod
    def pack_ids_wt(ids_u16: torch.Tensor, wt_bf16: torch.Tensor, dev):
        M, K = ids_u16.shape
        ids_bytes = ((M * K * 2 + 63) // 64) * 64
        assert ids_bytes <= 640
        pad_u16 = ids_bytes // 2
        i_flat = torch.full((1, pad_u16), 0xFFFF, dtype=torch.uint16)
        i_flat[0, : M * K] = ids_u16.reshape(-1).to(torch.uint16)
        w_flat = torch.zeros((1, pad_u16), dtype=torch.uint16)
        w_flat[0, : M * K] = wt_bf16.reshape(-1).to(torch.bfloat16).view(torch.uint16)
        t_ids = ttnn.from_torch(i_flat, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        t_wt = ttnn.from_torch(w_flat, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT,
                               device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return t_ids, t_wt, ids_bytes

    def _make_cbs(self, a_bf8: int, dn_bf4: int, wt_fmt: int, nwt_f32: int):
        dt_a = ttnn.bfloat8_b if a_bf8 else ttnn.bfloat16
        tb_a = 1088 if a_bf8 else 2048
        dt_w2 = ttnn.bfloat4_b if dn_bf4 else ttnn.bfloat8_b
        tb_w2 = 576 if dn_bf4 else 1088
        dt_mid = ttnn.bfloat8_b if self.mid_bf8 else ttnn.bfloat16
        tb_mid = 1088 if self.mid_bf8 else 2048

        if wt_fmt == 1:
            wt_n, wt_dt, wt_ps = max(1, nwt_f32), ttnn.float32, 4096
        elif wt_fmt == 2:
            wt_n, wt_dt, wt_ps = 1, ttnn.bfloat16, 2048
        else:
            wt_n, wt_dt, wt_ps = 1, ttnn.uint32, 64

        def cb(idx, n, dt, ps):
            return ttnn.CBDescriptor(
                total_size=n * ps,
                core_ranges=self.crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)],
            )

        return [
            cb(0,  64, dt_a,           tb_a),
            cb(1,  64, ttnn.bfloat4_b, 576),
            cb(2,  64, dt_w2,          tb_w2),
            cb(3,  2,  ttnn.bfloat16,  2048),
            cb(4,  2,  ttnn.bfloat16,  2048),
            cb(5,  4,  dt_mid,         tb_mid),
            cb(6,  max(32, 2 * self.bu_u * (16 // self.tp_moe if self.tp_moe > 1 else 16)), dt_mid, tb_mid),
            cb(7,  1,  ttnn.bfloat16,  2048),
            cb(8,  2,  ttnn.uint32,    64),
            cb(9,  1,  ttnn.uint8,     24576),
            cb(11, wt_n, wt_dt,        wt_ps),
            cb(16, 2,  ttnn.bfloat16,  2048),
        ]

    def __call__(self, A, w_gu, w_dn, ids, wt, m_rows: int, sh=None, out=None, k: int = None):
        assert 1 <= m_rows <= 32
        kk = int(self.k if k is None else k)
        assert kk in (8, 9)
        if out is None:
            out = self._out_buf
        has_sh = 1 if sh is not None else 0
        sh_t = sh if sh is not None else out

        a_bf8 = 1 if A.dtype == ttnn.bfloat8_b else 0
        dn_pgb = int(w_dn.shape[-1])
        if dn_pgb == 4352:
            dn_bf4, wtb_dn, pt_dn = 0, 1088, 4
        elif dn_pgb == 4608:
            dn_bf4, wtb_dn, pt_dn = 1, 576, 8
        elif dn_pgb == 2304:
            dn_bf4, wtb_dn, pt_dn = 1, 576, 4
        else:
            raise ValueError(f"Unsupported w_dn page bytes {dn_pgb} (expected 4352 bf8, 4608 bf4, or 2304 tp4-bf4)")

        if wt.layout == ttnn.ROW_MAJOR_LAYOUT:
            wt_fmt = 0
        elif wt.dtype == ttnn.float32:
            wt_fmt = 1
        elif wt.dtype == ttnn.bfloat16:
            assert m_rows == 1, "WT_FMT=2 (bf16 TILE [1,1,1,K]) is for M=1 RouterTopK8 output"
            wt_fmt = 2
        else:
            raise ValueError(f"Unsupported wt format: dtype={wt.dtype}, layout={wt.layout}")

        ids_bytes = int(ids.shape[-1]) * 2
        assert ids_bytes <= 640, f"ids_bytes={ids_bytes} > 640"
        nwt_f32 = (m_rows * kk + 31) // 32

        io = [A, w_gu, w_dn, ids, wt, self.cxy, self.mid_w, sh_t, out]
        acc_ctas = _acc(*io)

        crta = [
            A.buffer_address(), w_gu.buffer_address(), w_dn.buffer_address(),
            ids.buffer_address(), wt.buffer_address(), self.cxy.buffer_address(),
            self.mid_w.buffer_address(), sh_t.buffer_address(), out.buffer_address(),
            ids_bytes,
        ] + self._mbox + self._v2_a_crta

        base_cta = [m_rows, kk, self.ep_n, wtb_dn, pt_dn, has_sh, a_bf8, self.nc, self.a_fol, int(self.mid_bf8), wt_fmt]
        dm_defs = [("EMMV_ZONES", "1")] if os.environ.get("EMMV_ZONES") == "1" else []
        if self.tp_moe > 1:
            np_loc = str(16 // self.tp_moe)
            dm_defs += [("EMMV_NP_GU", np_loc), ("EMMV_IT_DN", np_loc), ("EMMV_BU_U", str(self.bu_u))]
            if os.environ.get("Q4_EMMV_TP4_OPT", "0") == "1":
                dm_defs.append(("EMMV_TP4_OPT", "1"))
        elif self.bu_u > 1:
            dm_defs.append(("EMMV_BU_U", str(self.bu_u)))
        if self.tp4_v2:
            dm_defs.append(("EMMV_TP4_V2", "1"))
        if self.k4_rep2:
            dm_defs.append(("K4_REP2", "1"))
        k0 = ttnn.KernelDescriptor(
            kernel_source=self._dm_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[0] + base_cta + acc_ctas,
            runtime_args=self._rta,
            common_runtime_args=crta,
            defines=dm_defs,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k1 = ttnn.KernelDescriptor(
            kernel_source=self._dm_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[1] + base_cta + acc_ctas,
            runtime_args=self._rta,
            common_runtime_args=crta,
            defines=dm_defs,
            config=ttnn.WriterConfigDescriptor(),
        )
        mf = ttnn.MathFidelity.LoFi if self.fid.lower() == "lofi" else ttnn.MathFidelity.HiFi2
        defs = [("EMMV_BF_LOFI", "1")] if self.fid.lower() == "lofi" else []
        if self.tp_moe > 1:
            defs.extend([("EMMV_IT_DN", str(16 // self.tp_moe)), ("EMMV_BU_U", str(self.bu_u))])
        elif self.bu_u > 1:
            defs.append(("EMMV_BU_U", str(self.bu_u)))
        if self.tp4_v2:
            defs.append(("EMMV_TP4_V2", "1"))
        kc = ttnn.KernelDescriptor(
            kernel_source=self._cp_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[has_sh],
            defines=defs,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=mf,
                fp32_dest_acc_en=self.fp32_acc,
                math_approx_mode=False,
            ),
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[k0, k1, kc],
            semaphores=self._sems,
            cbs=self._make_cbs(a_bf8, dn_bf4, wt_fmt, nwt_f32),
        )
        ttnn.generic_op(io, prog)
        return out
