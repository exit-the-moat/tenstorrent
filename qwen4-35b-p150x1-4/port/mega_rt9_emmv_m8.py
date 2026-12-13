"""1-Program Fused Router9M8 + ExpertMMV_BF4BF8 (Q4_MEGA_RT9_EMMV_M8=1, default OFF).

Collapses 72-core Router9M8 (CBs 17..34, sems 10..13) + 110-core ExpertMMV_BF4BF8
(CBs 0..16, sems 0..7) + full 110-core barrier (sems 8..9) into ONE single Tensix
ProgramDescriptor across 1-card and 4-card TP4 meshes (40 fewer launches/step!).
"""
import os
import ttnn

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_mega")
RT9M8_CB_OFF = 17
RT9M8_SEM_OFF = 10


def _acc(*ts):
    out = []
    for t in ts:
        out.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    return out


class MegaRt9EmmvM8:
    """1-Program Fused Router9M8 + ExpertMMV_BF4BF8 for M<=8 (works on 1-card & 4-card TP4)."""

    def __init__(self, dev, rt9m8, emmv_bf):
        self.dev = dev
        self.rt9 = rt9m8
        self.emmv = emmv_bf
        self.crs = emmv_bf.crs
        self.rt9_crs = rt9m8.crs
        self.ksrc = os.path.join(_KDIR, "mega_rt9_emmv_m8_kernel.cpp")

        # Persistent L1 scratch for router ids & wts (zero per-layer alloc churn!)
        self._ids_buf, self._wts_buf = rt9m8.alloc_outputs()

        # 14 L1 semaphores: 0..7 emmv_bf, 8..9 full 110c barrier, 10..13 rt9m8
        self._sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(14)]

        # Physical coords for 110-core barrier
        p0 = dev.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        p1 = dev.worker_core_from_logical_core(ttnn.CoreCoord(emmv_bf.gx - 1, emmv_bf.gy - 1))
        self._bar_crta = [p0.x, p0.y, p0.x, p0.y, p1.x, p1.y]

        # Precompute rt9 red/col_y tail CRTAs (24 uint32s)
        self._rt9_tail_crta = []
        for nt in range(8):
            self._rt9_tail_crta += [rt9m8.reds[nt].x, rt9m8.reds[nt].y]
        self._rt9_tail_crta += list(rt9m8.col_y)
        assert len(self._rt9_tail_crta) == 24

        # Precompute merged per-core DM and Compute RTAs across all 110 cores
        emmv_map = {(cc.x, cc.y): list(args) for cc, args in emmv_bf._rta}
        self._rta_dm = ttnn.RuntimeArgs()
        self._rta_cp = ttnn.RuntimeArgs()
        for y in range(emmv_bf.gy):
            for x in range(emmv_bf.gx):
                is_coord = 1 if (x == 0 and y == 0) else 0
                if x < 9 and y < rt9m8.ks:
                    rx, ry = rt9m8.reds[x].x, rt9m8.reds[x].y
                    rt9_part = [x, y, rx, ry]
                else:
                    rt9_part = [0, 0, 0, 0]
                self._rta_dm[x][y] = [x, y, is_coord] + rt9_part + emmv_map[(x, y)]
                self._rta_cp[x][y] = [x, y]

    def _make_rt9_cbs(self, xm_dtype, a_bf8: int):
        rt9 = self.rt9
        bf = ttnn.bfloat16
        def cb(i, n, fmt, page):
            return ttnn.CBDescriptor(
                total_size=page * n,
                core_ranges=self.rt9_crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=RT9M8_CB_OFF + i, data_format=fmt, page_size=page)],
            )
        return [
            cb(0, rt9.half, xm_dtype, 1088 if a_bf8 else 2048),
            cb(1, rt9.half, xm_dtype, 1088 if a_bf8 else 2048),
            cb(2, rt9.half, rt9.dtype, rt9.wpage),
            cb(3, rt9.half, rt9.dtype, rt9.wpage),
            cb(4, 1, bf, 2048),
            cb(5, rt9.ks - 1, bf, 2048),
            cb(6, 1, bf, 2048),
            cb(7, 1, bf, 2048),
            cb(8, 1, ttnn.uint16, rt9.id_bytes),
            cb(9, 1, bf, 2048),
            cb(10, 1, bf, 2048),
            cb(11, 1, bf, 2048),
            cb(12, 1, bf, 2048),
            cb(14, 1, bf, 2048),
            cb(15, 1, bf, 2048),
            cb(16, 1, bf, 2048),
            cb(17, rt9.nwt, ttnn.float32, 4096),
        ]

    def __call__(self, xm, rt9_w, w_gu, w_dn, m_rows: int = 8, sh=None, out=None, k: int = None,
                 ids_out=None, wts_out=None):
        rt9 = self.rt9
        emmv = self.emmv
        assert 1 <= m_rows <= 8 and m_rows == rt9.M, (m_rows, rt9.M)
        kk = int(emmv.k if k is None else k)
        assert kk == rt9.k_out, (kk, rt9.k_out)
        if out is None:
            out = emmv._out_buf
        ids = self._ids_buf if ids_out is None else ids_out
        wts = self._wts_buf if wts_out is None else wts_out
        has_sh = 1 if sh is not None else 0
        sh_t = sh if sh is not None else out

        a_bf8 = 1 if xm.dtype == ttnn.bfloat8_b else 0
        dn_pgb = int(w_dn.shape[-1])
        if dn_pgb == 4352:
            dn_bf4, wtb_dn, pt_dn = 0, 1088, 4
        elif dn_pgb == 4608:
            dn_bf4, wtb_dn, pt_dn = 1, 576, 8
        elif dn_pgb == 2304:
            dn_bf4, wtb_dn, pt_dn = 1, 576, 4
        else:
            raise ValueError(f"Unsupported w_dn page bytes {dn_pgb}")

        wt_fmt = 1  # rt9m8 always writes float32 TILE wts
        ids_bytes = rt9.id_bytes
        nwt_f32 = rt9.nwt

        rt9_ct_tail = [rt9.wpage, rt9.ks, rt9.M, ids_bytes, nwt_f32] + _acc(xm, rt9_w, wts, ids)
        emmv_dm_cta_base = 1 + len(rt9_ct_tail)

        emmv_io = [xm, w_gu, w_dn, ids, wts, emmv.cxy, emmv.mid_w, sh_t, out]
        emmv_base_cta = [m_rows, kk, emmv.ep_n, wtb_dn, pt_dn, has_sh, a_bf8, emmv.nc, emmv.a_fol, int(emmv.mid_bf8), wt_fmt]
        emmv_ct_tail = emmv_base_cta + _acc(*emmv_io)

        # Common RTAs: [0..5] barrier, [6..33] rt9 (28), [34..] emmv
        rt9_crta = [xm.buffer_address(), rt9_w.buffer_address(), wts.buffer_address(), ids.buffer_address()] + self._rt9_tail_crta
        assert len(rt9_crta) == 28
        emmv_crta = [
            xm.buffer_address(), w_gu.buffer_address(), w_dn.buffer_address(),
            ids.buffer_address(), wts.buffer_address(), emmv.cxy.buffer_address(),
            emmv.mid_w.buffer_address(), sh_t.buffer_address(), out.buffer_address(),
            ids_bytes,
        ] + emmv._mbox + emmv._v2_a_crta
        crta = self._bar_crta + rt9_crta + emmv_crta

        dm_defs = [
            ("RT9M8_CB_OFF", str(RT9M8_CB_OFF)),
            ("RT9M8_SEM_OFF", str(RT9M8_SEM_OFF)),
            ("RT9M8_DM_CTA_BASE", "0"),
            ("EMMV_DM_CTA_BASE", str(emmv_dm_cta_base)),
        ]
        if rt9.k_out != 9:
            dm_defs.append(("RT9_K_OUT", str(rt9.k_out)))
        if a_bf8:
            dm_defs.append(("RT9_A_BF8", "1"))
        if emmv.tp_moe > 1:
            np_loc = str(16 // emmv.tp_moe)
            dm_defs += [("EMMV_NP_GU", np_loc), ("EMMV_IT_DN", np_loc), ("EMMV_BU_U", str(emmv.bu_u))]
            if os.environ.get("Q4_EMMV_TP4_OPT", "0") == "1":
                dm_defs.append(("EMMV_TP4_OPT", "1"))
        elif emmv.bu_u > 1:
            dm_defs.append(("EMMV_BU_U", str(emmv.bu_u)))
        if emmv.tp4_v2:
            dm_defs.append(("EMMV_TP4_V2", "1"))
        if emmv.k4_rep2:
            dm_defs.append(("K4_REP2", "1"))

        mf_str = os.environ.get("Q4_MEGA_RT9_EMMV_FID", emmv.fid)
        mf = ttnn.MathFidelity.LoFi if mf_str.lower() == "lofi" else ttnn.MathFidelity.HiFi2
        cp_defs = [
            ("RT9M8_CB_OFF", str(RT9M8_CB_OFF)),
            ("RT9M8_CP_CTA_BASE", "0"),
            ("EMMV_CP_CTA_BASE", "2"),
        ]
        if emmv.fid.lower() == "lofi":
            cp_defs.append(("EMMV_BF_LOFI", "1"))
        if emmv.tp_moe > 1:
            cp_defs.extend([("EMMV_IT_DN", str(16 // emmv.tp_moe)), ("EMMV_BU_U", str(emmv.bu_u))])
        elif emmv.bu_u > 1:
            cp_defs.append(("EMMV_BU_U", str(emmv.bu_u)))
        if emmv.tp4_v2:
            cp_defs.append(("EMMV_TP4_V2", "1"))

        k0 = ttnn.KernelDescriptor(
            kernel_source=self.ksrc,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[0] + rt9_ct_tail + [0] + emmv_ct_tail,
            runtime_args=self._rta_dm,
            common_runtime_args=crta,
            defines=dm_defs,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k1 = ttnn.KernelDescriptor(
            kernel_source=self.ksrc,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[1] + rt9_ct_tail + [1] + emmv_ct_tail,
            runtime_args=self._rta_dm,
            common_runtime_args=crta,
            defines=dm_defs,
            config=ttnn.WriterConfigDescriptor(),
        )
        kc = ttnn.KernelDescriptor(
            kernel_source=self.ksrc,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[rt9.ks, rt9.M, has_sh],
            runtime_args=self._rta_cp,
            defines=cp_defs,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=mf,
                fp32_dest_acc_en=emmv.fp32_acc,
                math_approx_mode=False,
            ),
        )
        cbs = list(emmv._make_cbs(a_bf8, dn_bf4, wt_fmt, nwt_f32)) + self._make_rt9_cbs(xm.dtype, a_bf8)
        prog = ttnn.ProgramDescriptor(kernels=[k0, k1, kc], semaphores=self._sems, cbs=cbs)
        io_all = [xm, rt9_w, w_gu, w_dn, ids, wts, emmv.cxy, emmv.mid_w, sh_t, out]
        ttnn.generic_op(io_all, prog)
        return out
