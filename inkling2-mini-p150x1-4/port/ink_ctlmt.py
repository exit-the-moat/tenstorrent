"""bsfp4 S91: CtlMT, the fused loop-controller step (ink2's CtlFused.multi with its fused norm) for the M <= 32 token rows
of a verify pass with the tokens IN the tile rows (kernels/ctlt_dm.cpp, kernels/ctlt_compute.cpp): one 8-core group per
job, the controller weights read once, phase A / B matmul counts independent of M. Every row bitwise the one-token
CtlFused.multi row (same FPU / SFPU ops in the same operand roles and K positions; see the kernel headers).
Same call as CtlMR.multi_m: jobs = [(ctl, x [1,1,M,H] fp32, m [1,1,M,H] fp32, norm_w)] -> one [1,1,32,H] bf16 per job
(rows base..base+M-1; outs / bases as S80 for the shared k|v tile)."""
import os

import torch
import ttnn

from ink_ctl import CtlFused, KDIR, _bits


class CtlMT(CtlFused):
    def _consts(self):
        if getattr(self, "_cst", None) is None:
            t = torch.zeros(7, 32, 32)
            for g in range(4):            # S_g: row 8g + t' sums the token-major block 4t'..4t'+3
                for tp in range(8):
                    t[g, 8 * g + tp, 4 * tp:4 * tp + 4] = 1.0
            t[4, 0, :] = 1.0              # ones row
            t[5] = 1.0                    # all ones
            for tp in range(8):           # Pi: row 4t' + c <- row 8c + t'
                for c in range(4):
                    t[6, 4 * tp + c, 8 * c + tp] = 1.0
            self._cst = ttnn.from_torch(t.reshape(1, 1, 224, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh)
        return self._cst

    def rep_weight(self, weight):
        """norm weight [1,1,1,H] -> bf16 TILE [1,1,32 HT,32]: every row of tile n = w[32 n : 32 n + 32]."""
        if not hasattr(self, "_rw"):
            self._rw = {}
        k = id(weight)
        if k not in self._rw:
            w = ttnn.to_torch(weight).float().reshape(-1)[: self.H].reshape(self.H // 32, 1, 32).to(torch.bfloat16)
            r = w.expand(self.H // 32, 32, 32).reshape(1, 1, self.H, 32).contiguous()
            self._rw[k] = (weight, ttnn.from_torch(r, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh))
        return self._rw[k][1]

    def multi_m(self, jobs, M, out_mc=ttnn.DRAM_MEMORY_CONFIG, outs=None, bases=None):
        assert 1 <= M <= 32 and self.nc == 8
        g_ = self.mesh.compute_with_storage_grid_size()
        ng_ = os.environ.get("INK_CTLMT_NGRP", "auto")   # S105: groups of nc cores per job (N split of phase B / norm)
        NGRP = (3 if (self.per % 3 == 0 and 3 * len(jobs) <= g_.y) else 1) if ng_ == "auto" else int(ng_)
        assert self.per % NGRP == 0 and len(jobs) * NGRP <= g_.y and self.nc <= g_.x
        F32, B16 = ttnn.float32, ttnn.bfloat16
        NG = -(-M // 8)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("INK_CTL_FID", "HiFi4")),
                                          fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[11] = ttnn.UnpackToDestMode.UnpackToDestFp32   # x / m tiles exact into DEST for the merge
        cc.unpack_to_dest_mode = utd
        cst = self._consts()
        wdt = jobs[0][0][1].dtype
        wtb = {ttnn.float32: 4096, ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088}[wdt]
        given = list(outs) if outs is not None else [None] * len(jobs)
        bases = list(bases) if bases is not None else [0] * len(jobs)
        kernels, res, io, rngs = [], [], [], []
        for gi, (ctl, x, m, norm_w) in enumerate(jobs):
            down, fw, gw = ctl[:3]
            assert fw.dtype == wdt and gw.dtype == wdt and bases[gi] + M <= 32
            pw = self.rep_weight(norm_w)
            out = given[gi] if given[gi] is not None else ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 32, self.H]), B16, ttnn.TILE_LAYOUT, self.mesh, out_mc)
            res.append(out)
            if NGRP > 1:
                grows = [gi * NGRP + q for q in range(NGRP)]
                gcores = [[ttnn.CoreCoord(i, y) for i in range(self.nc)] for y in grows]
                cores = [c for gc in gcores for c in gc]
                rect = ttnn.CoreRange(ttnn.CoreCoord(0, grows[0]), ttnn.CoreCoord(self.nc - 1, grows[-1]))
            elif os.environ.get("INK_CTLMT_PLACE", "rows") == "free" and g_.x >= 11 and g_.y >= 10:
                # S105: off the prefetch receivers (cores (0..7, 0..8), ink_wopf ring 72): group 0 = row 9 (x 0..7),
                # groups 1..3 = columns x = 8 / 9 / 10 (y 0..7)
                if gi == 0:
                    cores = [ttnn.CoreCoord(i, 9) for i in range(self.nc)]
                    rect = ttnn.CoreRange(ttnn.CoreCoord(0, 9), ttnn.CoreCoord(self.nc - 1, 9))
                else:
                    assert gi <= 3, "CtlMT free placement: at most 4 jobs"
                    cores = [ttnn.CoreCoord(7 + gi, i) for i in range(self.nc)]
                    rect = ttnn.CoreRange(ttnn.CoreCoord(7 + gi, 0), ttnn.CoreCoord(7 + gi, self.nc - 1))
            else:
                cores = [ttnn.CoreCoord(i, gi) for i in range(self.nc)]
                rect = ttnn.CoreRange(ttnn.CoreCoord(0, gi), ttnn.CoreCoord(self.nc - 1, gi))
            rngs.append(rect)
            crs = ttnn.CoreRangeSet([rect])
            base = [x.buffer_address(), m.buffer_address(), down.buffer_address(), fw.buffer_address(), gw.buffer_address(),
                    out.buffer_address(), cst.buffer_address()]
            rr, rw, rcc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            nl = lambda c: (lambda n: (n.x, n.y))(self.mesh.worker_core_from_logical_core(c))  # noqa: E731
            if NGRP > 1:
                for q, gc in enumerate(gcores):
                    nocs = [v for c in gc for v in nl(c)]   # the gathers stay inside the group
                    for i, c in enumerate(gc):
                        tail = [q] + [v for qq in range(NGRP) for v in nl(gcores[qq][i])]   # RG+1+2qq: core i of group qq
                        pad = [0] * (2 * self.nc + 1)   # the reader reads the tail at the writer's offsets
                        rr[c.x][c.y] = base + [i, pw.buffer_address()] + pad + tail
                        rw[c.x][c.y] = base + [i, pw.buffer_address()] + nocs + [bases[gi]] + tail
                        rcc[c.x][c.y] = [q]
            else:
                nocs = [v for c in cores for v in nl(c)]
                for i, c in enumerate(cores):
                    rr[c.x][c.y] = base + [i, pw.buffer_address()]
                    rw[c.x][c.y] = base + [i, pw.buffer_address()] + nocs + [bases[gi]]
            ct = [self.nc, self.kpc, self.per, self.H // 32, NG, M] + acc(x, m, down, fw, gw, out, cst, pw)
            kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                compile_time_args=cta, runtime_args=rt, config=cfg, defines=[("CTL_WTB", str(wtb))] + ([("CT_ZONES", "1")] if os.environ.get("INK_CTLMT_ZONES") == "1" else []) + ([("CT_NGRP", str(NGRP))] if NGRP > 1 else []) + ([("CT_HBC", "1")] if NGRP > 1 and os.environ.get("INK_CTLMT_HBC", "1") == "1" else []))
            kernels += [kd("ctlt_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
                        kd("ctlt_dm.cpp", [1] + ct, rw, ttnn.WriterConfigDescriptor()),
                        kd("ctlt_compute.cpp", [self.kpc, self.per, _bits(1.0 / self.H), _bits(self.eps), NG, M], rcc if NGRP > 1 else [], cc)]
            io += [x, m, down, fw, gw, pw]
        allc = ttnn.CoreRangeSet(rngs)
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=allc,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        K, P = self.kpc, self.per
        cbs = [cb(0, K, F32, 4096), cb(1, 2 * K, B16, 2048), cb(2, 3, F32, 4096), cb(3, 6 * NG, F32, 4096), cb(4, 7, F32, 4096),
               cb(5, 4, F32, 4096), cb(6, 2, F32, 4096), cb(7, 2, B16, 2048), cb(8, 2, F32, 4096), cb(9, 2 * P, wdt, wtb),
               cb(10, 2 * P, wdt, wtb), cb(11, 2 * P, F32, 4096), cb(13, P, B16, 2048), cb(14, 1, F32, 4096),
               cb(15, 1, F32, 4096), cb(16, P, B16, 2048), cb(17, P, F32, 4096), cb(18, 1, F32, 4096), cb(19, P, F32, 4096),
               cb(20, 1, F32, 4096), cb(21, 1, F32, 4096), cb(22, 1, F32, 4096), cb(23, 2 if NGRP > 1 else 1, F32, 4096),
               cb(24, 6 * NG, F32, 4096)]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=allc, initial_value=0) for i in range(6 if NGRP > 1 else 2)]
        uniq = []
        for t in io + [cst] + res:
            if all(t is not u for u in uniq):
                uniq.append(t)
        ttnn.generic_op(uniq, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return res
