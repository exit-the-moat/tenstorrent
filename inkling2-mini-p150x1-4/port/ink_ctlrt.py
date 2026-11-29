"""ink2 S84: CtlRT, the fused loop-controller step (ink2's CtlFused.multi with its fused norm) for the M token rows of a
verify pass with the rows in the tile (kernels/ctlrt_dm.cpp, ctlrt_compute.cpp): one core group per job, its weights read
once, all M tokens through ONE pass of the chain (two gathers in total, not per token). Same call as CtlM / CtlMR
.multi_m: jobs = [(ctl, x [1,1,M,H] fp32, m [1,1,M,H] fp32, norm_w)] -> one [1,1,32,H] bf16 per job (rows base .. base +
M - 1), every row bitwise the one-token CtlFused.multi row (gate: test_ctlrt.py). M <= 8."""
import os
import torch
import ttnn
from ink_ctl import CtlFused, KDIR, _bits


class CtlRT(CtlFused):
    def _consts(self):
        if not hasattr(self, "_cst"):
            P = self.per
            t = torch.zeros(2 + P, 32, 32)
            for r in range(8):
                t[0, r, 4 * r:4 * r + 4] = 1.0          # S: row t = ones at columns 4 t .. 4 t + 3
            t[1] = torch.eye(32)                           # I
            for r in range(P):
                t[2 + r, r, :] = 1.0                       # E_r: row r all ones
            self._cst = ttnn.from_torch(t.reshape(1, 1, -1, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh)
        return self._cst

    def row_weight(self, weight):
        """norm weight [1,1,1,H] -> bf16 [1,1,32,H] with every row = w (tile n = N tile n)."""
        if not hasattr(self, "_wr"):
            self._wr = {}
        k = id(weight)
        if k not in self._wr:
            w = ttnn.to_torch(weight).float().reshape(-1)[: self.H]
            self._wr[k] = (weight, ttnn.from_torch(w.reshape(1, 1, 1, -1).repeat(1, 1, 32, 1), dtype=ttnn.bfloat16,
                                                   layout=ttnn.TILE_LAYOUT, device=self.mesh))
        return self._wr[k][1]

    def multi_m(self, jobs, M, out_mc=ttnn.DRAM_MEMORY_CONFIG, outs=None, bases=None):
        assert 1 <= M <= 8
        g_ = self.mesh.compute_with_storage_grid_size()
        assert self.nc <= g_.x and len(jobs) <= g_.y
        F32, B16 = ttnn.float32, ttnn.bfloat16
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("INK_CTL_FID", "HiFi4")),
                                          fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[11] = ttnn.UnpackToDestMode.UnpackToDestFp32   # x / m copies exact (cb 8 = S / I is used by matmuls too)
        cc.unpack_to_dest_mode = utd
        given = list(outs) if outs is not None else [None] * len(jobs)
        bases = list(bases) if bases is not None else [0] * len(jobs)
        cst = self._consts()
        wdt = jobs[0][0][1].dtype
        wtb = {ttnn.float32: 4096, ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088}[wdt]
        kernels, outs, io, rngs = [], [], [], []
        for gi, (ctl, x, m, norm_w) in enumerate(jobs):
            down, fw, gw = ctl[:3]
            assert fw.dtype == wdt and gw.dtype == wdt
            out = given[gi] if given[gi] is not None else ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, self.H]), B16,
                                                                                         ttnn.TILE_LAYOUT, self.mesh, out_mc)
            outs.append(out)
            wr = self.row_weight(norm_w)
            cores = [ttnn.CoreCoord(i, gi) for i in range(self.nc)]
            rect = ttnn.CoreRange(ttnn.CoreCoord(0, gi), ttnn.CoreCoord(self.nc - 1, gi))
            crs = ttnn.CoreRangeSet([rect])
            rngs.append(rect)
            nocs = [v for c in cores for v in (lambda n: (n.x, n.y))(self.mesh.worker_core_from_logical_core(c))]
            base = [x.buffer_address(), m.buffer_address(), down.buffer_address(), fw.buffer_address(), gw.buffer_address(),
                    out.buffer_address(), self.ones.buffer_address()]
            rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for i, c in enumerate(cores):
                rr[c.x][c.y] = base + [i, cst.buffer_address(), wr.buffer_address()]
                rw[c.x][c.y] = base + [i, cst.buffer_address(), wr.buffer_address()] + nocs + [bases[gi]]
            ct = [self.nc, self.kpc, self.per, self.H // 32, M, wtb] + acc(x, m, down, fw, gw, out, self.ones, cst, wr)
            kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                compile_time_args=cta, runtime_args=rt, config=cfg, defines=[("CTLRT_M", str(M))])
            kernels += [kd("ctlrt_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
                        kd("ctlrt_dm.cpp", [1] + ct, rw, ttnn.WriterConfigDescriptor()),
                        kd("ctlrt_compute.cpp", [self.kpc, self.per, _bits(1.0 / self.H), _bits(self.eps)], [], cc)]
            io += [x, m, down, fw, gw, wr]
        allc = ttnn.CoreRangeSet(rngs)
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=allc,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        K, P = self.kpc, self.per
        cbs = [cb(0, K, F32, 4096), cb(1, 2 * K, B16, 2048), cb(2, 3, F32, 4096), cb(3, 6, F32, 4096), cb(4, 2, F32, 4096),
               cb(5, 4, F32, 4096), cb(6, 2, F32, 4096), cb(7, 2, B16, 2048), cb(8, 2, F32, 4096), cb(9, 2 * P, wdt, wtb),
               cb(10, 2 * P, wdt, wtb), cb(11, 2 * P, F32, 4096), cb(12, P, F32, 4096), cb(13, P, B16, 2048),
               cb(14, P, F32, 4096), cb(15, 1, F32, 4096), cb(16, P, B16, 2048), cb(17, P, F32, 4096), cb(18, 1, F32, 4096),
               cb(19, 1, F32, 4096), cb(20, 1, F32, 4096), cb(21, 1, F32, 4096)]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=allc, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_ranges=allc, initial_value=0)]
        uo = []
        for o in outs:
            if all(o is not u for u in uo):
                uo.append(o)
        ttnn.generic_op(io + [self.ones, cst] + uo, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return outs
