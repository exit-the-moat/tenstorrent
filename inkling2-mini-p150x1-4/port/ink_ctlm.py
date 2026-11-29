"""bsfp4 S64: CtlM, the fused loop-controller step (ink_ctl.CtlFused, with its fused norm) for the M tokens of a verify
pass: every (job, token) is one one-token controller on its own core group (kernels/ctl_dm_m.cpp, generated from
ink2's ctl_dm.cpp, reads token row t of x / m [1,1,M,H] fp32; ink2's ctl_compute.cpp unchanged), its normed row
written to row t of the job's output [1,1,32,H] bf16 (the decode's row mode). At most one core row per group: launches
of <= grid-rows groups. Every row bitwise vs the one-token CtlFused.multi rows."""
import os
import ttnn
import ink_ctl
from ink_ctl import CtlFused, KDIR


class CtlM(CtlFused):
    def multi_m(self, jobs, M, out_mc=ttnn.L1_MEMORY_CONFIG, outs=None, bases=None):
        """jobs = [(ctl, x [1,1,M,H] fp32, m [1,1,M,H] fp32, norm_w)] -> one [1,1,32,H] bf16 per job (rows 0..M-1)."""
        g_ = self.mesh.compute_with_storage_grid_size()
        outs = list(outs) if outs is not None else [None] * len(jobs)   # S80: given outputs / row bases (shared k|v tile)
        outs = [o if o is not None else ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, self.H]), ttnn.bfloat16,
                                                                        ttnn.TILE_LAYOUT, self.mesh, out_mc) for o in outs]
        self._bases = list(bases) if bases is not None else [0] * len(jobs)
        items = [(ji, t) for ji in range(len(jobs)) for t in range(M)]
        R = -(-self.nc // g_.x)
        per_launch = g_.y // R
        for i0 in range(0, len(items), per_launch):
            self._launch_m(jobs, items[i0:i0 + per_launch], outs)
        return outs

    def _launch_m(self, jobs, items, outs):
        # CtlFused.multi with (job, token) groups: the kernels get the ctl_dm_m source + CTLM_T, the writer orow = t
        sub = [(jobs[ji][0], jobs[ji][1], jobs[ji][2], jobs[ji][3]) for ji, _ in items]
        rec = {}
        real = ttnn.generic_op

        def capture(io, pd):
            rec["io"], rec["pd"] = io, pd
        ttnn.generic_op = capture
        try:
            CtlFused.multi(self, sub)
        finally:
            ttnn.generic_op = real
        pd = rec["pd"]
        ks = list(pd.kernels)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        for gi, (ji, t) in enumerate(items):
            kr, kw, kc = ks[3 * gi:3 * gi + 3]
            out = outs[ji]
            for k_ in (kr, kw):
                k_.kernel_source = k_.kernel_source.replace("ctl_dm.cpp", "ctl_dm_m.cpp")
                k_.defines = list(k_.defines) + [("CTLM_T", str(t))]
                ct = list(k_.compile_time_args)
                x, m, down, fw, gw, _ = jobs[ji][1], jobs[ji][2], jobs[ji][0][0], jobs[ji][0][1], jobs[ji][0][2], None
                pw = self.packed_weight(jobs[ji][3])
                ct = ct[:6] + acc(x, m, down, fw, gw, out, self.ones, pw)   # [ROLE, nc, kpc, per, HT, NORM] + accessors (out = the job's)
                k_.compile_time_args = ct
            g_ = self.mesh.compute_with_storage_grid_size()
            R = -(-self.nc // g_.x)
            wg = self.nc // R
            rw = ttnn.RuntimeArgs()
            for i in range(self.nc):   # multi()'s cores of group gi
                c = ttnn.CoreCoord(i % wg, gi * R + i // wg)
                a_ = list(kw.runtime_args[c.x][c.y])
                a_[5] = out.buffer_address()
                a_[-1] = self._bases[ji] + t
                rw[c.x][c.y] = a_
            kw.runtime_args = rw
        io = [v for v in rec["io"] if all(v is not o for o in outs)]
        uo = []
        for o in outs:
            if any(o is outs[ji] for ji, _ in items) and all(o is not u for u in uo):
                uo.append(o)
        io = io + uo
        real(io, ttnn.ProgramDescriptor(kernels=ks, semaphores=list(pd.semaphores), cbs=list(pd.cbs)))
