"""ink2-small: fused loop-controller step (kernels/ctl_*): out = x - tanh(h F) x + tanh(h G) m,
h = bf16(rms(x) Dx + rms(m) Dm), one program on NC cores (default 8) instead of 2 norms + 3 matmuls + 2 tanh + typecast
+ 2 addcmul. Inputs x, m fp32 [1,1,1,H] TILE (row 0), ctl = (down bf16 [2H, 64], forget fp32 [64, H], gain fp32 [64, H])."""
import os, struct
import torch
import ttnn

ACH = int(os.environ.get("INK_CTL_ACH", "6"))   # bsfp4 S18: phase A chunk (K tiles per transaction id), 0 = off
SPLITR = os.environ.get("INK_CTL_SPLITR", "0") == "1"   # bsfp4 S18: weight reads on both RISCs (slower: 18.6 -> 22.1 us unit, multi3 neutral; off)
WFG = os.environ.get("INK_CTL_WFG", "1") == "1"   # bsfp4 S25: forget / gain tiles read by the writer (multi only: pipelined 14.12 -> 14.085 ms; the unit got slower 17.6 -> 19.6 us)
KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bits(f):
    return struct.unpack("<I", struct.pack("<f", float(f)))[0]


class CtlFused:
    def __init__(self, mesh, H, eps, nc=8):
        self.mesh, self.H, self.eps, self.nc = mesh, H, eps, nc
        HT = H // 32
        assert (2 * HT) % nc == 0 and HT % nc == 0 and nc % 2 == 0
        self.kpc, self.per = 2 * HT // nc, HT // nc
        assert self.per <= 16
        g = mesh.compute_with_storage_grid_size()
        w = min(nc, g.x)
        self.cores = [ttnn.CoreCoord(i % w, i // w) for i in range(nc)]
        full, rest = divmod(nc, w)   # exactly the cores with runtime args: full rows + a partial row
        rngs = [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(w - 1, full - 1))] if full else []
        if rest:
            rngs.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rest - 1, full)))
        self.crs = ttnn.CoreRangeSet(rngs)
        self.noc = [mesh.worker_core_from_logical_core(c) for c in self.cores]
        one = torch.zeros(1, 1, 64, 32); one[0, 0, 0, :] = 1.0; one[0, 0, 32:, :] = 1.0   # tile 0: ones row, tile 1: all ones
        self.wpk = {}
        self.ones = ttnn.from_torch(one, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh) if hasattr(mesh, "get_num_devices") and mesh.get_num_devices() > 1 else None)

    def packed_weight(self, weight):
        """norm weight [1,1,1,H] -> bf16 TILE [1,1,32 NC,32]: row i of tile k = chunk k * PER + i (as ink_addn)."""
        k = id(weight)
        if k not in self.wpk:
            rep = ttnn.ReplicateTensorToMesh(self.mesh) if hasattr(self.mesh, "get_num_devices") and self.mesh.get_num_devices() > 1 else None
            src = ttnn.get_device_tensors(weight)[0] if rep is not None else weight
            w = ttnn.to_torch(src).float().reshape(-1)[: self.H].reshape(self.H // 32, 32).to(torch.bfloat16)
            p = torch.zeros(self.nc, 32, 32, dtype=torch.bfloat16)
            p[:, : self.per] = w.reshape(self.nc, self.per, 32)
            self.wpk[k] = (weight, ttnn.from_torch(p.reshape(1, 1, -1, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                                   device=self.mesh, mesh_mapper=rep))
        return self.wpk[k][1]

    def __call__(self, ctl, x, m, out=None, norm_w=None, out_mc=ttnn.DRAM_MEMORY_CONFIG):
        """norm_w given: returns bf16(rms(out) * norm_w) (the following wnorm fused), else the fp32 merge."""
        down, fw, gw = ctl[:3]
        NORM = int(norm_w is not None)
        pw = self.packed_weight(norm_w) if NORM else self.ones
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, self.H]), ttnn.bfloat16 if NORM else ttnn.float32,
                                                 ttnn.TILE_LAYOUT, self.mesh, out_mc)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        nocs = [v for n in self.noc for v in (n.x, n.y)]
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        base = [x.buffer_address(), m.buffer_address(), down.buffer_address(), fw.buffer_address(), gw.buffer_address(),
                out.buffer_address(), self.ones.buffer_address()]
        for i, c in enumerate(self.cores):
            rr[c.x][c.y] = base + [i, pw.buffer_address()]
            rw[c.x][c.y] = base + [i, pw.buffer_address()] + nocs + [0xFFFFFFFF]
        ct = [self.nc, self.kpc, self.per, self.H // 32, NORM] + acc(x, m, down, fw, gw, out, self.ones, pw)
        wdt = fw.dtype
        wtb = {ttnn.float32: 4096, ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088}[wdt]
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=cta, runtime_args=rt, config=cfg, defines=[("CTL_WTB", str(wtb))] + ([("CTL_ROWS", "1")] if os.environ.get("INK_CTL_ROWS", "1") == "1" else []) + ([("CTL_SPLITR", "1")] if SPLITR else []) + ([("CTL_ACH", str(ACH))] if ACH and self.kpc % ACH == 0 and not SPLITR else []) + ([("CTL_BFID2", "1")] if os.environ.get("INK_CTL_BFID2", "0") == "1" and wdt == ttnn.bfloat16 else []))
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("INK_CTL_FID", "HiFi4")), fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[11] = ttnn.UnpackToDestMode.UnpackToDestFp32   # x / m packed: exact fp32 into DEST for the merge
        cc.unpack_to_dest_mode = utd
        kernels = [
            kd(os.environ.get("INK_CTL_DM", "ctl_dm.cpp"), [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
            kd(os.environ.get("INK_CTL_DM", "ctl_dm.cpp"), [1] + ct, rw, ttnn.WriterConfigDescriptor()),
            kd(os.environ.get("INK_CTL_COMPUTE", "ctl_compute.cpp"), [self.kpc, self.per, _bits(1.0 / self.H), _bits(self.eps), NORM], [], cc),
        ]
        F32, B16 = ttnn.float32, ttnn.bfloat16
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        K, P = self.kpc, self.per
        cbs = ([cb(21, 1, F32, 32)] if SPLITR else []) + [cb(0, K, F32, 4096), cb(1, 2 * K, B16, 2048), cb(2, 3, F32, 4096), cb(3, 6, F32, 4096), cb(4, 2, F32, 4096),
               cb(5, 4, F32, 4096), cb(6, 2, F32, 4096), cb(7, 2, B16, 2048), cb(8, 2 * P, B16, 2048), cb(9, 2 * P, wdt, wtb),
               cb(10, 2 * P, wdt, wtb), cb(11, 2, F32, 4096), cb(12, P, F32, 4096), cb(16, 1, B16 if NORM else F32, 2048 if NORM else 4096)]
        if NORM:
            cbs += [cb(13, 1, B16, 2048), cb(14, 1, F32, 4096), cb(15, 1, F32, 4096), cb(17, 1, F32, 4096), cb(18, 1, F32, 4096),
                    cb(19, 1, F32, 4096), cb(20, 1, F32, 4096)]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.crs, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_ranges=self.crs, initial_value=0)]
        ttnn.generic_op([x, m, down, fw, gw, out, self.ones] + ([pw] if NORM else []), ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return out

    def multi(self, jobs, out_mc=ttnn.DRAM_MEMORY_CONFIG, kv_rows=False):
        """several independent controller steps (each with its fused norm) in ONE program, job g on its own NC-core group
        (core row g): jobs = [(ctl, x, m, norm_w)], returns the normed rows. The serial chain of each controller is
        latency-bound, so the groups overlap (ink2-small S8: q, k, v of a loop visit)."""
        g_ = self.mesh.compute_with_storage_grid_size()
        R = -(-self.nc // g_.x)          # bsfp4 S25: rows per job group (INK_CTLF_NC 12: 2 x 6 cores), 1 = one row as before
        wg = self.nc // R
        assert self.nc % R == 0 and len(jobs) * R <= g_.y
        F32, B16 = ttnn.float32, ttnn.bfloat16
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("INK_CTL_FID", "HiFi4")), fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[11] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        kernels, outs, io, rngs = [], [], [], []
        wdt = jobs[0][0][1].dtype                                    # forget / gain dtype (INK_CTL_DT), as __call__
        wtb = {ttnn.float32: 4096, ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088}[wdt]
        for gi, (ctl, x, m, norm_w) in enumerate(jobs):
            down, fw, gw = ctl[:3]
            assert fw.dtype == wdt and gw.dtype == wdt
            pw = self.packed_weight(norm_w)
            orow = 0xFFFFFFFF
            if kv_rows and gi >= 1:   # jobs 1 / 2 -> rows 0 / 1 of one [1,1,32,H] tensor (rows 2..31 don't care)
                if gi == 1:
                    kvout = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, self.H]), B16, ttnn.TILE_LAYOUT, self.mesh, out_mc)
                out, orow = kvout, gi - 1
            else:
                out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, self.H]), B16, ttnn.TILE_LAYOUT, self.mesh, out_mc)
            cores = [ttnn.CoreCoord(i % wg, gi * R + i // wg) for i in range(self.nc)]
            rect = ttnn.CoreRange(ttnn.CoreCoord(0, gi * R), ttnn.CoreCoord(wg - 1, gi * R + R - 1))
            crs = ttnn.CoreRangeSet([rect])
            rngs.append(rect)
            nocs = [v for c in cores for v in (lambda n: (n.x, n.y))(self.mesh.worker_core_from_logical_core(c))]
            base = [x.buffer_address(), m.buffer_address(), down.buffer_address(), fw.buffer_address(), gw.buffer_address(),
                    out.buffer_address(), self.ones.buffer_address()]
            rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for i, c in enumerate(cores):
                rr[c.x][c.y] = base + [i, pw.buffer_address()]
                rw[c.x][c.y] = base + [i, pw.buffer_address()] + nocs + [orow]
            ct = [self.nc, self.kpc, self.per, self.H // 32, 1] + acc(x, m, down, fw, gw, out, self.ones, pw)
            kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                compile_time_args=cta, runtime_args=rt, config=cfg, defines=[("CTL_WTB", str(wtb))] + ([("CTL_ROWS", "1")] if os.environ.get("INK_CTL_ROWS", "1") == "1" else []) + ([("CTL_SPLITR", "1")] if SPLITR else []) + ([("CTL_WFG", "1")] if WFG and not SPLITR else []) + ([("CTL_ACH", str(ACH))] if ACH and self.kpc % ACH == 0 and not SPLITR else []) + ([("CTL_BFID2", "1")] if os.environ.get("INK_CTL_BFID2", "0") == "1" and wdt == ttnn.bfloat16 else []))
            kernels += [kd(os.environ.get("INK_CTL_DM", "ctl_dm.cpp"), [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
                        kd(os.environ.get("INK_CTL_DM", "ctl_dm.cpp"), [1] + ct, rw, ttnn.WriterConfigDescriptor()),
                        kd(os.environ.get("INK_CTL_COMPUTE", "ctl_compute.cpp"), [self.kpc, self.per, _bits(1.0 / self.H), _bits(self.eps), 1], [], cc)]
            if not (kv_rows and gi == 2):
                outs.append(out)
            io += [x, m, down, fw, gw, pw]
        allc = ttnn.CoreRangeSet(rngs)
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=allc,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        K, P = self.kpc, self.per
        cbs = ([cb(21, 1, F32, 32)] if SPLITR else []) + [cb(0, K, F32, 4096), cb(1, 2 * K, B16, 2048), cb(2, 3, F32, 4096), cb(3, 6, F32, 4096), cb(4, 2, F32, 4096),
               cb(5, 4, F32, 4096), cb(6, 2, F32, 4096), cb(7, 2, B16, 2048), cb(8, 2 * P, B16, 2048), cb(9, 2 * P, wdt, wtb),
               cb(10, 2 * P, wdt, wtb), cb(11, 2, F32, 4096), cb(12, P, F32, 4096), cb(16, 1, B16, 2048),
               cb(13, 1, B16, 2048), cb(14, 1, F32, 4096), cb(15, 1, F32, 4096), cb(17, 1, F32, 4096), cb(18, 1, F32, 4096),
               cb(19, 1, F32, 4096), cb(20, 1, F32, 4096)]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=allc, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_ranges=allc, initial_value=0)]
        ttnn.generic_op(io + [self.ones] + outs, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return outs
