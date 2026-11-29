"""ink2 S56 (verify): y = bf16(rms(x) * w) for M token rows, bitwise per row vs the decode InkNorm (the standalone
wnorm, e.g. embed_norm): one launch, part m = the unchanged InkNorm program (8 cores) on grid row m reading token row m
of x [1,1,32,H] (define AD_SROW) and writing row m of y [1,1,32,H] bf16 (AD_OROW). M <= 32 (ink2 S98: 13 parts of 8 cores
per launch, the 10 grid-row groups plus 3 groups from the columns right of them; ceil(M / 13) launches). The norms fused into the
attention-residual read go through ARes4M(norm=...) instead."""
import torch
import ttnn
from ink_addn import InkNorm, _cbs, _bits, KDIR


class InkNormM:
    def __init__(self, mesh, dim=2304, n_cores=8, M=8):
        self.mesh, self.dim, self.M = mesh, dim, M
        self.base = InkNorm(mesh, dim=dim, n_cores=n_cores)
        self.nc, self.per = self.base.nc, self.base.per
        from ink_crs import rect_crs
        g = mesh.compute_with_storage_grid_size()
        groups = [[ttnn.CoreCoord(i, m) for i in range(n_cores)] for m in range(g.y)]   # as before: part m on grid row m
        rest = [ttnn.CoreCoord(x, y) for x in range(n_cores, g.x) for y in range(g.y)]   # S98: the columns right of them
        groups += [rest[i:i + n_cores] for i in range(0, len(rest) - n_cores + 1, n_cores)]
        self.per_launch = len(groups)
        self.rows = []
        for m in range(max(M, 32)):
            cores = groups[m % len(groups)]
            self.rows.append((cores, rect_crs(cores), [mesh.worker_core_from_logical_core(c) for c in cores]))
        self._out = {}

    def out(self, key):
        if key not in self._out:
            self._out[key] = ttnn.from_torch(torch.zeros(1, 1, 32, self.dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                             device=self.mesh)
        return self._out[key]

    def __call__(self, x, weight, eps, M, out=None, key=None, row0=0):
        """x [1,1,32,dim] bf16 / fp32 TILE (rows = tokens) -> y [1,1,32,dim] bf16 (row m = token m; persistent per key)."""
        from ink_hnorm import launch
        x32 = x.dtype == ttnn.float32
        w = self.base.packed_weight(weight)
        out = out or self.out(key)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        assert row0 + M <= 32
        parts = []
        for m in range(M):
            if m and m % self.per_launch == 0:   # S98: the next launch reuses the groups
                launch(parts)
                parts = []
            cores, crs, noc = self.rows[m]
            nocs = [v for n in noc for v in (n.x, n.y)]
            rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for i, c in enumerate(cores):
                rr[c.x][c.y] = [x.buffer_address(), x.buffer_address(), w.buffer_address(), self.base.ones.buffer_address(), i]
                rw[c.x][c.y] = [i, out.buffer_address(), out.buffer_address()] + nocs + [0]
            defs = [("AD_SROW", str(row0 + m)), ("AD_OROW", str(row0 + m))]

            def kd(src, ct, rt, cfg, crs=crs, defs=defs):
                return ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                             core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg, defines=defs)
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
            utd = [ttnn.UnpackToDestMode.Default] * 64
            cbs = []
            for i, (nt, f32, u) in _cbs(self.per, False).items():
                if i == 0 and x32:
                    f32 = 1
                if u:
                    utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
                ps = 4096 if f32 else 2048
                cbs.append(ttnn.CBDescriptor(total_size=ps * nt, core_ranges=crs, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32 if f32 else ttnn.bfloat16, page_size=ps)]))
            cc.unpack_to_dest_mode = utd
            kernels = [kd("addn_reader.cpp", [self.per, 0, int(x32)] + acc(x, x, w, self.base.ones), rr, ttnn.ReaderConfigDescriptor()),
                       kd("addn_writer.cpp", [self.per, self.nc, 0] + acc(out, out), rw, ttnn.WriterConfigDescriptor()),
                       kd("addn_compute.cpp", [_bits(1.0 / self.dim), _bits(eps), 0], [], cc)]
            sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0)]
            parts.append((kernels, cbs, [x, w, self.base.ones, out], sems))
        launch(parts)
        return out
