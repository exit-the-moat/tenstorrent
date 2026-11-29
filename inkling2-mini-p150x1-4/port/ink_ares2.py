"""ink2: fused attention-residual read for one token (kernels/ares2_*): out[j] = sum_i softmax_i(q_j . s_i) s_i over n
<= 8 bf16 rms rows s_i [1,1,1,H] and k <= 4 pre-scaled bf16 queries q [1,1,k,H]; out fp32 [1,1,k,H]. NC = 8 cores x 9 tiles
(H = 2304), partial scores exchanged between the cores (addn pattern). Replaces stackr + matmul + softmax + matmul."""
import os
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class ARes2:
    def __init__(self, mesh, dim=2304, n_cores=8, row=0):
        nt = dim // 32
        assert nt % n_cores == 0
        self.mesh, self.dim, self.nc, self.per = mesh, dim, n_cores, nt // n_cores
        self.cores = [ttnn.CoreCoord(i, row) for i in range(n_cores)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.cores[0], self.cores[-1])])
        self.noc = [mesh.worker_core_from_logical_core(c) for c in self.cores]
        up = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh)  # noqa: E731
        self.ones = up(torch.ones(32, 32), ttnn.bfloat16)
        self.masks = {}
        for k in range(1, 5):
            for n in range(1, 9):
                mk = torch.full((32, 32), -1e30)
                mk[:k, :n] = 0.0
                mk[k:, 0] = 0.0                                  # padding rows stay finite (zeroed by the row mask)
                rk = torch.zeros(32, 32)
                rk[:k] = 1.0
                self.masks[(k, n)] = (up(mk, ttnn.float32), up(rk, ttnn.float32))

    def __call__(self, q, srcs, split=False):
        from ink_hnorm import launch
        k, c, ios, sems, res = self.build(q, srcs, split)
        launch([(k, c, ios, sems)])
        return res

    def build(self, q, srcs, split=False):
        """split: return k tensors [1,1,1,H] (query j's row) instead of one [1,1,k,H]."""
        k, n = q.shape[-2], len(srcs)
        split = split and k > 1
        assert 1 <= k <= 4 and 1 <= n <= 8 and q.dtype == ttnn.bfloat16 and all(s.dtype == ttnn.bfloat16 for s in srcs)
        mk, rk = self.masks[(k, n)]
        alloc = lambda rows: ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows, self.dim]), ttnn.float32, ttnn.TILE_LAYOUT,  # noqa: E731
                                                            self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        outs = [alloc(1) for _ in range(k)] if split else [alloc(k)]
        out = outs[0]
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        nocs = [v for c in self.noc for v in (c.x, c.y)]
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores):
            rr[c.x][c.y] = [i, q.buffer_address(), mk.buffer_address(), rk.buffer_address(), self.ones.buffer_address()] + \
                [s.buffer_address() for s in srcs]
            rw[c.x][c.y] = [i] + nocs + [o.buffer_address() for o in outs]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in (3, 4, 7, 9, 10):                                # fp32 CBs read by copy_tile: exact
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        P = self.per
        spec = {0: (P, 0), 1: (P, 0), 2: (None, 0), 3: (1, 1), 4: (1, 1), 5: (1, 0), 6: (1, 1), 7: (self.nc, 1), 8: (1, 1),
                9: (1, 1), 10: (1, 1), 11: (1, 1), 12: (k * P if split else 1, 1), 16: (P, 1)}
        cbs = []
        for i, (nt, f32) in spec.items():
            ps = 4096 if f32 else 2048
            size = (8 * P * 128) if nt is None else ps * nt
            cbs.append(ttnn.CBDescriptor(total_size=size, core_ranges=self.crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32 if f32 else ttnn.bfloat16,
                                        page_size=size if nt is None else ps)]))
        kernels = [kd("ares2_reader.cpp", [P, n] + acc(q, srcs[0], mk, rk, self.ones), rr, ttnn.ReaderConfigDescriptor()),
                   kd("ares2_writer.cpp", [P, self.nc, k, int(split)] + acc(out), rw, ttnn.WriterConfigDescriptor()),
                   kd("ares2_compute.cpp", [P, self.nc], [], cc)]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.crs, initial_value=0)]
        ios = [q] + list(srcs) + [mk, rk, self.ones] + outs
        return kernels, cbs, ios, sems, (outs if split else out)
