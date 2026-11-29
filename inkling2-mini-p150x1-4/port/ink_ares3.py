"""ink2: attention-residual read with the source norms inside (kernels/ares3_*): out[j] = sum_i softmax_i(q_j . rms(s_i))
rms(s_i) for n <= 8 raw source rows s_i [1,1,1,H] (bf16 and/or fp32; rms = unweighted RMSNorm, computed in the kernel from
the sources' Gram diagonal) and k <= 4 pre-scaled bf16 queries. Optional `norm=(w, eps)` (k = 1): the output goes
through the weighted RMSNorm and is written bf16 (replaces the following wnorm). Replaces rms programs + ares2 (+ wnorm)."""
import os, struct
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class ARes3:
    def __init__(self, mesh, dim=2304, n_cores=8, eps=1e-6):
        nt = dim // 32
        assert nt % n_cores == 0
        self.mesh, self.dim, self.nc, self.per, self.eps = mesh, dim, n_cores, nt // n_cores, eps
        self.cores = [ttnn.CoreCoord(i, 0) for i in range(n_cores)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.cores[0], self.cores[-1])])
        self.noc = [mesh.worker_core_from_logical_core(c) for c in self.cores]
        up = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh)  # noqa: E731
        self.ones = up(torch.ones(32, 32), ttnn.bfloat16)
        e16 = torch.zeros(32, 32); e16[16:, :16] = torch.eye(16)
        self.eye = up(e16, ttnn.float32)                                  # 1 at (16+i, i): the Gram diagonal
        shm = torch.zeros(32, 32); shm[:16, 16:] = torch.eye(16)
        self.shift = up(shm, ttnn.float32)                                # 1 at (i, 16+i): W into the Gram rows' columns
        self.masks = {}
        for k in range(1, 5):
            for n in range(1, 9):
                mk = torch.full((32, 32), -1e30)
                mk[:k, :n] = 0.0
                mk[k:, 0] = 0.0
                rk = torch.zeros(32, 32)
                rk[:k] = 1.0
                self.masks[(k, n)] = (up(mk, ttnn.float32), up(rk, ttnn.float32))

    def __call__(self, q, srcs, split=False, norm=None, out_mc=None):
        k, n = q.shape[-2], len(srcs)
        split = split and k > 1
        assert 1 <= k <= 4 and 1 <= n <= 8 and q.dtype == ttnn.bfloat16 and not (norm is not None and k != 1)
        s16 = [s for s in srcs if s.dtype == ttnn.bfloat16]
        s32 = [s for s in srcs if s.dtype == ttnn.float32]
        assert len(s16) + len(s32) == n
        mk, rk = self.masks[(k, n)]
        wt, neps = (norm if norm is not None else (self.eye, 0.0))
        odt = ttnn.bfloat16 if norm is not None else ttnn.float32
        alloc = lambda rows: ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows, self.dim]), odt, ttnn.TILE_LAYOUT,  # noqa: E731
                                                            self.mesh, out_mc or ttnn.DRAM_MEMORY_CONFIG)
        outs = [alloc(1) for _ in range(k)] if split else [alloc(k)]
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        nocs = [v for c in self.noc for v in (c.x, c.y)]
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores):
            rr[c.x][c.y] = [i, q.buffer_address(), mk.buffer_address(), rk.buffer_address(), self.ones.buffer_address(),
                            self.eye.buffer_address(), wt.buffer_address(), self.shift.buffer_address()] + [s.buffer_address() for s in s16 + s32]
            rw[c.x][c.y] = [i] + nocs + [o.buffer_address() for o in outs]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in (3, 4, 7, 9, 10, 14, 15, 17, 18, 19):              # fp32 CBs read by copy_tile (not the matmul inputs)
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        P, NC = self.per, self.nc
        F, B = 1, 0
        nrm = norm is not None
        spec = {0: (P, B), 1: (P, B), 2: (None, B), 3: (1, F), 4: (1, F), 5: (1, B), 6: (1, F), 7: (NC, F), 8: (1, F),
                9: (1, F), 10: (1, F), 11: (1, F), 12: (P, F), 13: (P, F), 14: (1, F), 15: (P if nrm else 1, F),
                16: (P, B if nrm else F), 17: (1, F), 18: (1, F), 19: (1, F), 20: (1, F), 21: (1, F), 22: (1, F), 23: (1, F),
                24: (1, F), 25: (k * P if split else 1, F), 26: (1, F)}
        cbs = []
        for i, (nt, f32) in spec.items():
            ps = 4096 if f32 else 2048
            size = max(128, len(s16) * P * 128) if nt is None else ps * nt
            cbs.append(ttnn.CBDescriptor(total_size=size, core_ranges=self.crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32 if f32 else ttnn.bfloat16,
                                        page_size=size if nt is None else ps)]))
        b_rep = s16[0] if s16 else q
        f_rep = s32[0] if s32 else mk
        kernels = [kd("ares3_reader.cpp", [P, len(s16), len(s32), int(norm is not None)] + acc(q, b_rep, f_rep, mk, self.ones), rr,
                      ttnn.ReaderConfigDescriptor()),
                   kd("ares3_writer.cpp", [P, NC, k, int(split), int(norm is not None)] + acc(outs[0]), rw, ttnn.WriterConfigDescriptor()),
                   kd("ares3_compute.cpp", [P, NC, len(s16), len(s32), int(norm is not None), _bits(1.0 / self.dim), _bits(self.eps),
                                            _bits(neps)], [], cc)]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.crs, initial_value=0)]
        ios = [q] + list(srcs) + [mk, rk, self.ones, self.eye, self.shift, wt] + outs
        uniq = []
        for t in ios:
            if all(t is not u for u in uniq):
                uniq.append(t)
        ttnn.generic_op(uniq, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return outs if split else outs[0]
