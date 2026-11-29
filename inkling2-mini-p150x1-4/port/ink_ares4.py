"""ink2: attention-residual read with the source rms inside (kernels/ares4_* + ares2_writer): out[j] = sum_i softmax_i(q_j .
s_i) s_i with s_i = x_i * rsqrt(mean(x_i^2) + eps) computed in the kernel from the RAW bf16 source rows x_i [1,1,1,H]
(n <= 8), k <= 4 pre-scaled bf16 queries q [1,1,k,H]; out fp32 [1,1,k,H] (or k rows with split). Replaces the per-source
rms programs (addn) + ARes2. One tile set A per core (rows 0..k-1 = q, rows 8+i = x_i): sum_t A_t A_t^T gives the scores
and the squared norms in one tile; the partials are exchanged between the NC cores like ARes2."""
import os, struct
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class ARes4:
    def __init__(self, mesh, dim=2304, n_cores=8, row=0, eps=1e-6):
        nt = dim // 32
        assert nt % n_cores == 0
        self.mesh, self.dim, self.nc, self.per, self.eps = mesh, dim, n_cores, nt // n_cores, eps
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % g.x, row + i // g.x) for i in range(n_cores)]
        from ink_crs import rect_crs
        self.crs = rect_crs(self.cores)
        self.noc = [mesh.worker_core_from_logical_core(c) for c in self.cores]
        up = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh)  # noqa: E731
        self.ones = up(torch.ones(32, 32), ttnn.bfloat16)
        # layout in the A tiles: source i at row 2i (rows 0..14), query j at row 2j + 1 (rows 1..7): all of G in face 0
        dm = torch.zeros(32, 32)
        for i in range(8):
            dm[2 * i, 2 * i] = 1.0
        self.dm = up(dm, ttnn.float32)
        self._dm_host = dm
        pm = torch.zeros(32, 32)
        for j in range(4):
            pm[j, 2 * j + 1] = 1.0
        self.pm = up(pm, ttnn.bfloat16)
        self._pm_host = pm
        self._mk_host = {}
        self.masks = {}
        for k in range(1, 5):
            for n in range(1, 9):
                mk = torch.full((32, 32), -1e30)
                rk = torch.zeros(32, 32)
                for j in range(k):
                    for i in range(n):
                        mk[2 * j + 1, 2 * i] = 0.0
                    rk[2 * j + 1] = 1.0
                for r in range(32):                              # other rows stay finite (zeroed by the row mask)
                    if not rk[r].any():
                        mk[r, 0] = 0.0
                self.masks[(k, n)] = (up(mk, ttnn.float32), up(rk, ttnn.float32))
                self._mk_host[(k, n)] = (mk, rk)
        self._qpad = {}
        self._cst = {}

    def consts(self, k, n):
        """(fp32 [mask, rowmask, Dm], bf16 [ones, Pm]) as L1-sharded tensors with one copy per core (local reads)."""
        key = (k, n)
        if key not in self._cst:
            mk, rk = self._mk_host[key]
            f = torch.cat([mk, rk, self._dm_host], 0)                      # [96, 32]
            sel = torch.zeros(4, 32, 32)
            for j in range(4):
                sel[j, 0, j] = 1.0                                       # Sel_j: row 0 <- row j
            b = torch.cat([torch.ones(32, 32), self._pm_host, sel.reshape(128, 32)], 0)   # [192, 32]
            def shard(t, dt):
                mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                       ttnn.ShardSpec(self.crs, [t.shape[0], 32], ttnn.ShardOrientation.ROW_MAJOR))
                rep = t.reshape(1, 1, -1, 32).repeat(1, 1, self.nc, 1)
                return ttnn.from_torch(rep, dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=mc)
            if os.environ.get("INK_A4_CSTSHARE", "1") == "1":   # bsfp4 S29: the bf16 half (ones, Pm, Sel) is the same for every (k, n): one shard
                if getattr(self, "_cstb", None) is None:
                    self._cstb = shard(b, ttnn.bfloat16)
                self._cst[key] = (shard(f, ttnn.float32), self._cstb)
            else:
                self._cst[key] = (shard(f, ttnn.float32), shard(b, ttnn.bfloat16))
        return self._cst[key]

    def consts_dram(self, k, n):
        """S32b: [mask, rowmask, Dm] once per core in DRAM (pages 3i .. 3i+2 for core i): no shared hot pages."""
        if not hasattr(self, "_cdr"):
            self._cdr = {}
        e = self._cdr.get((k, n))
        if e is None:
            mk, rk = self._mk_host[(k, n)]
            f = torch.cat([mk, rk, self._dm_host], 0).reshape(1, 1, 96, 32).repeat(1, 1, self.nc, 1)
            e = ttnn.from_torch(f, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh)
            self._cdr[(k, n)] = e
        return e

    def consts_bf(self, k, n):
        """S32: only the bf16 shard [ones, Pm, Sel_0..3] (independent of (k, n)); with INK_A4_CDRAM the fp32 part is
        read from the DRAM tiles. One shard per instance for every (k, n)."""
        if not hasattr(self, "_cbf"):
            self._cbf = {}
        e = self._cbf.get((k, n))
        if e is None:
            if True:
                sel = torch.zeros(4, 32, 32)
                for j in range(4):
                    sel[j, 0, j] = 1.0
                b = torch.cat([torch.ones(32, 32), self._pm_host, sel.reshape(128, 32)], 0)   # [192, 32]
                if getattr(self, "_bf_one", None) is None:
                    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                           ttnn.ShardSpec(self.crs, [192, 32], ttnn.ShardOrientation.ROW_MAJOR))
                    self._bf_one = ttnn.from_torch(b.reshape(1, 1, -1, 32).repeat(1, 1, self.nc, 1), dtype=ttnn.bfloat16,
                                                   layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=mc)
                e = self._bf_one   # one shard for every (k, n): the data does not depend on them
            self._cbf[(k, n)] = e
        return e

    def qpad(self, q):
        """zero-padded copy of the (static) query tensor: rows 8.. of the A tiles must be zero before the sources go in."""
        e = self._qpad.get(id(q))
        if e is None:
            k = q.shape[-2]
            qd = (ttnn.get_device_tensors(q)[0] if hasattr(self.mesh, "get_num_devices") and self.mesh.get_num_devices() > 1
                  else q)   # replicated on a mesh: one device copy
            t = ttnn.to_torch(qd).float().reshape(1, 1, -1, self.dim)[:, :, :k]
            p = torch.zeros(1, 1, 32, self.dim)
            for j in range(k):
                p[:, :, 2 * j + 1] = t[:, :, j]
            e = (q, ttnn.from_torch(p, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh))
            self._qpad[id(q)] = e
        return e[1]

    def __call__(self, q, srcs, split=False, norm=None, out_mc=None):
        from ink_hnorm import launch
        k, c, ios, sems, res = self.build(q, srcs, split, norm, out_mc)
        launch([(k, c, ios, sems)])
        return res

    def build(self, q, srcs, split=False, norm=None, out_mc=None, wait=None, signal=None, srow=None, outs_m=None, rtrow=False,
              crs=None):
        """norm: list of k fp32 weight rows [1, H] (or one tensor for k = 1): out_j = bf16(RMSNorm(out_j) * w_j);
        out_mc: memory config of the (bf16) output(s)."""
        k, n = q.shape[-2], len(srcs)
        split = (split or srow is not None) and k > 1   # S53: M-row mode writes one output per query
        assert 1 <= k <= 4 and 1 <= n <= 8 and all(s.dtype in (ttnn.bfloat16, ttnn.float32) for s in srcs)
        m32 = sum(1 << i for i, s in enumerate(srcs) if s.dtype == ttnn.float32)
        qp = self.qpad(q)
        if norm is not None and not isinstance(norm, (list, tuple)):
            norm = [norm]
        nk = len(norm) if norm is not None else 0
        assert nk in (0, k) and (nk == 0 or k == 1 or split)
        odt = ttnn.bfloat16 if nk else ttnn.float32
        mk, rk = self.masks[(k, n)]
        cdram = os.environ.get("INK_A4_CDRAM", "0") == "1"   # S32 (opt-in: frees ~320 KB L1, +0.03 ms decode): masks / Dm from DRAM, no per-(k, n) fp32 L1 shard
        cf, cbt = (self.consts_dram(k, n), self.consts_bf(k, n)) if cdram else self.consts(k, n)
        alloc = lambda rows: ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows, self.dim]), odt, ttnn.TILE_LAYOUT,  # noqa: E731
                                                            self.mesh, out_mc or ttnn.DRAM_MEMORY_CONFIG)
        outs = list(outs_m) if srow is not None else ([alloc(1) for _ in range(k)] if split else [alloc(k)])
        out = outs[0]
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        nocs = [v for c in self.noc for v in (c.x, c.y)]
        rr, rw = {}, {}   # S67: python dicts first (ARes4M merges the parts' args), RuntimeArgs below
        for i, c in enumerate(self.cores):
            rr[(c.x, c.y)] = [i, qp.buffer_address(), cf.buffer_address(), rk.buffer_address(), cbt.buffer_address(),
                            self.dm.buffer_address(), self.pm.buffer_address(), n, m32] + [s.buffer_address() for s in srcs] + [0] * (8 - n) + \
                [w.buffer_address() for w in (norm or [])]
            rw[(c.x, c.y)] = [i] + nocs + [o.buffer_address() for o in outs] + [n, m32] + [s.buffer_address() for s in srcs[(n + 1) // 2:]] + [0] * (4 - (n - (n + 1) // 2)) + \
                (list(wait) if wait else [0, 0]) + ([signal[0], len(signal[1])] + [v for c_ in signal[1] for v in
                 (lambda n_: (n_.x, n_.y))(self.mesh.worker_core_from_logical_core(c_))] if signal else [0, 0])
        defs = [("A4_ZONES", "1")] if os.environ.get("A4_ZONES") == "1" else []
        dr, dw = [], []   # per-kernel extra defines (S67: the runtime row's arg index)
        if srow is not None and rtrow:   # S67: the row as the last runtime arg (one binary for all rows)
            ir, iw = len(next(iter(rr.values()))), len(next(iter(rw.values())))
            for c_ in rr:
                rr[c_] = rr[c_] + [srow]
                rw[c_] = rw[c_] + [srow]
            dr, dw = [("A4_RTROW", str(ir))], [("A4_RTROW", str(iw))]
        elif srow is not None:   # S53: token row srow of [1,1,32,H] sources -> row srow of the [1,1,32,H] outputs
            defs += [("A4_SROW", str(srow)), ("A4_OROW", str(srow))]
        if os.environ.get("INK_A4_ZRED", "1") == "1":   # S33 (default on): Z by an SFPU row reduce, no A4zcoef stage
            defs.append(("A4_ZRED", "1"))
        if cdram:
            defs.append(("A4_CDRAM", "1"))
        self._rt_py = (rr, rw)
        rr_t, rw_t = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for (x_, y_), v_ in rr.items():
            rr_t[x_][y_] = v_
        for (x_, y_), v_ in rw.items():
            rw_t[x_][y_] = v_
        rr, rw = rr_t, rw_t
        kcrs = crs if crs is not None else self.crs
        self._kspec = []
        def kd(src, ct, rt, cfg, extra=()):
            self._kspec.append((src, ct, cfg, defs + list(extra)))
            return ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=kcrs,
                compile_time_args=ct, runtime_args=rt, config=cfg, defines=defs + list(extra))
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in (3, 4, 7, 8, 13, 14, 15, 18):   # (21 W: FPU dest-reuse srcB, not copy-read)                   # fp32 CBs read by copy_tile (never matmul inputs)
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        P = self.per
        # id: (pages, fp32)   1 A, 2 staging, 3 mask, 4 rowmask, 5 ones, 6 partial, 7 gather, 8 G, 9 G*Dm, 10 E (matmul),
        # 11 C, 12 split scratch (writer), 13 Dm, 14 R, 15 E (copy), 16 out, 18 1/Z
        spec = {1: (P, 0), 3: (1, 1), 4: (1, 1), 5: (1, 0), 6: (1, 1), 7: (self.nc, 1), 8: (1, 1), 9: (1, 1),
                10: (1, 1), 11: (1, 1), 12: (1, 1), 13: (1, 1), 14: (1, 1), 15: (1, 1), 16: (P, 1), 17: (1, 0), 18: (1, 1), 19: (1, 1)}
        uni = int(os.environ.get("INK_A4UNI", "1") == "1" and m32 != 0)   # S22 (INK_A4UNI=0: the two-set path)
        if m32:
            spec[20] = (P, 1)
        if uni:
            spec[27] = (P, 1)
        if nk:   # 21 W rows (copy), 22 G (matmul), 23 (C G) * C, 24 C_n; bf16 output / split scratch
            spec.update({21: (nk * P, 1), 22: (1, 1), 23: (1, 1), 24: (1, 1), 16: ((k if split else 1) * P, 0)})
        if split:   # 25 Sel_0..3 (bf16), 26 C_j (fp32), outputs j-major
            spec.update({25: (4, 0), 26: (k, 1)})
            spec[16] = (k * P, 0 if nk else 1)
        if srow is not None:
            spec[29] = (P, 0)   # S53: staging for odd bf16 rows (128 B per source x tile)
        cbs = []
        for i, (nt, f32) in spec.items():
            ps = 4096 if f32 else 2048
            size = (8 * P * 128) if nt is None else ps * nt
            cbs.append(ttnn.CBDescriptor(total_size=size, core_ranges=kcrs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32 if f32 else ttnn.bfloat16,
                                        page_size=size if nt is None else ps)]))
        kernels = [kd("ares4_reader.cpp", [P, 0, 0, nk, k if split else 0] + acc(qp, srcs[0], mk, self.ones), rr, ttnn.ReaderConfigDescriptor(), dr),
                   kd("ares4_writer.cpp", [P, self.nc, k, int(split), 0, 0, 2048 if nk else 4096] + acc(out, srcs[0]), rw, ttnn.WriterConfigDescriptor(), dw),
                   kd("ares4_compute.cpp", [P, self.nc, _bits(1.0 / self.dim), _bits(self.eps), int(m32 != 0), int(nk > 0), k if split else 0, uni], [], cc)]
        assert wait is None or (n >= 2 and wait[0] not in (0, 1, 2))   # the writer reads the last source
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=kcrs, initial_value=0) for i in ((0, 1, 2) + ((wait[0],) if wait else ()))]
        ios = [qp] + list(srcs) + [mk, rk, self.ones, self.dm, self.pm, cf, cbt] + list(norm or []) + outs
        return kernels, cbs, ios, sems, (outs if split else out)
