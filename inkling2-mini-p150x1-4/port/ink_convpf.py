"""ink2 S124: ConvPF, the causal 4-tap depthwise conv of a prefill chunk (the hidden-state convs, C = 2304) as one
program (kernels/cpf_*), instead of the shift matmuls + mul / addcmul + history matmuls (~10 ops, 3.5 ms per conv at
M = 2048, traced).
out_t = w3 * x_t + w2 * x_{t-1} + w1 * x_{t-2} + w0 * x_{t-3} per channel (taps fp32, split hi + lo bf16: exact
products); the row shifts are aligned NOC copies; the history rows x_{-1..-3} come from st.hist (or, on a row split, a
halo from the previous shard) and are rewritten from rows n-1..n-3 (upd).
Row-split ready: M is taken from x; n from the chunk-params tensor or n_ovr."""
import os
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class ConvPF:
    def __init__(self, mesh):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        self.pool = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        self._dg = {}
        self.CMAX = 4

    def diag(self, key, tapsf, ident=False):
        """tapsf: callable -> host taps [4, C] fp32 (taps[3] = current). Device [1, 1, XW*8*32, 32] bf16, page
        c*8 + 2k + (0 hi | 1 lo) = diag of w_{3-k}[32c .. 32c+31] (lag k)."""
        t = self._dg.get((key, ident))
        if t is None:
            w = tapsf()
            if isinstance(w, (list, tuple)) and len(w) > 1:   # S134: per-card taps (mesh): one table per card, sharded
                parts = [self._diag_host(x.float(), ident) for x in w]
                t = ttnn.from_torch(torch.cat(parts, 0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                    mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))
                self._dg[(key, ident)] = t
                return t
            w = (w[0] if isinstance(w, (list, tuple)) else w).float()
            t = ttnn.from_torch(self._diag_host(w, ident), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh)
            self._dg[(key, ident)] = t
        return t

    def _diag_host(self, w, ident):
        """[1, 1, XW*NW*32, 32] host diag table of one card's taps w [4, C]."""
        if True:
            C = w.shape[1]
            XW = C // 32
            D = torch.zeros(XW, 9 if ident else 8, 32, 32)   # S132: + the identity (DYN's + x term)
            e = torch.arange(32)
            for k in range(4):
                wk = w[3 - k].reshape(XW, 32)
                hi = wk.bfloat16().float()
                lo = (wk - hi).bfloat16().float()
                D[:, 2 * k, e, e] = hi
                D[:, 2 * k + 1, e, e] = lo
            if ident:
                D[:, 8, e, e] = 1.0
            return D.reshape(1, 1, -1, 32)

    def __call__(self, x, hist, dg, cp, n_ovr=0, upd=True, out=None, pool=None, dyn=None):
        """S132: dyn = the global visits' per-token taps [1,1,M,32] bf16 (h*4 + lag): out = (sum_k x_{t-k} * (w_k +
        dyn_k) + x) / 3 (dg from diag(..., ident=True) with the STATIC taps)."""
        pool = pool or self.pool
        M, C = int(x.padded_shape[-2]), int(x.padded_shape[-1])
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                                 ttnn.DRAM_MEMORY_CONFIG)
        st = self._static(M, C, bool(upd), len(pool), pool, x, dg, hist[0], cp, out, dyn)
        h1, h2, h3 = hist
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        xa, da, ca, oa = x.buffer_address(), dg.buffer_address(), cp.buffer_address(), out.buffer_address()
        ha = [h1.buffer_address(), h2.buffer_address(), h3.buffer_address()]
        for (cx, cy, nm, pad) in st["cores"]:
            rr[cx][cy] = [xa, da] + ha + [ca, n_ovr, nm] + pad + [dyn.buffer_address() if dyn is not None else 0]
            rw[cx][cy] = [oa, nm] + pad
            rc[cx][cy] = [nm]
        kd = lambda src, a, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=st["crs"],
            compile_time_args=a, runtime_args=rt, config=cfg)
        kernels = [kd("cpf_reader.cpp", st["ctr"], rr, ttnn.ReaderConfigDescriptor()),
                   kd("cpf_writer.cpp", st["ctw"], rw, ttnn.WriterConfigDescriptor()),
                   kd("cpf_compute.cpp", st["ctc"], rc, st["cc"])]
        ttnn.generic_op([x, dg, h1, h2, h3, cp] + ([dyn] if dyn is not None else []) + [out],
                        ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=st["cbs"]))
        return out

    def _static(self, M, C, upd, npool, pool, x, dg, h1, cp, out, dyn=None):
        """S124b: everything that depends only on the shape, cached (the untraced host cost per call was ~1 ms)."""
        key = (M, C, upd, npool, dyn is not None, tuple(str(t.memory_config().buffer_type) for t in (x, dg, h1, cp, out)))
        st = self._st.get(key) if hasattr(self, "_st") else None
        if st is not None:
            return st
        from ink_crs import rect_crs
        MT, XW = M // 32, C // 32
        per = -(-XW // npool)
        assert per <= self.CMAX
        nc = -(-XW // per)
        cores = pool[:nc]
        crs = rect_crs(cores)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        cl = []
        for i, c in enumerate(cores):
            mine = list(range(i * per, min(XW, (i + 1) * per)))
            cl.append((c.x, c.y, len(mine), mine + [0] * (self.CMAX - len(mine))))
        B16 = ttnn.bfloat16
        cb = lambda i, n, page=2048: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=B16, page_size=page)])
        import struct
        dy = 1 if dyn is not None else 0
        c3 = struct.unpack("<I", struct.pack("<f", 1.0 / 3.0))[0]
        st = dict(cores=cl, crs=crs,
                  ctr=[MT, XW, 1 if upd else 0, dy] + acc(x, dg, h1, cp, dyn if dyn is not None else cp),
                  ctw=[MT, XW] + acc(out), ctc=[MT, dy, c3],
                  cc=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False),
                  cbs=[cb(0, 8), cb(1, 9 if dyn is not None else 8), cb(2, 1, 4 * 2048), cb(3, 1, 128), cb(16, 4)]
                  + ([cb(4, 4)] if dyn is not None else []))
        if not hasattr(self, "_st"):
            self._st = {}
        self._st[key] = st
        return st
