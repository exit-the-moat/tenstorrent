"""ink2 S114: BiasPF, the local-visit attention bias of a PREFILL chunk in one program (kernels/bpf_*), instead of the
table matmul + permute + row-major layout + band gather.
- Per job (head h, query tile qt): Tab = raug rows (32 tokens: [r (16) | sink | 1 | 0]) @ Prev (32 x XT*32, static per
  layer), one bf16 table row per token over a REVERSED distance axis: column X <-> d = XOFF - X.
  - rows 0..15: P[c, d] for 0 <= d < WIN (else 0);
  - row 17 ("1"): -1e30 outside [0, WIN);
  - column XS: the sink (row 16 = 1).
- The bias tile of key tile kt with base distance D (Toeplitz: ring slots and chunk keys at p0 % 32 == 0) is the relative
  shift Tab[i][XOFF - D - i + j]: row-wise contiguous runs, copied by the writer RISC.
- The values are the table's (the same bf16 matmul as ink_prefill's tbl = raug @ paug); masked keys get the mask row's
  value. Output: the SDPA attn_mask [1, NH, mb, ST*32] bf16 for query tiles qt0 .. qt0 + mb/32."""
import os
import struct
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bf16_bits(x):
    b = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF   # round to nearest even


class BiasPF:
    def __init__(self, mesh, win, drel):
        self.mesh, self.win, self.drel = mesh, win, drel
        self.XOFF = win + 63                   # d = XOFF - X; X in [0, win + 95] covers d in [-32, win + 63]
        self.XS = win + 96                     # the sink column
        self.XT = -(-(self.XS + 1) // 32)
        self.DMAX = win + 31
        self.MV = _bf16_bits(-1.0e30)
        g = mesh.compute_with_storage_grid_size()
        self.pool = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        self._prev = {}
        self.JMAX, self.NKMAX = 16, 128   # runtime-arg lengths are fixed: a cached program keeps its argument count

    def prev(self, key, Pf):
        """Pf: callable -> host P [DREL, >= win] (distances 0 .. win-1), only called on a cache miss. Returns the device
        table [1, 1, 32, 2*XT*32] bf16: Prev0 | Prev1 (Prev1[:, X] = Prev0[:, X + 1], for 32-bit aligned row copies)."""
        t = self._prev.get(key)
        if t is None:
            P = Pf()
            W = self.XT * 32
            h = torch.zeros(32, W)
            X = torch.arange(W)
            d = self.XOFF - X
            ok = (d >= 0) & (d < self.win) & (X <= self.XOFF + 32)
            dv = d.clamp(0, self.win - 1)
            h[:self.drel] = torch.where(ok.reshape(1, -1), P[:self.drel, :self.win][:, dv], torch.zeros(1, W))
            h[self.drel + 1] = torch.where(ok, torch.zeros(W), torch.full((W,), -1.0e30))
            h[:, self.XS] = 0.0
            h[self.drel, self.XS] = 1.0
            h[self.drel + 1, self.XS:] = 0.0
            h[self.drel + 1, self.XS + 1:] = -1.0e30
            h1 = torch.zeros_like(h)
            h1[:, :-1] = h[:, 1:]
            t = ttnn.from_torch(torch.cat([h, h1], 1).reshape(1, 1, 32, 2 * W), dtype=ttnn.bfloat16,
                                layout=ttnn.TILE_LAYOUT, device=self.mesh)
            self._prev[key] = (t, P)
        return t[0]

    def tiles(self, p0, n, M, A, St):
        """key-tile words of a local visit: [ring 0..A) | sink block | chunk (M) | pad]."""
        AT, NK, KO = A // 32, St, (A + 32) // 32
        words = []
        enc = lambda typ, D0=0, ncol=0: (typ << 28) | (ncol << 20) | ((D0 + (1 << 19)) & 0xFFFFF)  # noqa: E731
        for kt in range(NK):
            if kt < AT:   # ring slots s = 32 kt ..: position kp(s) (valid if the slot holds a token: p0 >= win or s < p0)
                s = kt * 32
                if p0 < self.win and s >= p0:
                    words.append(enc(1))
                    continue
                kp = p0 - 1 - ((p0 - 1 - s) % self.win)
                words.append(enc(0, p0 - kp))
            elif kt == AT:
                words.append(enc(2))
            elif kt - KO < M // 32:
                t = kt - KO
                if t * 32 >= n:
                    words.append(enc(1))
                elif t * 32 + 32 > n:
                    words.append(enc(3, -t * 32, n - t * 32))
                else:
                    words.append(enc(0, -t * 32))
            else:
                words.append(enc(1))
        return words

    def __call__(self, raug, prev, cp, A, M, NK, NH, qt0, QT, out=None, pool=None):
        """S118: the key-tile words come from the chunk-params tensor cp (p0, n) inside the writer (tiles() is the host
        version, kept for checks); A, M and NK (= St / 32) are shape-level."""
        from ink_crs import rect_crs
        pool = pool or self.pool
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NH, QT * 32, NK * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                 self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        jobs = [(h, qt) for qt in range(qt0, qt0 + QT) for h in range(NH)]
        per = -(-len(jobs) // len(pool))
        nc = -(-len(jobs) // per)
        cores = pool[:nc]
        crs = rect_crs(cores)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            mine = jobs[i * per:(i + 1) * per]
            assert len(mine) <= self.JMAX
            enc = [(h << 8) | qt for (h, qt) in mine] + [0] * (self.JMAX - len(mine))   # fixed lengths (program cache)
            rr[c.x][c.y] = [raug.buffer_address(), prev.buffer_address(), len(mine)] + enc
            rw[c.x][c.y] = [out.buffer_address(), qt0, QT, NK, self.MV, len(mine)] + enc + [cp.buffer_address()]
            rc[c.x][c.y] = [len(mine)]
        dfs = [(x, "1") for x in os.environ.get("INK_BPF_DEFS", "").split(",") if x]   # profiling switches (BPF_NOCOPY, BPF_NOWRITE)
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg, defines=dfs if src == "bpf_writer.cpp" else [])
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        X2 = 2 * self.XT
        kernels = [kd("bpf_reader.cpp", [X2] + acc(raug, prev), rr, ttnn.ReaderConfigDescriptor()),
                   kd("bpf_writer.cpp", [self.XT, self.XOFF, self.XS, self.DMAX, A // 32, M // 32, self.win] + acc(out, cp), rw,
                      ttnn.WriterConfigDescriptor()),
                   kd("bpf_compute.cpp", [X2], rc, cc)]
        B16 = ttnn.bfloat16
        cb = lambda i, n, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=B16, page_size=page)])
        cbs = [cb(0, 1, 2048), cb(1, X2, 2048), cb(2, 1, 32 * 2048), cb(3, 1, 4 * 2048), cb(4, 1, 2048),
               cb(16, X2, 2048)]
        ttnn.generic_op([raug, prev, cp, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out
