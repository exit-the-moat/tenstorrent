"""bsfp4 S56: HNormM, the per-head norms (ink_hnorm modes "l2" / "rms") for the M tokens of a speculation verify pass.
x = the M-row projection output [1, 1, M, *] bf16 TILE (rows = tokens, head h's W values from element 32 p0 + h W).
Each job is one 32-row tile set on its own core; job rows = a list of <= 32 (token, head) pairs in any order (the
consumer's layout), output [1, 1, 32, W] bf16 per job (empty rows zero). kernels/hnormm_reader.cpp gathers the rows;
the compute and writer are ink2's hnorm_compute.cpp / hnorm_writer.cpp unchanged. The plain row mode is bitwise equal to
the decode's packed flat mode (S56 probe), so every row is bitwise vs the one-token HNorm calls."""
import os
import struct
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class HNormM:
    def __init__(self, mesh):
        self.mesh = mesh
        mk = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)  # noqa: E731
        self.ones = mk(torch.ones(1, 1, 32, 32))
        self.masks, self._mk, self._sc = {}, mk, {}

    def mask(self, w):
        if w not in self.masks:
            m = torch.zeros(1, 1, 32, 32); m[..., :w] = 1
            self.masks[w] = self._mk(m)
        return self.masks[w]

    def scale_tile(self, scale, rows, W):
        """[1, 1, 32, W] fp32: row q = scale of head h_q (scale = [NH, W] host tensor or a [1,1,1,NH*W] device row);
        static per (scale, rows): built once."""
        key = (id(scale), tuple(rows), W)
        if key not in self._sc:
            sh = scale if isinstance(scale, torch.Tensor) else ttnn.to_torch(scale).float()
            sh = sh.reshape(-1, W)
            t = torch.zeros(1, 1, 32, W)
            for q, (_, h) in enumerate(rows):
                t[0, 0, q] = sh[h]
            self._sc[key] = (ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh), scale)
        return self._sc[key][0]

    @staticmethod
    def rows_by_token(M, NH, h0=0, h1=None):
        """(token, head) pairs in token-major order, split into jobs of <= 32 rows."""
        h1 = NH if h1 is None else h1
        pairs = [(t, h) for t in range(M) for h in range(h0, h1)]
        return [pairs[i:i + 32] for i in range(0, len(pairs), 32)]

    def __call__(self, mode, x, p, scale, W, rows_list, p0=0, cores=None, out_mc=None, split=None, cache=None, out=None, xrow0=0):
        kernels, cbs, uniq, outs = self.build(mode, x, p, scale, W, rows_list, p0, cores, out_mc, split, cache, out, xrow0=xrow0)
        ttnn.generic_op(uniq, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return outs

    @staticmethod
    def attdm_rows(M, NKV, NG, g0=0, g1=None):
        """ink2's AttD-M q / out layout (S47 4f8d6a1): kv group g owns row-tile g, row m * NG + j = token m, q head g NG + j."""
        g1 = NKV if g1 is None else g1
        assert M * NG <= 32
        return [[(m, g * NG + j) for m in range(M) for j in range(NG)] for g in range(g0, g1)]

    def attdm_q(self, mode, x, p, scale, M, NKV, NG, W=128, out=None, **kw):
        """S60: the q norms straight into the AttD-M layout [1, 1, NKV * 32, W] (one job per kv group, rows >= M NG zero)."""
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, NKV * 32, W]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                                 kw.pop("out_mc", None) or ttnn.L1_MEMORY_CONFIG)
        NT = (W + 31) // 32
        kw.setdefault("split", 4)   # S60 timing: 8 jobs (one per kv group), split 4 best (M=2/4/8: 31 / 31 / 32 us; 8: 38-40)
        self(mode, x, p, scale, W, self.attdm_rows(M, NKV, NG), out=(out, [g * NT for g in range(NKV)]), **kw)
        return out

    def build(self, mode, x, p, scale, W, rows_list, p0=0, cores=None, out_mc=None, split=None, cache=None, out=None, xrow0=0):
        """out = (tensor, [first page per job]): S60, the jobs write their tiles into one shared tensor (hnormm_rwriter)."""
        shared = out
        """mode "l2" (p = threshold, scale optional) | "rms" (p = eps); rows_list: one (token, head) list per job.
        split: cores per job (rows 32 / split each, ink2's hnorm_rwriter writes them; default 8 like the decode).
        cache = (cache [1, NH, SLOTS, W], pos tensor (uint32, the decode's), WIN (0 = global)): S57, the rows go straight
        into the cache at slot pos + t ((pos + t) % WIN) instead of outputs (kernels/hnormm_cwriter.cpp); returns [].
        Returns one [1, 1, 32, W] output per job."""
        split = split or int(os.environ.get("INK_HNM_SPLIT", "8"))
        c8 = cache is not None and cache[0].dtype == ttnn.bfloat8_b   # ink2 S130: BF8 cache rows, one writer core per job
        if c8:   # and every head's rows in one job (rows of adjacent slots share cache tiles): head-major regroup
            split = 1
            allr = sorted({r_ for rs_ in rows_list for r_ in rs_}, key=lambda r_: (r_[1], r_[0]))
            byh = {}
            for t_, h_ in allr:
                byh.setdefault(h_, []).append((t_, h_))
            rows_list, cur = [], []
            for h_ in sorted(byh):
                assert len(byh[h_]) <= 32
                if len(cur) + len(byh[h_]) > 32:
                    rows_list.append(cur)
                    cur = []
                cur = cur + byh[h_]
            if cur:
                rows_list.append(cur)
        assert 32 % split == 0
        NT = (W + 31) // 32
        has_m = W % 32 != 0
        m = self.mask(W % 32) if has_m else self.ones
        g = self.mesh.compute_with_storage_grid_size()
        cores = cores or [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(len(rows_list) * split)]
        rpc = 32 // split
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        kernels, cbs, ios, outs = [], [], [self.ones, x, m], []
        for ji, rows in enumerate(rows_list):
            assert len(rows) <= 32
            jc = cores[ji * split:(ji + 1) * split]
            from ink_crs import rect_crs
            crs = rect_crs(jc)
            s = self.scale_tile(scale, rows, W) if scale is not None else self.ones
            out = shared[0] if shared is not None else ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 32, W]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, out_mc or ttnn.L1_MEMORY_CONFIG)
            outs.append(out)
            rmap = [(t << 8) | h for (t, h) in rows] + [0xFFFF] * (32 - len(rows))
            rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for i, core in enumerate(jc):   # core i: rows [i rpc, (i + 1) rpc) of the job (the rest of its tiles zero)
                mine = [rmap[q] if i * rpc <= q < (i + 1) * rpc else 0xFFFF for q in range(32)]
                rr[core.x][core.y] = [x.buffer_address(), s.buffer_address(), self.ones.buffer_address(), m.buffer_address(), p0] + mine + [xrow0]
                if cache is not None:
                    rw[core.x][core.y] = [cache[0].buffer_address(), cache[1].buffer_address()] + mine
                else:
                    rw[core.x][core.y] = [out.buffer_address(), i * rpc, 32 if i == split - 1 else (i + 1) * rpc] +                         ([shared[1][ji]] if shared is not None else [])
            ct = ([NT, int(scale is not None), int(has_m), 0, _bits(p), 0] if mode == "l2" else
                  [NT, int(scale is not None), int(has_m), 1, _bits(1.0 / W), _bits(p)])
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
            utd = [ttnn.UnpackToDestMode.Default] * 64
            for i in (1, 24, 26):
                utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = utd
            kd = lambda src, ct_, rt, cfg, dfs=(): ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                compile_time_args=ct_, defines=list(dfs), runtime_args=rt, config=cfg)
            kernels += [
                kd("hnormm_reader.cpp", [NT, int(scale is not None), int(has_m), W] + acc(x, s, self.ones, m), rr, ttnn.ReaderConfigDescriptor()),
                (kd("hnormm_cwriter.cpp", [NT, cache[0].shape[-2] // 32, cache[2]] + acc(cache[0], cache[1]), rw,
                    ttnn.WriterConfigDescriptor(), [("HN_BF8", "1")] if c8 else []) if cache is not None else
                 kd("hnormm_rwriter.cpp" if shared is not None else "hnorm_rwriter.cpp", [NT] + acc(out), rw,
                    ttnn.WriterConfigDescriptor())),
                kd("hnorm_compute.cpp", ct, [], cc),
            ]
            cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                           format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
            cbs += [cb(0, NT, ttnn.bfloat16, 2048), cb(1, NT, ttnn.float32, 4096),
                    cb(2, 1, ttnn.bfloat16, 2048), cb(3, 1, ttnn.bfloat16, 2048),
                    (cb(16, NT, ttnn.bfloat8_b, 1088) if c8 else cb(16, NT, ttnn.bfloat16, 2048)),
                    cb(24, NT, ttnn.float32, 4096), cb(25, NT, ttnn.float32, 4096), cb(26, 1, ttnn.float32, 4096),
                    cb(4, 1, ttnn.bfloat16, 32 * 4 * 128), cb(5, 1, ttnn.bfloat16, 64)] + ([cb(6, 1, ttnn.bfloat16, 64)] if c8 else [])
            if scale is not None:
                ios.append(s)
            if shared is None or ji == 0:
                ios += [out] if cache is None else [cache[0], cache[1]]
        uniq = []
        for t in ios:
            if all(t is not u for u in uniq):
                uniq.append(t)
        return kernels, cbs, uniq, ([] if cache is not None else ([shared[0]] if shared is not None else outs))
