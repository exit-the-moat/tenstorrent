"""ink2 S113: KVPF, the local k / v side of a PREFILL chunk as two programs instead of ~40 eager ops:
1. kvpf (kernels/kvpf_reader.cpp + bsfp4's kvncmf_compute.cpp + kvpf_writer.cpp), one job per (head, row tile):
   - the 4-tap conv with history, the bf16 rounding and the head norm (L2 clip for k, RMS for v): the decode kvnc's packed
     sequence, so the k / v rows are the decode's math;
   - written straight into the SDPA key / value buffer kb [1, NKV, ST, 128]: the ring slots (copied from the cache) |
     the sink block (zero) | the chunk | pad (zero). This replaces the concat / pad.
2. kvpfu (kernels/kvpfu_dm.cpp), after (1):
   - the ring cache rows of the chunk's last WIN tokens (whole tiles, the last valid tile row by row);
   - the conv history x_{n-1..n-3}.
Needs p0 % 32 == 0 and n >= 3 (else the caller keeps the eager path)."""
import os
import struct
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class KVPF:
    def __init__(self, mesh, hd=128):
        from ink_kvncmf import KVNCMF
        self.mesh, self.hd = mesh, hd
        self.kvf = KVNCMF(mesh)          # tpack (host-packed taps, per card on a mesh) and the ones tile
        self.ones = self.kvf.ones
        g = mesh.compute_with_storage_grid_size()
        self.pool = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        self._kb = {}

    def _zeros(self, nkv, st, dtype):
        """bsfp4: a zero kb filled on the card (ttnn.zeros(device=) is built on the host; zeros_like of an on-device
        allocation is an on-card fill, as ink2's PF5 ob). INK_KVPF_ZDEV=0: ttnn.zeros."""
        if __import__("os").environ.get("INK_KVPF_ZDEV", "1") == "1":
            return ttnn.zeros_like(ttnn.allocate_tensor_on_device(ttnn.Shape([1, nkv, st * 32, self.hd]), dtype,
                                                                  ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG))
        return ttnn.zeros((1, nkv, st * 32, self.hd), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh)

    def kb(self, key, nkv, st, dtype=ttnn.bfloat16, kmax=0, fresh=False):
        """persistent zero-initialised SDPA key / value buffer [1, NKV, ST * 32, hd] (sink / pad rows stay zero); S127:
        dtype = the cache's (BF8 caches: BF8 kb). bsfp4: fresh = a new device-zeroed buffer, not cached (the eager global
        visits inside a traced chunk: a cached buffer made after the captures lives in trace scratch, and the local visits'
        replays between two global visits overwrite its zero rows; the caller frees it after the visit)."""
        if fresh:
            return self._zeros(nkv, st, dtype)
        t = self._kb.get((key, nkv, st, dtype))
        if t is None:
            # ink2 S138: one family (key[0], e.g. "gk") keeps only its newest KBMAX geometries. The global keys grow with
            # p0 (a new (A, Bs) every chunk): cached forever they summed to ~4 KB x sum(St) (17.6 GB bf16 at 128k).
            # Dropped from the dict only (no deallocate): a trace that pins one keeps it alive, otherwise it is freed.
            fam = key[0] if isinstance(key, tuple) else key
            olds = [k for k in self._kb if (k[0][0] if isinstance(k[0], tuple) else k[0]) == fam]
            kmax = int(__import__("os").environ.get("INK_KVPF_KBMAX", str(kmax)))   # caller: 0 traced (keep all), 2 eager
            for k in (olds[:max(0, len(olds) - kmax + 1)] if kmax > 0 else []):
                del self._kb[k]
            # bsfp4: zeros made on the device (the host zeros + upload cost ~7 % at 32k: a new global geometry every chunk)
            t = self._zeros(nkv, st, dtype)
            self._kb[(key, nkv, st, dtype)] = t
        return t

    def build(self, jobs, M, A, St, pool=None, bs=0, nocache=False):
        """S133: bs > 0 or global = True-like layout: kb = [cache bs..A | sink | chunk | pad | cache 0..bs] (St tiles in all)."""
        """jobs: dicts x (rows [1,1,M,W] bf16), xp0 (first channel tile), hist (3 fp32 [1,1,1,C]), taps, mode, p, nkv,
        kb, cache. Two kinds share the pool (half each). Returns launch() parts."""
        from ink_crs import rect_crs
        F32, B16 = ttnn.float32, ttnn.bfloat16
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        pool = pool or self.pool
        NT, AT, KO = M // 32, (A - bs) // 32, (A - bs + 32) // 32
        CO, NF, FO = bs // 32, bs // 32, St - bs // 32   # S133: global band offset, far tiles, their kb position
        w = len(pool) // len(jobs)
        parts = []
        for ji, j in enumerate(jobs):
            nkv = j["nkv"]
            items = [(h, t) for h in range(nkv) for t in range(NT)]
            per = -(-len(items) // w)
            assert per <= 16, f"kvpf: {len(items)} jobs on {w} cores"
            nc = -(-len(items) // per)
            cores = pool[ji * w:ji * w + nc]
            crs = rect_crs(cores)
            tpk = self.kvf.tpack(j["taps"], nkv)
            x = j["x"]
            XW = int(x.padded_shape[-1]) // 32
            h1, h2, h3 = j["hist"]
            rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for i, c in enumerate(cores):
                mine = items[i * per:(i + 1) * per]
                enc = [(h << 8) | t for (h, t) in mine] + [0] * (16 - len(mine))   # fixed length (program cache)
                rr[c.x][c.y] = [x.buffer_address(), j["xp0"], XW, self.ones.buffer_address(), tpk.buffer_address(),
                                h1.buffer_address(), h2.buffer_address(), h3.buffer_address(), len(mine)] + enc
                rw[c.x][c.y] = [j["kb"].buffer_address(), j["cache"].buffer_address(), len(mine)] + enc +                     [St, KO, 0 if nocache else AT, CO, 0 if nocache else NF, FO]   # S148: runtime 19..24
                rc[c.x][c.y] = [len(mine) * 8]
            mode = 0 if j["mode"] == "l2" else 1
            ct = [1, mode, _bits(j["p"]), 0] if mode == 0 else [1, mode, _bits(1.0 / self.hd), _bits(j["p"])]
            b8 = j["cache"].dtype == ttnn.bfloat8_b   # S127
            dfs = [("KVPF_BF8", "1")] if b8 else []
            kd = lambda src, c_, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                compile_time_args=c_, runtime_args=rt, config=cfg, defines=dfs if src == "kvpf_writer.cpp" else [])
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
            utd = [ttnn.UnpackToDestMode.Default] * 64
            for i in (1, 2, 3, 4, 5, 6, 7, 12, 14):   # as the decode kvnc / KVNCMF
                utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = utd
            CST = int(j["cache"].padded_shape[-2]) // 32
            kernels = [
                kd("kvpf_reader.cpp", acc(x, tpk, self.ones, h1), rr, ttnn.ReaderConfigDescriptor()),
                kd("kvpf_writer.cpp", [0, 0, 0, NT, CST, 0, 0, 0] + acc(j["kb"], j["cache"]), rw,   # S148: geometry in runtime args
                   ttnn.WriterConfigDescriptor()),   # S141 nocache: ring / band / far tiles not copied (FPA reads the cache)
                kd("kvncmf_compute.cpp", ct, rc, cc),
            ]
            cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                           format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
            cbs = [cb(0, 1, B16, 2048)] + [cb(i, 1, F32, 4096) for i in range(1, 8)] + [
                cb(8, 1, B16, 2048), cb(10, 1, B16, 2048), cb(11, 1, F32, 4096), cb(12, 1, F32, 4096), cb(13, 1, F32, 4096),
                cb(14, 1, F32, 4096), (cb(16, 1, ttnn.bfloat8_b, 1088) if b8 else cb(16, 1, B16, 2048)), cb(20, 8, B16, 2048), cb(21, 1, F32, 35 * 512),
                cb(22, 4, B16, 2048), cb(23, 1, B16, 2048)]
            ios = [x, self.ones, tpk, h1, h2, h3, j["kb"], j["cache"]]
            parts.append((kernels, cbs, ios))
        return parts

    def build_update(self, jobs, M, A, St, win, cp, pool=None, bs=0, glob=False):
        """S133: glob = a global cache (no ring: CST = the cache's tiles) and no history jobs (ConvPF wrote it)."""
        """the ring cache rows + conv history, after build()'s program (see kvpfu_dm.cpp). S118: p0 / n from the chunk-params
        tensor cp (uint32 [1,1,1,16], words 0 p0, 1 n): the arguments depend on M only (trace-safe)."""
        from ink_crs import rect_crs
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        pool = pool or self.pool
        KO = (A - bs + 32) // 32
        CST = win // 32
        w = len(pool) // len(jobs)
        parts = []
        for ji, j in enumerate(jobs):
            nkv = j["nkv"]
            tj = [(h, t) for h in range(nkv) for t in range(M // 32)]   # the kernel skips tiles outside [T0, last]
            hj = [] if glob else list(range(nkv * 4))
            cores = pool[ji * w:(ji + 1) * w]
            nc = len(cores)
            crs = rect_crs(cores)
            x = j["x"]
            XW = int(x.padded_shape[-1]) // 32
            h1, h2, h3 = j["hist"]
            LT = int(j["cache"].padded_shape[-2]) // 32
            CST = LT if glob else CST   # S133: global = no ring
            rt = ttnn.RuntimeArgs()
            for i, c in enumerate(cores):
                mt = tj[i::nc]
                mh = hj[i::nc]
                assert len(mt) <= 16 and len(mh) <= 8
                rt[c.x][c.y] = [j["kb"].buffer_address(), j["cache"].buffer_address(), x.buffer_address(), j["xp0"], XW,
                                h1.buffer_address(), h2.buffer_address(), h3.buffer_address(), cp.buffer_address(),
                                len(mt)] + [(h << 8) | t for (h, t) in mt] + [0] * (16 - len(mt)) + [len(mh)] + mh + [0] * (8 - len(mh)) + [St, KO]
            dfs = [("KVPF_BF8", "1")] if j["cache"].dtype == ttnn.bfloat8_b else []   # S127
            kd = ttnn.KernelDescriptor(kernel_source=f"{KDIR}/kvpfu_dm.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                       core_ranges=crs, compile_time_args=[0, 0, CST, LT] + acc(j["kb"], j["cache"], x, h1, cp),   # S148: ST / KO at runtime 35 / 36
                                       runtime_args=rt, config=ttnn.ReaderConfigDescriptor(), defines=dfs)
            cb = lambda i, size: ttnn.CBDescriptor(total_size=size, core_ranges=crs, format_descriptors=[  # noqa: E731
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=size)])
            parts.append(([kd], [cb(0, 4096), cb(1, 128)], [j["kb"], j["cache"], x, h1, h2, h3, cp]))   # S127: 2 BF8 scratch tiles
        return parts
