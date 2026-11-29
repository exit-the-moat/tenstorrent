"""ink2: fused local k / v step for one token (kernels/kvnc_*): per job (one core each) the 4-tap short conv of the flat
row (pre-scaled static taps, history shift), the bf16 rounding, the per-head norm (k: L2 clip, v: RMS) and the cache-row
write at pos, all in the heads-as-rows layout. Replaces Conv4(.pair) + HNorm(caches=...): one program instead of two."""
import os, struct
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class KVNC:
    def __init__(self, mesh, cores_per_job=8):
        self.mesh, self.cpj = mesh, cores_per_job
        self.ones = ttnn.from_torch(torch.ones(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)

    def _tpack(self, taps, NHH, NT):
        """S31: [1,1,NHH*4*32,32] fp32: tile h*4 + i row 4c = tap i elements (h*NT + c)*32 .. +32 (packed reader layout).
        Built once per tap set (host read at the first, eager build; the taps are static)."""
        if not hasattr(self, "_tp"):
            self._tp = {}
        key = tuple(id(t) for t in taps) + (NHH, NT)
        e = self._tp.get(key)
        if e is None:
            rows = [ttnn.to_torch(t).float().reshape(-1)[:NHH * NT * 32] for t in taps]
            out = torch.zeros(NHH * 4 * 32, 32)
            for h in range(NHH):
                for i in range(4):
                    for c in range(NT):
                        out[(h * 4 + i) * 32 + 4 * c] = rows[i][(h * NT + c) * 32:(h * NT + c) * 32 + 32]
            e = (ttnn.from_torch(out.reshape(1, 1, NHH * 4 * 32, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                 device=self.mesh), taps)
            self._tp[key] = e
        return e[0]

    def __call__(self, jobs, hd=128, row0=0, pool=None):
        from ink_hnorm import launch
        launch([self.build(jobs, hd, row0, pool=pool)])

    def build(self, jobs, hd=128, row0=0, pool=None, wait=None, signal=None):
        """wait = (semaphore id, count): the readers wait for count producer incs before reading kv (the semaphore is
        declared here on the kvnc cores; the producer, e.g. dsk2(wkv) with signal=(id, cores), bumps it)."""
        """pool: optional list of logical cores (megakernel co-scheduling): each job takes the next cpj cores of it."""
        from ink_crs import rect_crs
        pi, allc = 0, []
        """jobs: dicts with x (flat bf16 row), xp0 (first page), hist (h1, h2, h3), taps (T0..T3, T3 = current), cache,
        pos, mode ("l2" | "rms"), p (L2: threshold; RMS: eps), nh (heads)."""
        NT = hd // 32
        kernels, cbs, ios = [], [], [self.ones]
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        for ci, j in enumerate(jobs):
            NHH = j["nh"]
            cpj = min(self.cpj, NHH)
            while NHH % cpj:
                cpj -= 1
            hpc = NHH // cpj
            if pool is not None:
                cores = pool[pi:pi + cpj]
                pi += cpj
                assert len(cores) == cpj, "kvnc core pool too small"
                crs = rect_crs(cores)
            else:
                cores = [ttnn.CoreCoord(i, row0 + ci) for i in range(cpj)]           # one grid row per job
                crs = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
            h1, h2, h3 = j["hist"]
            t0, t1, t2, t3 = j["taps"]
            pack = hpc == 1 and NT <= 4 and os.environ.get("INK_KVNC_PACK", "1") == "1"   # one head per core: rows-packed
            c8 = j["cache"].dtype == ttnn.bfloat8_b   # ink2 S129
            assert pack or not c8, "KVNC BF8 caches need the rows-packed layout (one head per core)"
            tpk = pack and os.environ.get("INK_KVNC_TPACK", "1") == "1" and getattr(self.mesh, "get_num_devices", lambda: 1)() == 1
            if tpk:   # S31: arg 6 (T0's slot) carries the prebuilt tap tensor
                t0 = self._tpack(j["taps"], NHH, NT)
            rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            sig = []
            def _sig(i_):   # S35 / S36b: (semaphore id, cores or callable (job, core index) -> cores)
                if signal is None:
                    return []
                tg = signal[1](ci, i_) if callable(signal[1]) else signal[1]
                ncs = [self.mesh.worker_core_from_logical_core(c_) for c_ in tg]
                return [signal[0], len(ncs)] + [v for n_ in ncs for v in (n_.x, n_.y)]
            for i, core in enumerate(cores):
                sig = _sig(i)
                rr[core.x][core.y] = [j["x"].buffer_address(), j["xp0"], self.ones.buffer_address()] + \
                    [t.buffer_address() for t in (h1, h2, h3, t0, t1, t2, t3)] + [i * hpc, (i + 1) * hpc] + \
                    ([wait[0], wait[1]] if wait else [0, 0]) + [j.get("xrow", 0)]   # ink2: arg 14 = row of x (0: as before)
                rw[core.x][core.y] = [j["cache"].buffer_address(), j["pos"].buffer_address(), h1.buffer_address(),
                                      h2.buffer_address(), h3.buffer_address(), i * hpc, (i + 1) * hpc] + sig
            mode = 0 if j["mode"] == "l2" else 1
            ct = [NT, mode, _bits(j["p"]), 0] if mode == 0 else [NT, mode, _bits(1.0 / hd), _bits(j["p"])]
            kd = lambda src, c_, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                compile_time_args=c_, runtime_args=rt, config=cfg,
                defines=[(d_, "1") for d_ in os.environ.get("INK_KVNC_DEFS", "").split("+") if d_]
                + ([("KVNC_BF8", "1")] if c8 else [])   # ink2 S129: BF8 cache rows
                + ([("KVNC_TPACK", "1")] if tpk else [])
                + ([("KVNC_SIG", "1")] if signal is not None else [])
                + (([("KVNC_PACK", "1"), ("KVNC_RIT", "8"), ("KVNC_NTP", str(NT))] if pack else
                    [("KVNC_RIT", str((NHH + 1) // 2))] if NHH <= 16 and os.environ.get("INK_KVNC_ROWS", "1") == "1" else [])))
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
            utd = [ttnn.UnpackToDestMode.Default] * 64
            for i in (1, 2, 3, 4, 5, 6, 7, 12, 14):
                utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = utd
            kernels += [
                kd(os.environ.get("INK_KVNC_R", "kvnc_reader.cpp"), [NT, NHH] + acc(j["x"], h1, self.ones), rr, ttnn.ReaderConfigDescriptor()),
                kd(os.environ.get("INK_KVNC_W", "kvnc_writer.cpp"), [NT, NHH, j["cache"].shape[-2] // 32] + acc(j["cache"], j["pos"], h1), rw,
                   ttnn.WriterConfigDescriptor()),
                kd(os.environ.get("INK_KVNC_C", "kvnc_compute.cpp"), ct, [], cc),
            ]
            cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                           format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
            B, F = ttnn.bfloat16, ttnn.float32
            cbs += [cb(0, NT, B, 2048)] + [cb(i, NT, F, 4096) for i in range(1, 8)] + [
                cb(8, 1, B, 2048), cb(9, 1, B, max(128, NHH * NT * 128)), cb(10, NT, B, 2048), cb(11, NT, F, 4096),
                cb(12, NT, F, 4096), cb(13, NT, F, 4096), cb(14, 1, F, 4096), cb(15, 1, B, 64),
                (cb(16, NT, ttnn.bfloat8_b, 1088) if c8 else cb(16, NT, B, 2048)),
                cb(17, 1, B, max(256, NHH * NT * 256)), cb(18, 1, F, 4096)] + ([cb(19, 1, B, 64)] if c8 else [])
            ios += [j["x"], h1, h2, h3, t0, t1, t2, t3, j["cache"], j["pos"]]
            allc += cores
        self._last_ncores = len(allc)   # S36: signalling cores (consumers wait for this many bumps)
        if wait:   # the flag semaphore lives on the kvnc cores
            return kernels, cbs, ios, [ttnn.SemaphoreDescriptor(id=wait[0], core_ranges=rect_crs(allc), initial_value=0)]
        return kernels, cbs, ios
