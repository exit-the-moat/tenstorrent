"""ink2: per-head norms of one decode token in ONE program (kernels/hnorm_*.cpp; row-sum-by-matmul-with-ones pattern
from tt-kernels attention_gated/drama3 attn_pre). Each job runs on its own core:
  ("l2", x, thr, scale|None, W): out = bf16((x*s) * min(1, thr * rsqrt(sum((x*s)^2))))   (Inkling2 (Scaled)L2Clip)
  ("rms", x, eps, None, W):      out = bf16(x * rsqrt(mean(x^2) + eps))                  (unweighted RMSNorm)
x: [1, 1, R <= 32, W] TILE interleaved (bf16 or fp32), scale: same shape fp32. W % 32 != 0 masks the padded columns.
"""
import os
import struct
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class HNorm:
    def __init__(self, mesh):
        self.mesh = mesh
        rep = ttnn.ReplicateTensorToMesh(mesh) if hasattr(mesh, "get_num_devices") and mesh.get_num_devices() > 1 else None
        mk = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)  # noqa: E731
        self.ones = mk(torch.ones(1, 1, 32, 32))
        self.masks = {}
        self._mk = mk

    def sem_desc(self, sem_id):
        """S35: the wait semaphore on the cores of the last build (the consumer part declares it)."""
        return ttnn.SemaphoreDescriptor(id=sem_id, core_ranges=self._last_crs, initial_value=0)

    def _spack(self, scale, NHh, per_h, ncores):
        """S30: [1,1,32*ncores,32] fp32: tile i row 4c + k = scale[hb_i + k, 32c : 32c + 32] (the packed reader layout).
        Built once per scale tensor (host read at the first, eager build; the scale is a static weight)."""
        if not hasattr(self, "_sp"):
            self._sp = {}
        key = (id(scale), NHh, per_h, ncores)
        e = self._sp.get(key)
        if e is None:
            import torch
            qs = ttnn.to_torch(scale).float().reshape(-1, 128)[:NHh]
            t = torch.zeros(ncores * 32, 32)
            for i in range(ncores):
                hb, he = min(NHh, i * per_h), min(NHh, (i + 1) * per_h)
                for k in range(he - hb):
                    for c in range(4):
                        t[i * 32 + 4 * c + k] = qs[hb + k, 32 * c:32 * c + 32]
            e = (ttnn.from_torch(t.reshape(1, 1, ncores * 32, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                 device=self.mesh), scale)
            self._sp[key] = e
        return e[0]

    def mask(self, w):
        if w not in self.masks:
            m = torch.zeros(1, 1, 32, 32); m[..., :w] = 1
            self.masks[w] = self._mk(m)
        return self.masks[w]

    def __call__(self, jobs, out_mc=None, caches=None, splits=None, pool=None):
        kernels, cbs, ios, outs = self.build(jobs, out_mc, caches, splits, pool=pool)
        launch([(kernels, cbs, ios)])
        return outs

    def build(self, jobs, out_mc=None, caches=None, splits=None, pool=None, wait=None, signal=None):
        """pool: optional list of logical cores (megakernel co-scheduling): each job takes the next nsp cores of it."""
        from ink_crs import rect_crs
        pi = 0
        """caches: per job (cache [1, NHh, slots, W], pos tensor) or None: the output rows go straight into the cache at
        slot pos (kernels/hnorm_cwriter.cpp) instead of an output tensor."""
        kernels, cbs, ios, outs = [], [], [], []
        for ci, job in enumerate(jobs):
            mode, x, p, scale, W = job[:5]
            flat = len(job) > 5                     # (.., nheads, first page): x is a flat projection row
            NHh, pg0 = (job[5], job[6]) if flat else (x.shape[-2], 0)
            nsp = (splits[ci] if splits else 1) if flat else 1
            if pool is not None:
                cores = pool[pi:pi + nsp]
                pi += nsp
                assert len(cores) == nsp, "hnorm core pool too small"
                crs = rect_crs(cores)
            elif nsp > 1:   # S7o: the job's heads over nsp cores (own grid row), rows written by hnorm_rwriter
                cores = [ttnn.CoreCoord(i, ci + 1) for i in range(nsp)]
                crs = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
            else:
                cores = [ttnn.CoreCoord(ci, 0)]
                crs = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[0])])
            core = cores[0]
            NT = (W + 31) // 32
            x32 = x.dtype == ttnn.float32
            has_m = W % 32 != 0
            m = self.mask(W % 32) if has_m else self.ones
            s = scale if scale is not None else self.ones
            oshape = [1, 1, NHh, W] if flat else list(x.shape)
            out = ttnn.allocate_tensor_on_device(ttnn.Shape(oshape), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                                 out_mc or ttnn.DRAM_MEMORY_CONFIG)
            outs.append(out)
            acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
            rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            per_h = -(-NHh // len(cores))
            def _sig(i_):   # S35 / S36b: (semaphore id, cores or callable (job, core index) -> cores), row writer only
                if signal is None:
                    return []
                assert nsp > 1, "hnorm signal needs the split (row writer) path"
                tg = signal[1](ci, i_) if callable(signal[1]) else signal[1]
                ncs = [self.mesh.worker_core_from_logical_core(c_) for c_ in tg]
                return [signal[0], len(ncs)] + [v for n_ in ncs for v in (n_.x, n_.y)]
            self._last_crs = crs
            self._last_ncores = len(cores)   # S36
            pk_ = (flat and W == 128 and nsp > 1 and per_h <= 4 and not has_m and caches is None
                   and os.environ.get("INK_HN_PACK", "1") == "1")
            spk = (pk_ and scale is not None and os.environ.get("INK_HN_SPACK", "1") == "1"
                   and getattr(self.mesh, "get_num_devices", lambda: 1)() == 1)   # 1 card (host read of the scale)
            if spk:   # S30: one prebuilt fp32 scale tile per core (rows 4c + k = head hb + k, columns of tile c)
                s = self._spack(scale, NHh, per_h, len(cores))
            for i, cc_ in enumerate(cores):
                hb, he = min(NHh, i * per_h), min(NHh, (i + 1) * per_h)
                rr[cc_.x][cc_.y] = [x.buffer_address(), s.buffer_address(), self.ones.buffer_address(), m.buffer_address(), pg0, hb, he, i] + \
                    (list(wait) if wait else [])
                rw[cc_.x][cc_.y] = ([out.buffer_address(), hb, 32 if i == len(cores) - 1 else he] + _sig(i) if nsp > 1
                                    else [out.buffer_address()])
            if mode == "l2":
                ct = [NT, int(scale is not None), int(has_m), 0, _bits(p), 0]
            else:
                ct = [NT, int(scale is not None), int(has_m), 1, _bits(1.0 / W), _bits(p)]
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
            utd = [ttnn.UnpackToDestMode.Default] * 64
            for i in (1, 24, 26) + ((0,) if x32 else ()):
                utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = utd
            # HN_PACK: flat W=128 split over cores (rwriter), <= 4 heads per core, no mask: heads x tiles packed in one tile
            pk = (flat and W == 128 and nsp > 1 and per_h <= 4 and not has_m and caches is None
                  and os.environ.get("INK_HN_PACK", "1") == "1")
            dfs = [("HN_PACK", "1"), ("HN_NTP", str(NT))] if pk else (
                [("HN_RIT", str(2 * ((NHh + 3) // 4)))] if NHh <= 16 and os.environ.get("INK_HN_RIT", "1") == "1" else [])
            dfs = dfs + [(d_, "1") for d_ in os.environ.get("INK_HN_DEFS", "").split("+") if d_]   # S30: probe defines
            if spk:
                dfs = dfs + [("HN_SPACK", "1")]
            if wait is not None:
                assert pk, "hnorm wait: packed path only"
                dfs = dfs + [("HN_WAIT", "1")]
            if signal is not None:
                dfs = dfs + [("HN_SIG", "1")]
            c8 = bool(caches and caches[ci] is not None and caches[ci][0].dtype == ttnn.bfloat8_b)   # ink2 S129: BF8 cache rows
            dfs_ = dfs + ([("HN_BF8", "1")] if c8 else [])
            kd = lambda src, ct_, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                compile_time_args=ct_, runtime_args=rt, config=cfg, defines=dfs_)
            kernels += [
                kd("hnorm_reader.cpp", [NT, int(x32), int(scale is not None), int(has_m), int(flat), NHh, W] + acc(x, s, self.ones, m), rr,
                   ttnn.ReaderConfigDescriptor()),
                (kd("hnorm_rwriter.cpp", [NT] + acc(out), rw, ttnn.WriterConfigDescriptor()) if nsp > 1 else
                 kd("hnorm_cwriter.cpp", [NT, NHh, caches[ci][0].shape[-2] // 32] + acc(caches[ci][0], caches[ci][1]),
                    self._cw_args(core, caches[ci]),
                    ttnn.WriterConfigDescriptor()) if caches and caches[ci] is not None else
                 kd("hnorm_writer.cpp", [NT, 2048] + acc(out), rw, ttnn.WriterConfigDescriptor())),
                kd("hnorm_compute.cpp", ct, [], cc),
            ]
            cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                           format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
            cbs += [cb(0, NT, ttnn.float32 if x32 else ttnn.bfloat16, 4096 if x32 else 2048), cb(1, NT, ttnn.float32, 4096),
                    cb(2, 1, ttnn.bfloat16, 2048), cb(3, 1, ttnn.bfloat16, 2048),
                    (cb(16, NT, ttnn.bfloat8_b, 1088) if c8 else cb(16, NT, ttnn.bfloat16, 2048)),
                    cb(24, NT, ttnn.float32, 4096), cb(25, NT, ttnn.float32, 4096), cb(26, 1, ttnn.float32, 4096),
                    cb(4, 1, ttnn.bfloat16, max(128, NHh * NT * 128)), cb(5, 1, ttnn.bfloat16, 64)] + ([cb(6, 1, ttnn.bfloat16, 64)] if c8 else [])
            ios += [x, s, m] + ([out] if ci < len(jobs) - 1 else [])
            if caches and caches[ci] is not None:
                ios += list(caches[ci])
        return kernels, cbs, [self.ones] + ios + [outs[-1]], outs
        uniq, seen = [], set()
        for t in [self.ones] + ios + [outs[-1]]:
            if id(t) not in seen:
                seen.add(id(t)); uniq.append(t)
        ttnn.generic_op(uniq, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return outs

    @staticmethod
    def _cw_args(core, cp):
        a = ttnn.RuntimeArgs()
        a[core.x][core.y] = [cp[0].buffer_address(), cp[1].buffer_address()]
        return a


def launch(parts):
    """one program from several (kernels, cbs, io tensors[, semaphores]) parts on disjoint cores (S7p co-scheduling)."""
    kernels, cbs, uniq, sems = [], [], [], []
    for part in parts:
        k, c, ios = part[:3]
        if len(part) > 3:
            sems += part[3]
        kernels += k
        cbs += c
        for t in ios:
            if all(t is not u for u in uniq):
                uniq.append(t)
    ttnn.generic_op(uniq, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))

