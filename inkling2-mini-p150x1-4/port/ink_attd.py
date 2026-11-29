"""ink2: decode attention for one token (kernels/attd_*), drop-in for sdpa_decode(q, K, V, attn_mask=bias, scale):
q [1,1,NH,HD] bf16 (rows = heads), K/V caches [1,NKV,S,HD] bf16, bias [1,1,NH,S] bf16 in the sdpa convention
((qk + bias) * scale). Cores (j, g): kv head g, slot chunk j of J; core (0, g) combines the J partials flash-style
and writes the NG query rows of head group g."""
import math, os, struct
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


ONEBIN = os.environ.get("INK_ATTD_ONEBIN", "0") == "1"   # bsfp4: one compute + one writer binary (runtime combiner flag)
PERMAX = int(os.environ.get("INK_ATTD_PERMAX", "16"))   # one-block plan: slot tiles per core, ~31 KB L1 each (16 = the 4096-slot global cache at J=8)
FBLK = int(os.environ.get("INK_ATTD_FB", "8"))         # S17: longer caches run in flash blocks of FBLK slot tiles (K/V/bias double-buffered)


class AttD:
    def fits(self, K, J=None):
        """ink2: AttD covers the cache: any length with flash blocks (S17, INK_ATTD_FB > 0); without them <= PERMAX slot
        tiles per core on the columns right of origin (else the caller uses SDPA)."""
        if FBLK > 0:
            return True
        cols = J or (self.mesh.compute_with_storage_grid_size().x - self.origin[0])
        return -(-(K.shape[-2] // 32) // cols) <= PERMAX

    def __init__(self, mesh, J=4, origin=(0, 0), sem0=5, cmap=None):
        """origin: logical core of chunk 0 / kv head 0 (cores (x0 + j, y0 + g)); sem0: semaphore ids sem0, sem0 + 1 (megakernel
        convention: 0-3 barrier, 4 exchange release, 5+ producer/consumer flags)."""
        self.mesh, self.J, self.origin, self.sem0 = mesh, J, origin, sem0
        self.cmap = cmap   # ink2 S100: explicit cores (group-major, NKV x J), origin only for the partition
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)  # noqa: E731
        self.ones = up(torch.ones(32, 32))
        e = torch.zeros(32, 32); e[0] = 1.0
        self.e = up(e)
        self.ident = up(torch.eye(32))
        self.cpt = int(os.environ.get("INK_ATTD_CPT", "1"))
        self.it = int(os.environ.get("INK_ATTD_IT", "2"))
        self._sel = {}
        self._cst = {}
        self.vw = int(os.environ.get("INK_ATTD_VW", "1"))
        self.kb = int(os.environ.get("INK_ATTD_KB", "2"))   # S8c: K slot tiles per reader batch
        self.mint = int(os.environ.get("INK_ATTD_MINT", "2"))   # S8c: min slot tiles per active core

    def _selt(self, NKV, NG):
        if (NKV, NG) not in self._sel:
            s = torch.zeros(NKV * 32, 32)
            for g in range(NKV):
                for i in range(NG):
                    s[g * 32 + i, NG * g + i] = 1.0
            self._sel[(NKV, NG)] = ttnn.from_torch(s, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh)
        return self._sel[(NKV, NG)]

    def consts(self, J, NKV, NG, cpt):
        """[ones, E, I, Sel_g] per core (g = the core's kv head) as an L1-sharded tensor, shard order = row-major over the
        core rectangle (x0..x0+J-1, y0..y0+NKV-1)."""
        key = (J, NKV, NG, cpt, self.origin)
        if key not in self._cst:
            x0, y0 = self.origin
            e = torch.zeros(32, 32); e[0] = 1.0
            parts = []
            for g in range(NKV):
                sel = torch.zeros(32, 32)
                if cpt:
                    for i in range(NG):
                        sel[i, NG * g + i] = 1.0
                for j in range(J):
                    parts.append(torch.cat([torch.ones(32, 32), e, torch.eye(32), sel], 0))
            t = torch.cat(parts, 0).reshape(1, 1, -1, 32)
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x0 + J - 1, y0 + NKV - 1))])
            mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                   ttnn.ShardSpec(crs, [128, 32], ttnn.ShardOrientation.ROW_MAJOR))
            self._cst[key] = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=mc)
        return self._cst[key]

    def prepare(self, NKV, NG):
        if self.cpt and NG <= 4:
            self._selt(NKV, NG)

    def verify_m(self, q, K, V, bias, scale, loc, pos_last, p0_dev, M, NG, nrt=None, exact_ring=False):
        """S60: the verify call bitwise per query row vs the decode: two launches (query groups by filled-tile count, each
        with the decode's partition for its queries), exact_ring = the S59 in-block order on the local ring."""
        from ink_hnorm import launch
        out = None
        if os.environ.get("INK_ATTD_VM2", "0") == "1":   # ink2 S85: the two query groups as ONE launch on disjoint cores
            NKV_ = K.shape[1]
            Je = len(self.plan_cores(K, loc=loc)) // NKV_
            g_ = self.mesh.compute_with_storage_grid_size()
            if self.origin[0] + 2 * Je <= g_.x and self.origin[1] + NKV_ <= g_.y:
                tw = getattr(self, "_twins", {}).get((Je, bool(loc)))
                if tw is None:
                    tw = AttD(self.mesh, J=self.J, origin=(self.origin[0] + Je, self.origin[1]), sem0=self.sem0)
                    tw._csrc = self   # no own L1 constant shards (they clash with the decode's static CBs): read self's
                    if not hasattr(self, "_twins"):
                        self._twins = {}
                    self._twins[(Je, bool(loc))] = tw
                parts = []
                for G, a_ in ((0, self), (1, tw)):
                    k, c, ios, sems, o = a_.build(q, K, V, bias, scale, loc=loc, pos=pos_last, nrt=nrt, rows=M * NG,
                                                  vx=(p0_dev, M, NG) if exact_ring else None, pg=(p0_dev, M, NG, G), out=out)
                    parts.append((k, c, ios, sems))
                    out = o
                launch(parts)
                return out
        for G in (0, 1):
            k, c, ios, sems, o = self.build(q, K, V, bias, scale, loc=loc, pos=pos_last, nrt=nrt, rows=M * NG,
                                            vx=(p0_dev, M, NG) if exact_ring else None, pg=(p0_dev, M, NG, G), out=out)
            launch([(k, c, ios, sems)])
            out = o
        return out

    def _ms_blocks(self, K, loc):
        """ink2 S97: origins of the disjoint NKV x J core blocks a verify part of this cache shape can use, block 0 = self."""
        NKV, ST = K.shape[1], K.shape[2] // 32
        J, _ = self._J(NKV, ST, loc)
        g_ = self.mesh.compute_with_storage_grid_size()
        x0, y0 = self.origin
        cap = int(os.environ.get("INK_ATTD_MSCAP", "99"))
        if os.environ.get("INK_ATTD_MSRECT", "0") == "1":   # S97: rectangles only
            orgs = [(x, y) for y in range(y0, g_.y - NKV + 1, NKV) for x in range(x0, g_.x - J + 1, J)][:cap]
            maps = [None if o == tuple(self.origin) else o for o in orgs]
        else:   # S100: block 0 = self's rectangle, the others = the remaining cores in row-major order, NKV x J each
            orgs = [(x, y) for y in range(y0, g_.y - NKV + 1, NKV) for x in range(x0, g_.x - J + 1, J)]
            mine = {(ox + j, oy + g) for (ox, oy) in orgs for g in range(NKV) for j in range(J)}
            rest = [ttnn.CoreCoord(x, y) for y in range(g_.y) for x in range(g_.x) if (x, y) not in mine]
            n = NKV * J   # rectangles first (fast), then blocks from the leftover cores (groups may span rows)
            maps = [None if o == tuple(self.origin) else o for o in orgs] + [tuple(rest[i:i + n]) for i in range(0, len(rest) - n + 1, n)]
            maps = maps[:cap]
        if not hasattr(self, "_msi"):
            self._msi = {}
        insts = []
        for mp in maps:
            if mp is None:
                insts.append(self)
                continue
            key = mp if isinstance(mp[0], int) else tuple((c.x, c.y) for c in mp)
            a_ = self._msi.get(key)
            if a_ is None:
                if isinstance(mp[0], int):
                    a_ = AttD(self.mesh, J=self.J, origin=mp, sem0=self.sem0)
                else:
                    a_ = AttD(self.mesh, J=self.J, origin=self.origin, sem0=self.sem0, cmap=list(mp))
                a_._csrc = self   # S85: read self's constant shards (own L1 shards clash with static CBs at recapture)
                self._msi[key] = a_
            insts.append(a_)
        return insts

    def verify_ms(self, calls, exact_ring=False, outs=None):
        """ink2 S97: verify_m for S independent streams in as few launches as possible. Every (stream, query group) part
        is verify_m's unchanged build, placed on its own disjoint NKV x J core block; one launch holds as many parts as
        blocks fit in the grid (local caches, 8 kv heads, J = 4: 2 blocks; 4 heads: 2; 2 heads: 5). Bitwise per stream
        vs verify_m (the same programs). calls: list of (q, K, V, bias, scale, loc, pos_last, p0_dev, M, NG, nrt);
        outs: optional list of persistent outputs (one per stream, filled on the first call). Returns the outputs."""
        from ink_hnorm import launch
        outs = list(outs) if outs is not None else [None] * len(calls)
        work = [(i, G) for i in range(len(calls)) for G in (0, 1)]
        blocks = self._ms_blocks(calls[0][1], bool(calls[0][5]))
        for c in calls:
            assert tuple(c[1].shape) == tuple(calls[0][1].shape) and bool(c[5]) == bool(calls[0][5]), "one cache shape per call"
        nl = -(-len(work) // len(blocks))   # launches; the parts spread evenly (the fastest blocks first)
        per = -(-len(work) // nl)
        for w0 in range(0, len(work), per):
            parts = []
            for b_, (i, G) in zip(blocks, work[w0:w0 + per]):
                q, K, V, bias, scale, loc, pos_last, p0_dev, M, NG, nrt = calls[i]
                k, c, ios, sems, o = b_.build(q, K, V, bias, scale, loc=loc, pos=pos_last, nrt=nrt, rows=M * NG,
                                              vx=(p0_dev, M, NG) if exact_ring else None, pg=(p0_dev, M, NG, G), out=outs[i])
                outs[i] = o
                parts.append((k, c, ios, sems))
            launch(parts)
            self._ms_last = [c for b_ in blocks[:len(parts)] for c in b_.plan_cores(calls[0][1], loc=bool(calls[0][5]))]   # ink2 S108
        return outs

    def __call__(self, q, K, V, bias, scale, loc=None, pos=None, nrt=None, rows=None, vx=None):
        from ink_hnorm import launch
        k, c, ios, sems, out = self.build(q, K, V, bias, scale, loc=loc, pos=pos, nrt=nrt, rows=rows, vx=vx)
        launch([(k, c, ios, sems)])
        return out

    def _J(self, NKV, ST, loc):
        """(J, slot tiles per core) for a cache of ST slot tiles (S36: shared by build() and plan_cores())."""
        if loc is None:
            J = self.J
        else:   # S8a sweep: local 1056 slots J=4, global 4096 J=8; fewer kv heads per card -> more chunks
            J = int(os.environ.get('INK_ATTD_JL' if loc else 'INK_ATTD_JG', '4' if loc else '8'))
            if NKV <= 4:
                J = min(11, 2 * J)
        J = max(J, -(-ST // PERMAX))   # long caches: <= PERMAX slot tiles per core (L1)
        J = min(J, ST, self.mesh.compute_with_storage_grid_size().x - self.origin[0])   # stay inside the worker grid
        per = -(-ST // J)
        return -(-ST // per), per

    def plan_cores(self, K, loc=None):
        """S36: the logical cores a build() for this cache would use (producers signal them before AttD is built)."""
        NKV, ST = K.shape[1], K.shape[2] // 32
        J, _ = self._J(NKV, ST, loc)
        x0, y0 = self.origin
        if self.cmap is not None:
            return list(self.cmap[:NKV * J])
        return [ttnn.CoreCoord(x0 + j, y0 + g) for g in range(NKV) for j in range(J)]

    def build(self, q, K, V, bias, scale, loc=None, pos=None, nrt=None, signal=None, wait=None, rows=None, vx=None, pg=None, out=None):
        """vx = (p0 device int32, M, NG) (S59, verify on the local ring): the block keys / values sit in the padding slots
        1025 + m; per query row the attention runs as if they were at their ring slots (p0 + m) % 1024 with the decode's
        summation order: bitwise per row vs single-token AttD (needs loc, pos, the one-block plan, V from the writer)."""
        """launch() part (kernels, cbs, ios, semaphores, out). signal = (semaphore id, [CoreCoord]): every combiner core (one
        per kv head) bumps it on each consumer core after its output rows are written: a consumer waits for NKV."""
        """pos: int32 [1] device tensor with the absolute position (S8b chunk skip: only the filled slot tiles
        0 .. min(pos // 32, nrt - 1) plus the sink tile ST-1 are read); nrt: data tiles before the sink tile."""
        NH, HD = q.shape[-2], q.shape[-1]
        NKV, S = K.shape[1], K.shape[2]
        NG, DT, ST = NH // NKV, HD // 32, S // 32
        if rows is not None:   # S47 GROUPT (verify): q / bias / out [1,1,NKV*32,*], group g's `rows` query rows in row-tile g
            assert NH == NKV * 32 and rows <= 32 and bias.shape[-2] == NKV * 32
            NG = rows
        cpt = self.cpt if (self.cpt and NG <= 4 and NH <= 32 and rows is None) else 0   # 2 = timing probe: skip the compaction matmuls (output wrong)
        it = self.it if cpt else 8
        sel = self._selt(NKV, NG) if cpt else None
        if q.is_sharded():
            q = ttnn.to_memory_config(q, ttnn.DRAM_MEMORY_CONFIG)
        J, per = self._J(NKV, ST, loc)
        pos_page = 4 * pos.shape[-1] if pos is not None else 0
        fb = FBLK if (FBLK > 0 and per > PERMAX) else 0   # S17: flash blocks only where the one-block plan does not fit
        kring = rows is not None and fb == 0 and os.environ.get("INK_ATTD_KRING", "1") == "1"   # S57 (verify): K ring, L1 beside the prefetcher
        if vx is not None:
            assert rows is not None and loc and pos is not None and fb == 0 and self.vw, "vx: local verify call, one-block plan" 
        assert fb == 0 or self.vw, "flash blocks need V from the writer (INK_ATTD_VW=1)"
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, NH, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                                 ttnn.DRAM_MEMORY_CONFIG)
        x0, y0 = self.origin
        csrc = getattr(self, "_csrc", None)   # ink2 S85: (AttD instance) whose constant shards this instance reads (twin)
        cst = csrc.consts(J, NKV, NG, cpt) if csrc is not None else self.consts(J, NKV, NG, cpt)
        cmap = self.cmap
        if cmap is not None:   # ink2 S100
            from ink_crs import rect_crs
            assert len(cmap) >= NKV * J, (len(cmap), NKV, J)
            CC = lambda g, j: cmap[g * J + j]  # noqa: E731
            all_crs = rect_crs([CC(g, j) for g in range(NKV) for j in range(J)])
            comb = rect_crs([CC(g, 0) for g in range(NKV)])
            part = rect_crs([CC(g, j) for g in range(NKV) for j in range(1, J)]) if J > 1 else None
        else:
            CC = lambda g, j: ttnn.CoreCoord(x0 + j, y0 + g)  # noqa: E731
            all_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x0 + J - 1, y0 + NKV - 1))])
            comb = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x0, y0 + NKV - 1))])
            part = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0 + 1, y0), ttnn.CoreCoord(x0 + J - 1, y0 + NKV - 1))]) if J > 1 else None
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr = ttnn.RuntimeArgs()
        rc = [ttnn.RuntimeArgs(), ttnn.RuntimeArgs()]   # [partials, combiners]: one object per kernel core range
        rw = [ttnn.RuntimeArgs(), ttnn.RuntimeArgs()]
        sig = [0, 0]
        if signal is not None:
            nc_ = [self.mesh.worker_core_from_logical_core(c_) for c_ in signal[1]]
            sig = [signal[0], len(nc_)] + [v for n_ in nc_ for v in (n_.x, n_.y)]
        wargs = {}
        for g in range(NKV):
            ncs = [self.mesh.worker_core_from_logical_core(CC(g, j)) for j in range(J)]
            assert cmap is not None or len({c.y for c in ncs}) == 1, ncs
            for j in range(J):
                st0 = j * per
                nst = min(per, ST - st0)
                lc_ = CC(g, j)
                rr[lc_.x][lc_.y] = [q.buffer_address(), K.buffer_address(), V.buffer_address(), bias.buffer_address(),
                            cst.buffer_address(), self.e.buffer_address(), g, j, 0,
                            self.ident.buffer_address(), sel.buffer_address() if cpt else 0, self.vw,
                            pos.buffer_address() if pos is not None else 0, pos_page, self.kb, self.mint, fb] + \
                    (list(wait) if wait else ([0, 0] if (vx is not None or pg is not None) else [])) + \
                    ([(vx or pg)[0].buffer_address(), 4 * (vx or pg)[0].shape[-1], (vx or pg)[1], (vx or pg)[2]]
                     if (vx is not None or pg is not None) else []) + ([pg[3]] if pg is not None else []) + \
                    (list((lambda n_: (n_.x, n_.y))(self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(csrc.origin[0] + j, csrc.origin[1] + g))))
                     if csrc is not None else [])
                c = int(j == 0)
                rc[c][lc_.x][lc_.y] = [0] + ([vx[1]] if vx is not None else [])
                wa = [g, j, ncs[0].y, out.buffer_address(), V.buffer_address() if self.vw else 0, fb, nst] + \
                    ([c_.x | (c_.y << 16) for c_ in ncs] if cmap is not None else [c_.x for c_ in ncs]) + sig + (list(wait) if wait else [])
                rw[c][lc_.x][lc_.y] = wa
                wargs[(j, g)] = wa
        k8, v8 = K.dtype == ttnn.bfloat8_b, V.dtype == ttnn.bfloat8_b   # ink2 S128: BF8 K / V: whole-tile reads only
        kv8 = k8 or v8
        # ink2 S131: the verify row paths (KRING, VEXACT) are BF8-aware: CB 26 / 30 in the K / V caches' formats
        kd = lambda src, ct, rt, crs, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg,
            defines=([] if os.environ.get("INK_ATTD_CBATCH", "0") == "1" else [("ATTD_NOCBATCH", "1")])
            + [(d_, "1") for d_ in os.environ.get("INK_ATTD_DEFS", "").split("+") if d_]
            + ([("ATTD_WAIT", "1")] if wait is not None else [])
            + ([("ATTD_CSRC", "1")] if csrc is not None else [])
            + ([("ATTD_GROUPT", "1")] if rows is not None else [])
            + ([("ATTD_KRING", "1")] if kring else [])
            + ([("ATTD_VEXACT", "1")] if vx is not None else [])
            + ([("ATTD_PGRP", "1")] if pg is not None else [])
            + ([("ATTD_XY", "1")] if cmap is not None else [])
            + ([("ATTD_KPG", "1088"), ("ATTD_K8", "1")] if k8 else []) + ([("ATTD_VPG", "1088")] if v8 else []))   # ink2 S128: BF8 K / V caches
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, os.environ.get('INK_ATTD_FID', 'HiFi4')), fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in (8, 10, 12, 13, 14, 27, 28, 29):
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if vx is not None:   # 28 / 29 are bf16 FPU / matmul inputs here
            utd[28] = utd[29] = ttnn.UnpackToDestMode.Default
        cc.unpack_to_dest_mode = utd
        sb = _bits(scale)
        stg = int(os.environ.get('INK_ATTD_STAGE', '9'))
        apx = int(os.environ.get('INK_ATTD_APPROX', '0'))
        kernels = [kd("attd_reader.cpp", [DT, ST, J, nrt if nrt else ST] + acc(q, K, bias, self.ones, pos if pos is not None else self.ones), rr, all_crs, ttnn.ReaderConfigDescriptor())]
        if ONEBIN:   # bsfp4: one compute + one writer binary for partial and combiner cores (runtime flag)
            rc1, rw1 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for g in range(NKV):
                for j in range(J):
                    lc_ = CC(g, j)
                    rc1[lc_.x][lc_.y] = [int(j == 0)] + ([vx[1]] if vx is not None else [])
                    rw1[lc_.x][lc_.y] = wargs[(j, g)]
            kernels += [kd("attd_compute.cpp", [DT, 2, J, sb, stg, apx, int(cpt), it, fb], rc1, all_crs, cc),
                        kd("attd_writer.cpp", [DT, 2, J, NG, stg, int(cpt), ST, self.sem0] + acc(out, V), rw1, all_crs, ttnn.WriterConfigDescriptor())]
            part = None
        else:
            kernels += [kd("attd_compute.cpp", [DT, 1, J, sb, stg, apx, int(cpt), it, fb], rc[1], comb, cc),
                        kd("attd_writer.cpp", [DT, 1, J, NG, stg, int(cpt), ST, self.sem0] + acc(out, V), rw[1], comb, ttnn.WriterConfigDescriptor())]
        if part is not None:
            kernels += [kd("attd_compute.cpp", [DT, 0, J, sb, stg, apx, int(cpt), it, fb], rc[0], part, cc),
                        kd("attd_writer.cpp", [DT, 0, J, NG, stg, int(cpt), ST, self.sem0] + acc(out, V), rw[0], part, ttnn.WriterConfigDescriptor())]
        B, F = ttnn.bfloat16, ttnn.float32
        pk, ps = (2 * fb, fb) if fb else (per, per)   # S17: streamed CBs (K, V, bias) hold 2 blocks, per-block CBs one
        kcb = (2 * self.kb if kring else pk) * DT   # S57: the K ring (verify, one-block plan): 2 batches of kb slot tiles
        KF, VF = (ttnn.bfloat8_b if k8 else B), (ttnn.bfloat8_b if v8 else B)   # S128: the K / V CBs in the caches' formats
        spec = {0: (DT, B), 1: (kcb, KF), 2: (pk * DT, VF), 3: (pk, B), 4: (1, B), 5: (1, B), 6: (ps, F), 7: (1, F),
                8: (1, F), 9: (ps, B), 10: (1, F), 11: (DT, F), 12: (max(1, J - 1), F), 13: (ps, F), 14: (J, F),
                15: (1, F), 16: (DT, B), 17: (1, B), 18: (max(1, (J - 1) * DT), F), 19: (1, F),
                20: (1, B), 21: (DT, B), 22: (ps, B)}
        if fb:
            spec.update({26: (1, F), 27: (1, F), 28: (1, F), 29: (DT, F)})
        if vx is not None:   # S59: 26 K_new (2 tiles x DT), 27 masks (mk, nm per tile), 28 query row masks, 29 p per query, 30 V stream, 31 staging
            spec.update({26: (2 * DT, KF), 27: (4, F), 28: (vx[1], B), 29: (2 * vx[1], B), 30: (2, VF), 31: (6, B)})
        U = ttnn.uint32
        PGS = {F: 4096, B: 2048, ttnn.bfloat8_b: 1088}
        cbs = [ttnn.CBDescriptor(total_size=PGS[f] * n, core_ranges=all_crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=PGS[f])]) for i, (n, f) in spec.items()]
        for i, sz in ((23, max(64, pos_page)), (24, 64), (25, 64)):   # position page, meta for compute / writer
            cbs.append(ttnn.CBDescriptor(total_size=sz, core_ranges=all_crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=U, page_size=sz)]))
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0)
                for i in (self.sem0, self.sem0 + 1) + ((wait[0],) if wait is not None else ())]   # S35: + the wait semaphore
        ios = [q, K, V, bias, self.ones, self.e, self.ident, cst] + ([sel] if cpt else []) + ([pos] if pos is not None else []) + [out]
        if vx is not None or pg is not None:
            ios = ios + [(vx or pg)[0]]
        return kernels, cbs, ios, sems, out
