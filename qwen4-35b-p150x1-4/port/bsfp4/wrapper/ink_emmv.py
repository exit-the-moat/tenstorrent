"""bsfp4 S44-S49 ExpertMMV: the speculation verify pass's routed experts for M tokens (M = 1 + drafts <= 8).

x [1, 1, M, H] bf16 TILE (L1), ids [1, 1, 1, 8 M] uint16 ROW_MAJOR (slot s = 8 t + k, the top-8 of token t) ->
mid [1, 8 M, 1, I] (capped SwiGLU of gate_up) -> out [1, 8 M, 1, H] (down), per slot bitwise equal to the 1-token
emm4x slot rows. Every touched expert's columns are read and decoded once per call; the M pass runs once per routed
slot pair (kernels/emmv_*: grouping and job split on the card, so a trace covers any routing).
  __call__ / fused(): both phases in ONE program (S49: a global barrier between them, CBs rewound); phase(): one phase
  per program (S44). EP shares: kr = (k0, k1) slot positions, em = (n, c) experts with e % n == c (S48); launches go
  through self._run (ink_ep collects one descriptor per card)."""
import math
import os
import ttnn

import ink_bsfp4 as B

KDIR = B.KDIR


class ExpertMMV:
    def __init__(self, mesh, rect=None, D=None, RB=None, WD=None, PK=None):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        r = rect or os.environ.get("INK_EMMV_CORES", f"{g.x}x{g.y}")
        self.w, self.h = (int(v) for v in r.split("x"))
        self.cores = [ttnn.CoreCoord(i % self.w, i // self.w) for i in range(self.w * self.h)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.w - 1, self.h - 1))])
        self.D = D or int(os.environ.get("INK_EMMV_D", "2"))
        self.RB = RB or int(os.environ.get("INK_EMMV_RB", "36"))   # S49: RB 16 costs ~4 % (472 vs 454 us at M=8)
        self.WD = WD if WD is not None else int(os.environ.get("INK_EMMV_WD", "20"))
        self.WPASS = os.environ.get("INK_EMMV_WPASS", "1") == "1"   # S99: jobs weigh WD + WR x passes (ceil(R / PK)), WR 20
        self.WR = int(os.environ.get("INK_EMMV_WR", "20" if self.WPASS else "10"))   # S47: job weight WD + WR x R (sweep: WD 20 best)
        self.PK = PK or int(os.environ.get("INK_EMMV_PK", "2"))   # S45: slots per M pass (token pairs, bitwise)
        self.FUSED = int(os.environ.get("INK_EMMV_FUSED", "4"))   # S49: __call__ as one program for M <= FUSED (M = 8 fused
        # does not fit L1 at RB 36: 469 us at RB 16 vs 454 for two programs at RB 36)
        self.defs = [("BS_ROWACT", "1")] if os.environ.get("INK_BSFP4_ROWACT", "1") == "1" else []
        if os.environ.get("INK_EMMV_S91", "1") == "1":   # S91: bitwise sapply2 scale hoist + one matmul init per octet (-0.16 us/slot)
            self.defs += [("BS_SA2_HOIST", "1"), ("BS_MMI1", "1")]
        if self.WPASS:
            self.defs.append(("EMMV_WPASS", "1"))
        if os.environ.get("INK_EMMV_S94", "1") == "1":   # S94: P cleared by ZEROACC instead of SFPU stores (-0.2 us/slot, bitwise)
            self.defs += [("BS_SA2_NOZ", "1"), ("BS_SA2_ZA", "1")]
        self.defs += [((d.split("=") + ["1"])[0], (d.split("=") + ["1"])[1]) for d in os.environ.get("INK_EMMV_DEFS", "").replace("+", ",").split(",") if d]
        self.fid = getattr(ttnn.MathFidelity, os.environ.get("INK_BSFP4_FID", "HiFi2" if B.SWAP else "HiFi3"))
        # bsfp4 S90: routed slots per run of an expert (M <= 32 rows; experts with more slots get several runs)
        self.RMAX = int(os.environ.get("INK_EMMV_RMAX", "8"))
        self.PACK = os.environ.get("INK_EMMV_PACK", "1") == "1"
        self.GSEQ = os.environ.get("INK_EMMV_GSEQ", "auto")   # S97: "auto" = on above 16 rows (+1-2.5 % time, -KT x 2 KB L1)
        if self.RMAX != 8:
            self.defs.append(("EMMV_RMAX", str(self.RMAX)))
        assert B.DECF == ttnn.bfloat16, "emmv: bf16 decode only"
        assert B.SWAP, "emmv: the transposed (SWAP) layout only"

    def _launch(self, M, ids, phases, kr, em, comb=None):
        """phases: [(a, w, out, act)], 1 or 2 (fused: gate_up + act, then down after a global barrier); comb = (wts, y):
        S51 combine after the down phase (y[t] = sum_k w[t, k] out[8 t + k], the decode tail's combine per token)."""
        BT, D, RB, nc = B.BT, self.D, self.RB, len(self.cores)
        NS = 8 * M
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        fused = len(phases) == 2
        blocks = []
        for (a, w, out, act) in phases:
            assert w.KT % BT == 0 and BT % 4 == 0 and RB >= D and M <= 32
            assert a.memory_config().buffer_type == ttnn.BufferType.L1
            blocks.append([w.KT, w.NT, int(act), w.spg, w.goff] + acc(w.codes, w.scales, a, out))
        ida = acc(ids)
        P1 = 14 + len(ida)
        P2 = P1 + len(blocks[0])
        PC = 0
        cblk = []
        if comb is not None:
            assert not phases[-1][3], "the combine follows the down phase"
            HT = phases[-1][1].NT
            assert HT <= nc
            PC = P2 + (len(blocks[1]) if fused else 0)
            cblk = [HT] + acc(phases[-1][2], comb[0], comb[1])
        ct = [M, D, RB, BT, nc, self.WD, self.WR, self.PK, self.w, int(fused), P1, P2, PC] + ida + blocks[0] + (blocks[1] if fused else []) + cblk
        nocs = [v for c in self.cores for v in (lambda n: (n.x, n.y))(self.mesh.worker_core_from_logical_core(c))]
        rr, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores):
            args = [i, kr[0], kr[1], em[0] | (0x10000 if len(em) > 2 and em[2] else 0), em[1], ids.buffer_address(), nocs[0], nocs[1]] + nocs
            for (a, w, out, act) in phases:
                args += [w.codes.buffer_address(), w.scales.buffer_address(), a.buffer_address(), out.buffer_address()]
            if comb is not None:
                args += [phases[-1][2].buffer_address(), comb[0].buffer_address(), comb[1].buffer_address()]
            rr[c.x][c.y] = args
            rc[c.x][c.y] = [M if (comb is not None and i < HT) else 0]
        # S92: packed mid / out ([1, 1, 8 M, cols]: slot s = row s, 32x less L1 than one tile per slot); all or none
        for (_, _, t, _) in phases:   # S98: the 32 B row gathers / writes are L1-only (DRAM rows came back wrong: 64 B alignment)
            assert t.memory_config().buffer_type == ttnn.BufferType.L1, "emmv: mid / out must be in L1 (packed: ~16 KB per core at M = 32)"
        pk = [int(t.shape[1]) == 1 for (_, _, t, _) in phases]
        pk += [int(a.shape[1]) == 1 for (a, _, _, act) in phases if not act]   # the down phase reads mid in the same layout
        assert all(pk) or not any(pk), "emmv: mid and out both packed or both per-slot tiles"
        defs = self.defs + ([("EMMV_PACK", "1")] if pk[0] else []) + ([("EMMV_GSEQ", "1")] if self._gseq(M) else [])
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=cta, runtime_args=rt, config=cfg, defines=defs)
        w1, act1 = phases[0][1], phases[0][3]
        KT2 = phases[1][1].KT if fused else 0
        kernels = [
            kd("emmv_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
            kd("emmv_dm.cpp", [1] + ct, rr, ttnn.WriterConfigDescriptor()),
            kd("emmv_compute.cpp", [BT, int(B.SWAP), self.PK, M, int(fused), w1.KT, int(act1), KT2, int(comb is not None)], rc,
               ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, fp32_dest_acc_en=True, math_approx_mode=False)),
        ]
        # CB capacities: a whole multiple of every phase's record (each phase starts at the CB start after the rewind)
        kts = [w.KT for (_, w, _, _) in phases]
        nso = [(k + 15) // 16 for k in kts]
        nsub = [2 if act else 1 for (_, _, _, act) in phases]
        PM = -(-min(M, self.RMAX) // self.PK)   # S90: activation sets per run of an expert
        if fused:
            assert kts[0] % kts[1] == 0, kts
        gseq = self._gseq(M)   # S97: the gate_up phase decodes gate and up in sequence (cb_dec = one sub-job)
        dec = math.lcm(*kts) if gseq else math.lcm(*[s * k for s, k in zip(nsub, kts)])
        sbs = math.lcm(*[s * n for s, n in zip(nsub, nso)])
        scs = 2 * math.lcm(*nso)
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [
            cb(0, BT * RB, ttnn.bfloat4_b, 512),
            cb(1, scs, ttnn.DataType.FP8_E4M3, 1024),
            cb(2, PM * max(kts), ttnn.bfloat16, 2048),   # one activation set (all passes of an expert); phase 2 a whole fraction
            cb(3, 4, ttnn.bfloat16, 2048),
            cb(5, 1, ttnn.uint32, 4096),
            cb(6, 1, ttnn.uint16, max(64, 2 * NS)), cb(7, 1, ttnn.uint16, max(64, 2 * NS)),
            cb(16, 4, ttnn.bfloat16, 2048),   # pushes of PK <= 2 pages, never across the end
            cb(24, dec, B.DECF, B.DECB),
            cb(25, sbs, ttnn.bfloat16, 2048),
            cb(26, 2 * PM if gseq else 2, ttnn.bfloat16, 2048),   # S97: every pass's parked gate rows of a job
        ]
        if comb is not None:   # S51 combine: TD, TW (fp32), y rows, weight staging, the y tile
            cbs += [cb(12, 2, ttnn.bfloat16, 2048), cb(13, 2, ttnn.float32, 4096), cb(14, 2, ttnn.bfloat16, 2048),
                    cb(15, 1, ttnn.float32, 4096 * max(3, -(-8 * M // 32) + 1)), cb(17, 1, ttnn.bfloat16, 2048)]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(5)] if (fused or comb is not None) else []
        io = [ids] + [t for (a, w, out, _) in phases for t in (a, w.codes, w.scales, out)] + (list(comb) if comb is not None else [])
        self._run(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))

    def _gseq(self, M):
        g = self.GSEQ
        return self.PK == 2 and (g in (True, "1") or (g == "auto" and M > 16))

    def _pk(self, *ts):   # S92: packed unless the caller passes a per-slot-tile tensor (then both stay per-slot tiles)
        return self.PACK and all(t is None or int(t.shape[1]) == 1 for t in ts)

    def _alloc(self, M, NT, act, pack=None):
        pack = self.PACK if pack is None else pack
        shp = [1, 1, 8 * M, (NT // 2 if act else NT) * 32] if pack else [1, 8 * M, 1, (NT // 2 if act else NT) * 32]
        return ttnn.allocate_tensor_on_device(ttnn.Shape(shp), ttnn.bfloat16,
                                              ttnn.TILE_LAYOUT, self.mesh, ttnn.L1_MEMORY_CONFIG)

    def phase(self, a, w, ids, M, act, out=None, kr=(0, 8), em=(1, 0)):
        """one phase as its own program. kr = (k0, k1): only the slots s = 8 t + k with k0 <= k < k1 (EP: this card's
        share; the other rows of out are left untouched); em = (n, c): only experts e with e % n == c (EP by expert:
        every touched expert is read once on exactly one card, the dedup across tokens stays whole); em = (n, c, 1): balanced
        owners (S53, a deterministic greedy over the union by weight on every core, same result on every card)."""
        out = out if out is not None else self._alloc(M, w.NT, act)
        self._launch(M, ids, [(a, w, out, act)], kr, em)
        return out

    def _yalloc(self, M, dn):
        return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, dn.NT * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                              ttnn.L1_MEMORY_CONFIG)

    def fused(self, x, gu, dn, ids, M, mid=None, out=None, kr=(0, 8), em=(1, 0), w=None, y=None):
        """both phases in one program (gate_up + act -> mid, barrier, down -> out); with w ([1, 1, 8 M, 1] fp32 TILE, slot
        order) also the combine y [1, 1, M, H] (rows >= M zero), returned as the third value."""
        pk = self._pk(mid, out)
        mid = mid if mid is not None else self._alloc(M, gu.NT, True, pk)
        out = out if out is not None else self._alloc(M, dn.NT, False, pk)
        if w is not None and y is None:
            y = self._yalloc(M, dn)
        self._launch(M, ids, [(x, gu, mid, True), (mid, dn, out, False)], kr, em, comb=(w, y) if w is not None else None)
        return (mid, out) if w is None else (mid, out, y)

    def __call__(self, x, gu, dn, ids, M, mid=None, out=None, kr=(0, 8), em=(1, 0), w=None, y=None):
        """-> (mid, out), or (mid, out, y) with the routing weights w (the combine, S51)."""
        if M <= self.FUSED:
            return self.fused(x, gu, dn, ids, M, mid, out, kr, em, w, y)
        pk = self._pk(mid, out)
        mid = self.phase(x, gu, ids, M, True, mid if mid is not None else self._alloc(M, gu.NT, True, pk), kr, em)
        out = out if out is not None else self._alloc(M, dn.NT, False, pk)
        if w is not None and y is None:
            y = self._yalloc(M, dn)
        self._launch(M, ids, [(mid, dn, out, False)], kr, em, comb=(w, y) if w is not None else None)
        return (mid, out) if w is None else (mid, out, y)

    def _run(self, io, pd):
        """launch hook (EP: collect one descriptor per card into a MeshProgramDescriptor)."""
        ttnn.generic_op(io, pd)
