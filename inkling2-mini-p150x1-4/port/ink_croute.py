"""bsfp4 S35: on-card prefill routing (kernels/croute_*): router logits (fp32 [1,1,M,WT*32] TILE, on device) ->
top-K per token (sigmoid + bias, the decode rtx rule: ties keep the lower expert id; rtx weight order), then the slot
grouping of ink_prefill.moe_emm (groups of <= 32 tokens per expert, exclusive scan, rank in (token, k) order) on
core 0. Outputs are device tensors (uint32 / fp32 ROW_MAJOR single-page rows); the host reads back only cnt
([E + 32], cnt[E] = S) for its control flow (S, sid, used experts). With NM > 1 (mesh prefill, ink2 S39) the program
also writes this card's even split: gidxc (slots [card*Sp, (card+1)*Sp), zero padded) and skc (k-major combine
index, Sp*32 for pairs owned by another card)."""
import os
import struct
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
RM = ttnn.ROW_MAJOR_LAYOUT


def slot_order(nown):
    """bsfp4 router step 1: the slot space's expert order modulus (card-major: e % N first). Default = the expert owners
    (1 card: 1 = the expert-id order); INK_CR_ORD overrides (a 1-card test of the reordering). CRoute and PfgMM must agree."""
    v = os.environ.get("INK_CR_ORD")
    return int(v) if v else int(nown)


class CRoute:
    def __init__(self, mesh, E, K, scale, pfg=False):
        self.mesh, self.E, self.K, self.pfg = mesh, E, K, pfg
        g_ = mesh.compute_with_storage_grid_size()
        self.pfg_nc = g_.x * g_.y
        self.pfg_rw = int(os.environ.get("INK_PFG_RW", "320"))
        self.pfg_cm = (int(os.environ.get("INK_PFG_CMAX_GU", "2")), int(os.environ.get("INK_PFG_CMAX_DN", "4")))
        self.pfg_np = (36, 72)   # Inkling: gate_up 2 I / 32 / 2 column pairs, down H / 32 columns
        self.scale_bits = struct.unpack("<I", struct.pack("<f", float(scale)))[0]
        self._bias = {}

    def bias_tiles(self, rbias):
        """rbias torch [E] (or [1, E]) -> fp32 [1, 1, 32, E] TILE (every row = the bias), cached per tensor."""
        key = id(rbias)
        t = self._bias.get(key)
        if t is None:
            b = torch.as_tensor(rbias).float().reshape(1, -1)[:, :self.E].repeat(32, 1).reshape(1, 1, 32, self.E)
            t = (rbias, ttnn.from_torch(b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh))
            self._bias[key] = t
        return t[1]

    def __call__(self, lg, rbias, M, n, NM=1, card=0, mesh_cards=False):
        """mesh_cards (bsfp4 S42, mesh prefill): one launch on a 1 x NM mesh, card = the coordinate index of each card
        (each card writes its own gidxc / skc split; the other outputs are identical on every card)."""
        if mesh_cards:
            outs = self._alloc(M, NM)
            mpd = ttnn.MeshProgramDescriptor()
            for c in range(NM):
                r_ = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, c), ttnn.MeshCoordinate(0, c))
                ios, mpd[r_] = self._desc(lg, rbias, M, n, NM, c, outs)
            ttnn.generic_op(ios, mpd)
            return outs
        outs = self._alloc(M, NM)
        ios, pd = self._desc(lg, rbias, M, n, NM, card, outs)
        ttnn.generic_op(ios, pd)
        return outs

    def _alloc(self, M, NM):
        E, K = self.E, self.K
        MK = M * K
        SMAX = MK // 32 + E
        al = lambda shape, dt: ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dt, RM, self.mesh, ttnn.DRAM_MEMORY_CONFIG)  # noqa: E731
        o = dict(ids=al([M, K], ttnn.uint32), w=al([M, K], ttnn.float32), gidx=al([1, SMAX * 32], ttnn.uint32),
                 sidx=al([1, MK], ttnn.uint32), sk=al([1, MK], ttnn.uint32), wk=al([1, MK], ttnn.float32),
                 cnt=al([1, E + 32], ttnn.uint32), SMAX=SMAX)
        if NM > 1 and not self.pfg:
            o["gidxc"], o["skc"] = al([1, SMAX * 32], ttnn.uint32), al([1, MK], ttnn.uint32)
        if self.pfg:   # PF2b: the split outputs' slots carry the PFG row map / weights; PF4: the two job tables (PF5: any NM)
            o["gidxc"], o["skc"] = al([1, SMAX * 32], ttnn.uint32), al([1, SMAX * 32], ttnn.float32)
            o["rmap"], o["wrow"] = o["gidxc"], o["skc"]
            o["tgu"], o["tdn"] = al([1, 1, self.pfg_nc, self.pfg_rw], ttnn.uint32), al([1, 1, self.pfg_nc, self.pfg_rw], ttnn.uint32)
            o["idsc"], o["wc"] = al([1, MK], ttnn.uint32), al([1, MK], ttnn.float32)   # CR_COMPACT: packed rows for core 0
        elif NM == 1:
            o["gidxc"], o["skc"] = o["gidx"], o["sk"]
        return o

    def _desc(self, lg, rbias, M, n, NM, card, o):
        E, K = self.E, self.K
        NOWN = NM
        if self.pfg:   # PF5: the kernel groups the full union on every card (NM = 1); ownership only in the job tables
            NM = 1
        ET, WT, MT = E // 32, lg.shape[-1] // 32, M // 32
        MK = M * K
        SMAX = MK // 32 + E
        bt = self.bias_tiles(rbias)
        idsT, wT, gidx, sidx, sk, wk, cnt, gc, skc = (o[k_] for k_ in ("ids", "w", "gidx", "sidx", "sk", "wk", "cnt", "gidxc", "skc"))
        g = self.mesh.compute_with_storage_grid_size()
        nact = min(MT, g.x * g.y)
        per, ex = divmod(MT, nact)
        cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nact)]
        last = cores[-1]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, last.y))]) if last.y > 0 else \
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(last.x, 0))])
        allc = [ttnn.CoreCoord(x, y) for r in crs.ranges() for y in range(r.start.y, r.end.y + 1) for x in range(r.start.x, r.end.x + 1)]
        c0 = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        r0 = 0
        for i, c in enumerate(allc):
            nr = (per + (1 if i < ex else 0)) if i < nact else 0
            rr[c.x][c.y] = [lg.buffer_address(), bt.buffer_address(), r0, nr, int(i == 0), M]
            rw[c.x][c.y] = [M, n, r0, nr, nact, c0.x, c0.y, int(i == 0), card, idsT.buffer_address(), wT.buffer_address(),
                            gidx.buffer_address(), sidx.buffer_address(), sk.buffer_address(), wk.buffer_address(),
                            cnt.buffer_address(), gc.buffer_address(), skc.buffer_address()] + \
                ([o["tgu"].buffer_address(), o["tdn"].buffer_address(), o["idsc"].buffer_address(), o["wc"].buffer_address()]
                 if (self.pfg and NM == 1) else [])
            rc[c.x][c.y] = [nr]
            r0 += nr
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg, defines=[(d_, "1") for d_ in os.environ.get("INK_CR_DEFS", "").split("+") if d_] + ([("CR_ORD", str(slot_order(NOWN)))] if slot_order(NOWN) > 1 else []) + ([("CR_NOTAB", "1")] if os.environ.get("INK_PFG_SELF", "1") == "1" else []) + ([("CR_PFG", "1"), ("PFG_NC", str(self.pfg_nc)), ("PFG_RW", str(self.pfg_rw)), ("PFG_NP_GU", str(self.pfg_np[0])), ("PFG_NP_DN", str(self.pfg_np[1])), ("PFG_CM_GU", str(self.pfg_cm[0])), ("PFG_CM_DN", str(self.pfg_cm[1])), ("PFG_NOWN", str(NOWN))] + ([("CR_COMPACT", "1")] if os.environ.get("INK_CR_COMPACT", "1") == "1" else []) + ([("CR_FAST", "1")] if os.environ.get("INK_CR_FAST", "1") == "1" else []) + ([("CR_SPLIT", "1")] if split else []) if self.pfg and NM == 1 else []))
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[0] = utd[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        F32 = ttnn.float32
        cb = lambda i, nb, fmt, page, where=crs: ttnn.CBDescriptor(total_size=page * nb, core_ranges=where,  # noqa: E731
                                                                   format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        core0 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        split = (self.pfg and NM == 1 and os.environ.get("INK_CR_FAST", "1") == "1" and os.environ.get("INK_CR_SPLIT", "0") == "1")
        big = (2 * MK + SMAX * 32 + 3 * MK + 4 * E + 32 + SMAX * 32 + MK + (SMAX * 32 if self.pfg else 0) + 16) * 4
        if self.pfg:   # the staged job-table rows (from the CB start, see croute_writer.cpp): rows + 64-byte slack per core
            stg = max(self.pfg_np[0] * (E + SMAX // self.pfg_cm[0] + 1), self.pfg_np[1] * (E + SMAX // self.pfg_cm[1] + 1)) + 16 * (self.pfg_nc + 1)
            if stg > 5 * MK + SMAX * 32:
                big += stg * 4
        cbs = [cb(0, ET, F32, 4096), cb(1, ET, F32, 4096), cb(16, ET, F32, 4096), cb(17, ET, F32, 4096),
               cb(2, 1, ttnn.uint32, 8192), cb(3, 1, ttnn.uint32, big, core0)]
        kernels = [
            ttnn.KernelDescriptor(kernel_source=f"{KDIR}/croute_reader.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=crs, compile_time_args=[ET, WT] + acc(lg, bt), runtime_args=rr,
                                  config=ttnn.ReaderConfigDescriptor(),
                                  defines=([("CR_SPLIT", "1"), ("CR_K", str(K)), ("CR_SMAX", str(SMAX))] if split else [])),
            kd(os.environ.get("INK_CR_WRITER", "croute_writer.cpp"), [ET, K, self.scale_bits, SMAX, NM] + acc(idsT, wT, gidx, sidx, sk, wk, cnt, gc, skc)
               + (acc(o["tgu"], o["tdn"], o["idsc"], o["wc"]) if (self.pfg and NM == 1) else []), rw,
               ttnn.WriterConfigDescriptor()),
            kd("croute_compute.cpp", [ET], rc, cc),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0)]
        return ([lg, bt, idsT, wT, gidx, sidx, sk, wk, cnt] + ([gc, skc] if (NM > 1 or self.pfg) else [])
                + ([o["tgu"], o["tdn"], o["idsc"], o["wc"]] if (self.pfg and NM == 1) else []),
                ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
