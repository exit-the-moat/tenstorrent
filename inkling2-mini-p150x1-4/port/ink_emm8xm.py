"""ink2 S68: ExpertMM8XM, the BF8 experts (MXFP8 layers 20-23) for the M tokens of a verify pass + the decode's Comb8P
combine per token, bitwise per token vs the one-token path (ExpertMM8X + Comb8P).

Launch 1 (kernels/emm8xm_*): the union of the 8M routed experts is built on the card (first appearance), each touched
expert is computed once over the 110 cores with an activation tile holding its tokens' rows (emm8x's compute: rows are
independent, so each row is that token's one-token result); gate_up + capped SwiGLU, a global barrier, then down.
Launch 2 (kernels/comb8pm_* + the unchanged comb8p_compute.cpp): per token t, the decode Comb8P on its 8 slot rows in
slot order (slot s = 8t + k -> union entry / row from the same union). Loop counts depend on the routing only through
device data, so one trace covers any routing.
Inputs: x [1,1,M,H] bf16 TILE in L1; gu / dn N-major BF8 (ink_emm8n maps, as the decode's emm8x); ids [1,1,1,8M] uint16 RM
and w [1,1,8M,1] fp32 TILE (ink_rtxm.Route8XM). Output y [1,1,M,H] bf16 (padded to 32 rows)."""
import os
import struct
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bits(f):
    return struct.unpack("<I", struct.pack("<f", float(f)))[0]


class ExpertMM8XM:
    def __init__(self, mesh, gcap=4.0, ucap=25.0, rowww=11):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        self.g = g
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        self.noc = [mesh.worker_core_from_logical_core(c) for c in self.cores]
        self.gs, self.us = 1.0 / gcap, 1.0 / ucap
        self.roww = g.x
        self._buf = {}

    def bufs(self, M, N1, N2):
        key = (M, N1, N2)
        if key not in self._buf:   # persistent DRAM (allocate before any trace capture)
            DR = ttnn.DRAM_MEMORY_CONFIG
            UM = 8 * M
            self._buf[key] = (
                ttnn.allocate_tensor_on_device(ttnn.Shape([1, UM, 32, N1 // 2]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, DR),
                ttnn.allocate_tensor_on_device(ttnn.Shape([1, UM, 32, N2]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, DR))
        return self._buf[key]

    def __call__(self, x, gu, dn, ids, w, M, K1, N1, K2, N2, y=None, kr=(0, 8)):
        mid, out = self.bufs(M, N1, N2)
        io, pd = self.build_experts(x, gu, dn, ids, M, K1, N1, K2, N2, mid, out, kr=kr)
        ttnn.generic_op(io, pd)
        if y is None:
            y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, N2]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                               ttnn.DRAM_MEMORY_CONFIG)
        io, pd = self.build_combine(out, w, ids, M, N2, y, kr=kr)
        ttnn.generic_op(io, pd)
        return y

    @staticmethod
    def _krdefs(kr):   # bsfp4 S103: only the slots k0 <= k < k1 of each token (EP: this card's share of the decode split)
        return [] if tuple(kr) == (0, 8) else [("EMM8_K0", str(kr[0])), ("EMM8_K1", str(kr[1]))]

    def build_experts(self, x, gu, dn, ids, M, K1, N1, K2, N2, mid, out, kr=(0, 8)):
        KT1, NT1, KT2, NT2 = K1 // 32, N1 // 32, K2 // 32, N2 // 32
        assert NT1 % 2 == 0 and KT2 == NT1 // 2 and KT1 % 2 == 0 and KT2 % 2 == 0 and 1 <= M <= 32
        assert x.memory_config().buffer_type == ttnn.BufferType.L1, "x in L1 (32-byte row reads)"
        bk = lambda half: next(b for b in (18, 12, 9, 6, 4, 3, 2, 1) if half % b == 0)  # noqa: E731
        BK1, BK2 = bk(KT1 // 2), bk(KT2 // 2)
        TB = 1088 if gu.dtype == ttnn.bfloat8_b else 2048
        nc = len(self.cores)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        ct = [nc, M, KT1, NT1, BK1, TB, KT2, NT2, BK2, TB, self.roww] + acc(x, gu, ids, mid, dn, out)
        n0 = self.noc[0]
        nocs = [v for c in self.noc for v in (c.x, c.y)]
        rr = ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores):
            rr[c.x][c.y] = [i, n0.x, n0.y] + [t.buffer_address() for t in (x, gu, ids, mid, dn, out)] + nocs
        dfs = self._krdefs(kr)
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=cta, runtime_args=rt, config=cfg, defines=dfs)
        fid = getattr(ttnn.MathFidelity, os.environ.get("INK_EMM_FID", "HiFi2"))   # = the decode emm8x
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False)
        kernels = [kd("emm8xm_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
                   kd("emm8xm_dm.cpp", [1] + ct, rr, ttnn.WriterConfigDescriptor()),
                   kd("emm8xm_compute.cpp", [KT1, BK1, KT2, BK2, _bits(self.gs), _bits(self.us)], [], cc)]
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        B16 = ttnn.bfloat16
        cbs = [cb(0, max(KT1, KT2), B16, 2048), cb(1, 2 * max(BK1, BK2), gu.dtype, TB), cb(2, 2 * max(BK1, BK2), gu.dtype, TB),
               cb(3, 1, ttnn.uint16, max(128, 16 * M)), cb(4, 1, ttnn.uint16, max(128, 16 * M)), cb(5, 1, ttnn.uint32, 4096),
               cb(16, int(os.environ.get("INK_EMM8XM_OUTB", "4")), B16, 2048), cb(17, 1, B16, 2048), cb(18, 1, B16, 2048)]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(5)]
        return [x, gu, ids, mid, dn, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)

    def build_combine(self, out, w, ids, M, N2, y, kr=(0, 8)):
        HT = N2 // 32
        nct = max(d for d in range(1, HT + 1) if HT % d == 0 and d * M <= len(self.cores))   # cores per token
        per = HT // nct
        cores = self.cores[:M * nct]
        from ink_crs import rect_crs
        crs = rect_crs(cores)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            t, j = i // nct, i % nct
            rr[c.x][c.y] = [t, j * per, per, out.buffer_address(), w.buffer_address(), ids.buffer_address()]
            rw[c.x][c.y] = [t, j * per, per, y.buffer_address()]
            rc[c.x][c.y] = [per]
        dfs = self._krdefs(kr)
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg, defines=dfs)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        cbs = [cb(0, per, ttnn.bfloat16, 2048), cb(1, 1, ttnn.float32, 4096), cb(2, 1, ttnn.float32, 4096),
               cb(3, 1, ttnn.bfloat16, per * 8 * 128), cb(4, 1, ttnn.uint16, max(128, 16 * M)), cb(16, 2, ttnn.bfloat16, 2048)]
        kernels = [kd("comb8pm_reader.cpp", [M, HT] + acc(out, w, ids), rr, ttnn.ReaderConfigDescriptor()),
                   kd("comb8pm_writer.cpp", acc(y), rw, ttnn.WriterConfigDescriptor()),
                   kd("comb8p_compute.cpp", [], rc, cc)]
        return [out, w, ids, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


class ExpertMM8XMEP(ExpertMM8XM):
    """bsfp4 S103: the BF8 experts of an M-row verify pass with the decode's EP slot split (ink_ep.slot_range): card c
    computes the union of its own slots only (k in [c 8 / n, (c + 1) 8 / n) of every token) and combines them with the
    other slots' rows and weights zero (as Comb8PEP), so y_c is card c's partial [1, 1, M, H], per token bitwise the
    decode EP's per-card combine. One ProgramDescriptor per card per launch (MeshProgramDescriptor)."""

    def __call__(self, x, gu, dn, ids, w, M, K1, N1, K2, N2, y=None, kr=None):
        from ink_ep import card_ranges, slot_range
        mid, out = self.bufs(M, N1, N2)
        if y is None:
            y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, N2]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                               ttnn.DRAM_MEMORY_CONFIG)
        rngs = card_ranges(self.mesh)
        n = len(rngs)
        for build, args in ((self.build_experts, (x, gu, dn, ids, M, K1, N1, K2, N2, mid, out)),
                            (self.build_combine, (out, w, ids, M, N2, y))):
            mpd, io = ttnn.MeshProgramDescriptor(), None
            for c, r in enumerate(rngs):
                io, pd = build(*args, kr=slot_range(c, n))
                mpd[r] = pd
            ttnn.generic_op(io, mpd)
        return y
