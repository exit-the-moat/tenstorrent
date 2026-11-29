"""ink2 INK_EMM8X: the BF8 experts of the MXFP8 layers (20-23) as ONE program (kernels/emm8x_*): gate_up with the capped
SwiGLU fused (gate n / up n paired on one core, bf16 + cswip's exact SFPU sequence: bitwise = emm8n + cswip), then down,
without a global barrier (per-slot counters on the coordinator, phase 1 pairs strided over the cores, phase 2 jobs
weighted against each core's phase 1 load). Weights: bsfp4's N-major copies (l20-23 *_nmaj, ink_emm8n.nmajor_experts)."""
import os
import struct
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bits(f):
    return struct.unpack("<I", struct.pack("<f", float(f)))[0]


class ExpertMM8X:
    def __init__(self, mesh, gcap=4.0, ucap=25.0):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        self.gs, self.us = 1.0 / gcap, 1.0 / ucap
        self.r = float(os.environ.get("INK_EMM8X_R", "1.5"))

    def __call__(self, x, gu, dn, ids, nslot, K1, N1, K2, N2):
        """x [1,1,1,K1] bf16 TILE; gu / dn N-major BF8; ids uint16 [1,1,1,nslot] -> out [1,nslot,1,N2] bf16 (row 0)."""
        io, pd, out = self.build(x, gu, dn, ids, nslot, K1, N1, K2, N2)
        ttnn.generic_op(io, pd)
        return out

    def build(self, x, gu, dn, ids, nslot, K1, N1, K2, N2, slots=None, mid=None, out=None, signal=None):
        """slots = (s0, s1): only those slots' pairs / down jobs (EP per card; shared mid / out across cards)."""
        s0, s1 = slots if slots is not None else (0, nslot)
        KT1, NT1, KT2, NT2 = K1 // 32, N1 // 32, K2 // 32, N2 // 32
        assert NT1 % 2 == 0 and KT2 == NT1 // 2 and KT1 % 2 == 0 and KT2 % 2 == 0 and nslot <= 8
        bk = lambda half: next(b for b in (18, 12, 9, 6, 4, 3, 2, 1) if half % b == 0)  # noqa: E731
        BK1, BK2 = bk(KT1 // 2), bk(KT2 // 2)
        TB = 1088 if gu.dtype == ttnn.bfloat8_b else 2048
        nc = len(self.cores)
        L1 = ttnn.L1_MEMORY_CONFIG
        if mid is None:
            mid = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nslot, 1, N1 // 2]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, L1)
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nslot, 1, N2]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, L1)
        # phase 1: pairs (slot, n < NT1/2) of slots s0..s1-1 strided over the cores
        p0, npair = s0 * NT1 // 2, (s1 - s0) * NT1 // 2
        cnt = [len(range(i, npair, nc)) for i in range(nc)]
        js1 = [(2 * (p0 + i), 2 * cnt[i]) for i in range(nc)]
        # phase 2: down jobs weighted against the phase 1 load (down tile cost r x a gate_up tile), least loaded first
        n2 = (s1 - s0) * NT2
        t1 = [2 * c * KT1 for c in cnt]
        tgt = (sum(t1) + n2 * KT2 * self.r) / nc
        raw = [max(0.0, (tgt - t) / (KT2 * self.r)) for t in t1]
        sc = n2 / sum(raw)
        raw = [v * sc for v in raw]
        k = [int(v) for v in raw]
        for i in sorted(range(nc), key=lambda i: raw[i] - k[i], reverse=True)[:n2 - sum(k)]:
            k[i] += 1
        js2, j = [None] * nc, s0 * NT2
        for i in sorted(range(nc), key=lambda i: (t1[i], i)):
            js2[i] = (j, k[i]); j += k[i]
        mx1, mx2 = max(cnt), max(k)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        ct = [nc, KT1, NT1, BK1, 1, 1, nslot, TB, 0, KT2, NT2, BK2, 0, 0, nslot, TB, 0] + acc(x, gu, ids, mid, dn, out)
        n0 = self.mesh.worker_core_from_logical_core(self.cores[0])
        rr, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores):
            (a1, b1), (a2, b2) = js1[i], js2[i]
            rr[c.x][c.y] = [n0.x, n0.y, a1, b1, a2, b2] + [t.buffer_address() for t in (x, gu, ids, mid, dn, out)]
            if signal is not None:   # bsfp4 S38: chain signal args at the end (BS_SIGA = their index), each core bumps once
                siga = len(rr[c.x][c.y])
                rr[c.x][c.y] = list(rr[c.x][c.y]) + [signal[0], len(signal[1])] + [
                    v for cc_ in signal[1] for v in (lambda n_: (n_.x, n_.y))(self.mesh.worker_core_from_logical_core(cc_))]
            rc[c.x][c.y] = [b1, a1, b2, a2] + [(a2 + q) // NT2 for q in range(b2)]
        kd = lambda src, cta, rt, cfg, dfs=(): ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=cta, runtime_args=rt, config=cfg, defines=list(dfs))
        sdf = [("BS_SIGA", str(siga))] if signal is not None else []
        fid = getattr(ttnn.MathFidelity, os.environ.get("INK_EMM_FID", "HiFi2"))
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False)
        kernels = [kd("emm8x_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor(), sdf),
                   kd("emm8x_dm.cpp", [1] + ct, rr, ttnn.WriterConfigDescriptor(), sdf),
                   kd("emm8x_compute.cpp", [KT1, BK1, 1, 1, KT2, BK2, 0, 0, _bits(self.gs), _bits(self.us)], rc, cc)]
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        B16 = ttnn.bfloat16
        cbs = [cb(0, max(KT1, 2 * KT2), B16, 2048), cb(1, 2 * max(BK1, BK2), gu.dtype, TB), cb(2, 2 * max(BK1, BK2), gu.dtype, TB),
               cb(3, 1, ttnn.uint16, 64), cb(4, 1, ttnn.uint16, 64), cb(16, max(1, mx1, mx2), B16, 2048),
               cb(17, 1, B16, 2048), cb(18, 1, B16, 2048)]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(4, 13)]
        return [x, gu, ids, mid, dn, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs), out


class ExpertMM8XEP(ExpertMM8X):
    """ink2: emm8x per card with the EP slot split (ink_ep.slot_range), one ProgramDescriptor per card."""

    def __call__(self, x, gu, dn, ids, nslot, K1, N1, K2, N2, signal=None):
        from ink_ep import card_ranges, slot_range
        L1 = ttnn.L1_MEMORY_CONFIG
        mid = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nslot, 1, N1 // 2]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, L1)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nslot, 1, N2]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, L1)
        rngs = card_ranges(self.mesh)
        mpd, io = ttnn.MeshProgramDescriptor(), None
        for c, r in enumerate(rngs):
            io, pd, _ = self.build(x, gu, dn, ids, nslot, K1, N1, K2, N2, slots=slot_range(c, len(rngs), nslot), mid=mid, out=out,
                                   signal=signal)
            mpd[r] = pd
        ttnn.generic_op(io, mpd)
        return out
