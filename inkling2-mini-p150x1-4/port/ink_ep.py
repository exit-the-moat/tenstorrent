"""ink2: Inkling-2-Mini with expert parallelism over a 1 x N mesh (devices 0+3 at N = 2).

Experts ("slot EP"): every card holds all 128 experts of a layer (the 1-card bsfp4 / BF8 caches, replicated: a card
already holds the whole 1-card model, so this costs no extra cache), and the 8 routed slots of a token are split
statically: card c computes slots c*8/N .. (c+1)*8/N - 1 at full width (both expert matmuls), the combine sums only
its own slots, and the existing all-reduce after the combine adds the cards. Balanced by construction at batch 1
(expert-id EP leaves the slowest card with ~5.1 of 8 experts at N = 2, see ep_route.py), no K padding (TP=4 pads the
down K 288 -> 384), and longer, fewer jobs per program than TP along the intermediate dim. One program per card
with different runtime args: ttnn.MeshProgramDescriptor (one ProgramDescriptor per mesh coordinate).

Attention (INK_EP_ATT): "tp" = by heads as ink_tp (all-reduce after wo), "rep" = replicated on every card (no
all-reduce after wo: 48 fewer CCLs per token, every card reads the full attention weights).
The LM head stays vocab-sharded; everything else replicated as in ink_tp.
"""
import os
import re
import ttnn

import ink_w as W
import ink_tt as T
import ink_tp as TP
from ink_tt import InklingTT, BF16, F32
from ink_moe import ExpertMM, TILE_BYTES
from ink_bsfp4 import ExpertMM4, BT, SWAP
from ink_comb8 import Comb8P
from ink_crs import rect_crs

ATT = os.environ.get("INK_EP_ATT", "tp")
KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def card_ranges(mesh):
    n = mesh.get_num_devices()
    return [ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, c), ttnn.MeshCoordinate(0, c)) for c in range(n)]


def slot_range(c, n, k=W.K):
    n = int(os.environ.get("INK_EMU_N", "0")) or n   # shape emulation: slots per card as for EMU cards
    return c * k // n, (c + 1) * k // n


def _split(jlo, jhi, cores):
    """jobs jlo..jhi-1 over the cores (first ones get the extra job) -> [(j0, nj)] per core, max nj."""
    jobs, nc = jhi - jlo, len(cores)
    per, extra = divmod(jobs, nc)
    out, j0 = [], jlo
    for i in range(nc):
        nj = per + (1 if i < extra else 0)
        out.append((j0, nj))
        j0 += nj
    return out, per + (1 if extra else 0)


class ExpertMM4EP(ExpertMM4):
    """ExpertMM4 where card c runs only the jobs of its slots: the base class's job range (jlo, jhi; bsfp4 8baadfa,
    incl. act pairs and no prefetch on idle cores) per card, one ProgramDescriptor per card in a MeshProgramDescriptor.
    Out rows of the other slots are left untouched."""

    def __call__(self, a, w, ids, nslot, shared_a, out=None, act=False):
        OD = 2 if act else 1
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nslot, 1, w.NT * 32 // OD]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                 self.mesh, ttnn.L1_MEMORY_CONFIG)
        rngs = card_ranges(self.mesh)
        descs = []
        self._run = lambda io, pd: descs.append((io, pd))
        try:
            for c in range(len(rngs)):
                s0, s1 = slot_range(c, len(rngs), nslot)
                ExpertMM4.__call__(self, a, w, ids, nslot, shared_a, out=out, act=act, jlo=s0 * w.NT, jhi=s1 * w.NT)
        finally:
            del self._run
        mpd = ttnn.MeshProgramDescriptor()
        for r, (io, pd) in zip(rngs, descs):
            mpd[r] = pd
        ttnn.generic_op(descs[0][0], mpd)
        return out

    def fused(self, x, gu, dn, ids, nslot, tail=None, **kw):
        if tail is not None and isinstance(tail[0], str) and tail[0] == "partial":   # ink2 BS_TAILP: + the own-slot combine row, one shared output
            H = dn.NT * 32
            pout = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                                  ttnn.DRAM_MEMORY_CONFIG)
            tail = ("partial", tail[1], pout)
        """EP: gate_up + act + down as ONE program per card (bsfp4 8c40867: fused(slots=...) with shared mid / out),
        collected into a MeshProgramDescriptor. No tail phase on the mesh (the cross-card sum sits before the tail)."""
        assert tail is None or isinstance(tail[0], str)
        mid = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nslot, 1, gu.NT * 16]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                             self.mesh, ttnn.L1_MEMORY_CONFIG)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nslot, 1, dn.NT * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                             self.mesh, ttnn.L1_MEMORY_CONFIG)
        rngs = card_ranges(self.mesh)
        descs = []
        self._run = lambda io, pd: descs.append((io, pd))
        try:
            for c in range(len(rngs)):
                ExpertMM4.fused(self, x, gu, dn, ids, nslot, tail=tail, slots=slot_range(c, len(rngs), nslot), mid=mid, out=out,
                                tail_cores=int(os.environ.get("INK_TAILP_CORES", "24")))
        finally:
            del self._run
        mpd = ttnn.MeshProgramDescriptor()
        for r, (io, pd) in zip(rngs, descs):
            mpd[r] = pd
        ttnn.generic_op(descs[0][0], mpd)
        return tail[2] if tail is not None else out


class ExpertMMEP(ExpertMM):
    """BF8 ExpertMM (layers without NVFP4 experts) with the same per-card slot split."""

    def _desc(self, a, w, ids, nslot, shared_a, out, jlo, jhi):
        KT, NT = w.shape[-2] // 32, w.shape[-1] // 32
        assert KT % 2 == 0
        KB = self.kb if KT % self.kb == 0 and self.kb % 2 == 0 else next(b for b in (12, 8, 6, 4, 2) if KT % b == 0)
        D, C = self.D, 2 * self.D
        acc = lambda *ts: [x for t in ts for x in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        sp, mx = _split(jlo, jhi, self.cores)
        for c, (j0, nj) in zip(self.cores, sp):
            rr[c.x][c.y] = [a.buffer_address(), w.buffer_address(), ids.buffer_address(), j0, nj]
            rw[c.x][c.y] = [w.buffer_address(), ids.buffer_address(), out.buffer_address(), j0, nj]
            rc[c.x][c.y] = [nj, j0]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        kernels = [
            kd("expert_mm2_reader.cpp", [KT, NT, KB, int(shared_a), nslot, D, C] + acc(a, w, ids), rr, ttnn.ReaderConfigDescriptor()),
            kd("expert_mm2_writer.cpp", [KT, NT, KB, nslot, D, C] + acc(w, ids, out), rw, ttnn.WriterConfigDescriptor()),
            kd("expert_mm2_compute.cpp", [KT, KB, int(shared_a), NT], rc,
               ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, fp32_dest_acc_en=True, math_approx_mode=False)),
        ]
        wt = str(w.dtype).split(".")[-1]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [
            cb(0, KT if shared_a else 3 * KT, ttnn.bfloat16, 2048),
            cb(1, C * KB // 2, w.dtype, TILE_BYTES[wt]),
            cb(4, C * KB // 2, w.dtype, TILE_BYTES[wt]),
            cb(5, 1, ttnn.bfloat16, 64),
            cb(2, 1, ttnn.bfloat16, 64),
            cb(16, max(2, mx + 1), ttnn.bfloat16, 2048),
            cb(3, max(1, KT // 16), ttnn.bfloat16, 2048),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)

    def __call__(self, a, w, ids, nslot, shared_a, out=None):
        NT = w.shape[-1] // 32
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nslot, 1, NT * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                 self.mesh, ttnn.L1_MEMORY_CONFIG)
        rngs = card_ranges(self.mesh)
        n = len(rngs)
        mpd = ttnn.MeshProgramDescriptor()
        for c, r in enumerate(rngs):
            s0, s1 = slot_range(c, n, nslot)
            mpd[r] = self._desc(a, w, ids, nslot, shared_a, out, s0 * NT, s1 * NT)
        ttnn.generic_op([a, w, ids, out], mpd)
        return out


class Comb8PEP(Comb8P):
    """packed combine over the card's own slots only (the other slot rows and weights stay zero in L1)."""

    def __call__(self, dd, w, out_dtype=ttnn.bfloat16):
        K, H = dd.shape[1], dd.shape[-1]
        HT = H // 32
        nc = min(self.max_cores, HT)
        while HT % nc:
            nc -= 1
        per = HT // nc
        cores = [ttnn.CoreCoord(i % self.g.x, i // self.g.x) for i in range(nc)]
        crs = rect_crs(cores)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), out_dtype, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        o32 = out_dtype == ttnn.float32
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        rngs = card_ranges(self.mesh)
        mpd = ttnn.MeshProgramDescriptor()
        for ci, r in enumerate(rngs):
            s0, s1 = slot_range(ci, len(rngs), K)
            rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for i, c in enumerate(cores):
                rr[c.x][c.y] = [i * per, per, dd.buffer_address(), w.buffer_address()]
                rw[c.x][c.y] = [i * per, per, out.buffer_address()]
                rc[c.x][c.y] = [per]
            kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                compile_time_args=ct, runtime_args=rt, config=cfg)
            cbs = [cb(0, per, ttnn.bfloat16, 2048), cb(1, 1, ttnn.float32, 4096), cb(2, 1, ttnn.float32, 4096),
                   cb(3, 1, ttnn.bfloat16, per * K * 128), cb(16, 2, out_dtype, 4096 if o32 else 2048)]
            kernels = [
                kd("comb8e_reader.cpp", [K, HT, s0, s1] + acc(dd, w), rr, ttnn.ReaderConfigDescriptor()),
                kd("comb8_writer.cpp", [4096 if o32 else 2048] + acc(out), rw, ttnn.WriterConfigDescriptor()),
                kd("comb8p_compute.cpp", [], rc, cc),
            ]
            mpd[r] = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        ttnn.generic_op([dd, w, out], mpd)
        return out


EMU = int(os.environ.get("INK_EMU_N", "0"))   # shape emulation: split as for EMU cards, keep the first N parts (numbers are garbage)


class DevEP(TP.DevTP):
    def __init__(self, mesh, n, rules):
        super().__init__(mesh, n)
        self.rules = rules
        self.ndev = n
        if EMU:
            self.n = EMU

    def rule(self, name):
        for rx, fn in self.rules:
            if rx.match(name):
                if EMU:
                    return lambda t, k, fn=fn: fn(t, EMU)[:self.ndev]
                return fn
        return None


class InklingEP(TP.InklingTP):
    def __init__(self, mesh, log=print):
        self.n = n = mesh.get_num_devices()
        self.ep_slots = os.environ.get("INK_EP_EMM8N", "0") == "1"   # ink2: EMM8N with the per-card slot split
        self.att_rep = ATT == "rep" and os.environ.get("INK_EP_ATT1", "1") == "1"   # ink2: 1-card attention stack per card
        rules = TP.RULES if ATT == "tp" else [r for r in TP.RULES if r[0].pattern.startswith("^lm_head")]
        self.d = DevEP(mesh, n, rules)
        if ATT == "tp":
            assert W.NH % n == 0 and W.NKV % n == 0
            self.nh, self.nkv = W.NH // (EMU or n), W.NKV // (EMU or n)
        else:
            self.nh, self.nkv = W.NH, W.NKV
        self.ils = self.il = W.I
        self.red_dt = {"f32": F32, "bf16": BF16, "agc": BF16, "agcf": BF16}[TP.RED]
        assert T.COMB8 and T.CSWI and T.ALG and os.environ.get("INK_COMB8P", "1") == "1", "slot EP needs the fused MoE path"
        InklingTT.__init__(self, mesh, log)
        self.emm = ExpertMMEP(self.d.dev, n_cores=int(os.environ.get("INK_EMM_CORES", "64")), kb=12)
        if self.emm4 is not None:
            self.emm4 = ExpertMM4EP(self.d.dev)
        self.cmb = Comb8PEP(self.d.dev)
        if hasattr(self, "_emm8n"):   # EMM8N adapter built by the base loader: EP launcher + EP fallback
            self._emm8n.e8, self._emm8n.emm = ExpertMM8NEP(self.d.dev), self.emm
        if TP.RED == "agcf":
            from ink_conv4n import Conv4N
            self.conv4 = Conv4N(self.d.dev)
        log(f"EP: slots per card {W.K // n}, attention {ATT}")

    def reduce_att(self, x):
        if ATT == "rep":
            return x
        if os.environ.get("INK_FUSE_XCA", "0") == "1":   # ink2: gathered inside the consuming Conv4N.res launch
            return self._xc_pending(x if x.dtype == BF16 else ttnn.typecast(x, BF16))
        return self.reduce(x)

    # experts replicated from the 1-card caches (not InklingTP's intermediate-dim shards)
    _load_experts_stacked = InklingTT._load_experts_stacked


from ink_emm8n import ExpertMM8N


class ExpertMM8NEP(ExpertMM8N):
    """ink2: bsfp4's N-major BF8 experts (EMM8N, MXFP8 layers 20-23) with the per-card slot split: each card runs the jobs
    of its slots (slot_range), one ProgramDescriptor per card in a MeshProgramDescriptor. Weights: the existing 1-card
    l20-23 *_nmaj caches, replicated (no new cache)."""

    def __call__(self, a, w, ids, nslot, shared_a, K, N, out=None):
        NT = N // 32
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nslot, 1, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                                 ttnn.L1_MEMORY_CONFIG)
        rngs = card_ranges(self.mesh)
        descs = []
        for c in range(len(rngs)):
            s0, s1 = slot_range(c, len(rngs), nslot)
            ExpertMM8N.__call__(self, a, w, ids, nslot, shared_a, K, N, out=out, jlo=s0 * NT, jhi=s1 * NT,
                                run=lambda io, pd: descs.append((io, pd)))
        mpd = ttnn.MeshProgramDescriptor()
        for r, (io, pd) in zip(rngs, descs):
            mpd[r] = pd
        ttnn.generic_op(descs[0][0], mpd)
        return out
