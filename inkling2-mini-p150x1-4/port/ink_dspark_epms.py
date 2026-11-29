"""ink2: DraftMSEP = DraftMS on the EP mesh with the vocab-bound part split over the N cards (bsfp4's S101 plan,
tp_test.py Shards / body_tp; this is the mesh build):
- the dense part (3 layers, attention per slot, rnn) stays replicated;
- card q holds columns [q VQ, (q + 1) VQ) of the LM head and of the folded Markov weights (VQ = ceil(V / 32 / N) x 32,
  zero-padded tail); base_q = h @ head_q;
- per Markov step i: MkHeadR on every card over its own columns (LMH_VALID per card: one program per card in a
  MeshProgramDescriptor) -> amax_q page i; all_gather of the amax pages ([1,1,8,16] uint32 RM, ~11 us traced);
  bsfp4's amaxm_dm merges the N pages on every card into page i of self.amax (global column, ties lowest = the
  1-card head's rule); the next step's tokens read from the merged page (identical on all cards).
Drafts can differ from the 1-card drafter only by the head matmul per shard (bsfp4's emulation: equal)."""
import os
import torch
import ttnn
from ink_dspark_ms import DraftMS, MkHeadR
from ink_dspark_tt import BF16, TILE, RM
from ink_lmh import LMHead

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class _MkShard:
    """the MkHead attributes MkHeadR reads, for the sharded weights (same tile layout on every card)."""
    pass


class MkHeadRMesh(MkHeadR):
    def __init__(self, mk, S, valids):
        super().__init__(mk, S)
        self.valids = valids

    def __call__(self, x, base, amax, page=0):
        mk, S, KT = self.mk, self.S, self.KT
        nc = len(mk.cores)
        per, ex = divmod(mk.NT, nc)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        n0 = 0
        cn = mk.dev.worker_core_from_logical_core(mk.cores[0])
        for i, c in enumerate(mk.cores):
            nn = per + (1 if i < ex else 0)
            args = [x.buffer_address(), mk.w.buffer_address(), 0, n0, nn, amax.buffer_address(), i, cn.x, cn.y,
                    base.buffer_address(), page]
            rr[c.x][c.y] = args
            rw[c.x][c.y] = args
            rc[c.x][c.y] = [nn]
            n0 += nn
        ct = [KT, KT, mk.tb] + acc(x, mk.w, amax, base)
        fid = getattr(ttnn.MathFidelity, os.environ.get("DST_MKH_FID", "HiFi4"))
        cb = lambda i, n, fmt, pg: ttnn.CBDescriptor(total_size=pg * n, core_ranges=mk.crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=pg)])
        mpd = ttnn.MeshProgramDescriptor()
        for q, valid in enumerate(self.valids):
            dfs = [("LMH_NC", str(nc)), ("LMH_VALID", str(valid)), ("LMH_OWN", "1"), ("MKR_S", str(S)), ("MKR_NT", str(mk.NT))]
            kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=mk.crs,
                compile_time_args=cta, runtime_args=rt, config=cfg, defines=dfs)
            kernels = [kd("mkhr_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
                       kd("mkhr_dm.cpp", [1] + ct, rw, ttnn.WriterConfigDescriptor()),
                       kd("lmh_compute.cpp", [KT, KT], rc,
                          ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False))]
            cbs = [cb(0, KT, ttnn.bfloat16, 2048), cb(1, 4 * KT, mk.wdt, mk.tb), cb(2, 4 * KT, mk.wdt, mk.tb),
                   cb(16, per + 1, ttnn.float32, 4096), cb(3, 4, ttnn.uint32, 16 * nc)]
            sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=mk.crs, initial_value=0)]
            co = ttnn.MeshCoordinate(0, q)
            mpd[ttnn.MeshCoordinateRange(co, co)] = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        ttnn.generic_op([x, mk.w, amax, base], mpd)
        return amax


class DraftMSEP(DraftMS):
    def __init__(self, dr, slots, d, ref):
        """ref: the host DSpark (head [V, H], fold_w [V, R], fold_b [V]) for the shards."""
        super().__init__(dr, slots, d)
        dev = dr.dev
        n = self.NC = dev.get_num_devices()
        V, H = ref.head.shape
        nt = -(-V // 32)
        self.VQ = VQ = -(-nt // n) * 32
        import ink_w as W
        vocab = W.VOCAB
        sh = ttnn.ShardTensorToMesh(dev, dim=0)
        hd, fw, fb = ref.head.float(), ref.fold_w.float(), ref.fold_b.float()
        R = fw.shape[1]
        mk0 = dr.mkh
        heads, wfs, self.valids = [], [], []
        for q in range(n):
            c0, c1 = q * VQ, min((q + 1) * VQ, V)
            hq = torch.zeros(VQ, H)
            Wf = torch.zeros(mk0.KT * 32, VQ)
            if c1 > c0:
                hq[:c1 - c0] = hd[c0:c1]
                Wf[:R, :c1 - c0] = fw[c0:c1].t()
                Wf[R, :c1 - c0] = fb[c0:c1]
            heads.append(hq.t().contiguous().reshape(1, 1, H, VQ))
            wfs.append(LMHead.nmajor(Wf).reshape(1, 1, -1, 32))
            self.valids.append(max(0, min(VQ, vocab - c0)))
        hdt = dr.head.dtype
        self.head_q = ttnn.from_torch(torch.cat(heads).bfloat16(), dtype=hdt, layout=TILE, device=dev,
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=sh)
        mk = _MkShard()
        mk.w = ttnn.from_torch(torch.cat(wfs).bfloat16(), dtype=mk0.wdt, layout=TILE, device=dev,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=sh)
        mk.NT, mk.V, mk.valid, mk.wdt, mk.tb, mk.dev = VQ // 32, VQ, None, mk0.wdt, mk0.tb, dev
        mk.cores, mk.crs = mk0.cores, mk0.crs
        self.mkq = mk
        kt = self.mkr.KT
        self.mkr = MkHeadRMesh(mk, self.S, self.valids)
        self.mkr.KT = kt   # the compact head's KT (9 + KB) set by DraftMS
        self.amax_q = ttnn.from_torch(torch.zeros(n, 1, 8, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=RM, device=dev,
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=sh)
        import ink_tp as TP
        self._topo = TP.TOPO

    def _base(self, h):
        return self.dr._mm(h, self.head_q)

    def _merge(self, g, page):
        n, S = self.NC, self.S
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        core = ttnn.CoreCoord(0, 0)
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        rt = ttnn.RuntimeArgs()
        rt[0][0] = [self.amax.buffer_address(), page] + [v for q in range(n) for v in (g.buffer_address(), 8 * q)]
        k = ttnn.KernelDescriptor(kernel_source=f"{KDIR}/amaxm_dm.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=crs, compile_time_args=[n, S, self.VQ] + acc(g, self.amax),
                                  runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
        cb = ttnn.CBDescriptor(total_size=64 * (n + 3), core_ranges=crs,
                               format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64)])
        ttnn.generic_op([g, self.amax], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))
        return self.amax

    def _mstep(self, x, base, i):
        self.mkr(x, base, self.amax_q, page=i)
        g = ttnn.all_gather(self.amax_q, 2, topology=self._topo)   # [1,1,8N,16]: card q's pages at rows 8q..8q+7
        return self._merge(g, i)
