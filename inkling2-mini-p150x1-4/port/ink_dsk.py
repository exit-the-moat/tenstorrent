"""ink2: dsk2 one-row projection (kernels/dsk2_*): x [1,1,1,K] bf16 TILE @ W (BF8, DRAM width-sharded over the 8 DRAM
banks, N padded to a multiple of 8 tiles) -> [1,1,32,NP] bf16 (row 0). K split over C cores per bank (grid column b,
rows 0..C-1, one rectangle): each core streams its contiguous K-slab, fp32 partials accumulate in L1 (packer L1 acc),
the bank group sums them with one ones-row matmul per output tile. HiFi2 (no fidelity change vs the 1D path; different
accumulation order: PCC 0.99997, max diff 1 bf16 ulp). Standalone wqm 2304 x 6560: 42.3 vs 45.4 us (INK_WQM_DSK=1)."""
import os
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def h2t(t):
    """host copy of a device tensor; on a mesh the copy of device 0 (the attention weights are replicated)."""
    try:
        return ttnn.to_torch(t)
    except Exception:  # noqa: BLE001
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def rep_kw(dev):
    """from_torch kwargs: replicate on every card of a mesh."""
    n = dev.get_num_devices() if hasattr(dev, "get_num_devices") else 1
    return {"mesh_mapper": ttnn.ReplicateTensorToMesh(dev)} if n > 1 else {}


def ds_weight(dev, w):
    """interleaved BF8 [.., K, N] -> width-sharded over the DRAM banks, N zero-padded to a multiple of 32 * banks."""
    nb = dev.dram_grid_size().x
    K, N = w.shape[-2], w.shape[-1]
    NP = -(-N // (32 * nb)) * 32 * nb
    wt = h2t(w).float().reshape(1, 1, K, N)
    dg = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nb - 1, 0))})
    wm = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                           ttnn.ShardSpec(dg, (K, NP // nb), ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.from_torch(torch.nn.functional.pad(wt, (0, NP - N)), dtype=w.dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=wm, **rep_kw(dev))


class DSK2:
    def __init__(self, dev, K, NP, C=8, RK=1, SB=4, r0=0, M=1):
        self.dev, self.C, self.RK, self.SB, self.r0 = dev, C, RK, SB, r0   # r0: first grid row (co-scheduled parts)
        self.M = M   # ink2: token rows (M-row mode for the speculation verify; 1 = the decode's one-row path)
        assert 1 <= M <= 8
        g = dev.compute_with_storage_grid_size()
        self.nb = nb = dev.dram_grid_size().x
        self.KT = K // 32
        assert self.KT % C == 0 and r0 + C <= g.y
        self.KS = self.KT // C
        assert self.KS % RK == 0
        self.NP, self.NT = NP, NP // 32
        self.NTB = self.NT // nb
        self.NOWN = -(-self.NTB // C)
        self.groups = [[ttnn.CoreCoord(b, r0 + c) for c in range(C)] for b in range(nb)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, r0), ttnn.CoreCoord(nb - 1, r0 + C - 1))])
        on = torch.zeros(1, 1, 32 * M, 32)   # tile m: row m = ones over the C partial rows
        for mm in range(M):
            on[0, 0, 32 * mm + mm, :C] = 1.0
        self.ones = ttnn.from_torch(on, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, **rep_kw(dev))
        self.nocs = [[v for c in grp for v in (lambda n: (n.x, n.y))(dev.worker_core_from_logical_core(c))] for grp in self.groups]

    def owners(self):
        """cores that write output tiles (and send the "written" signal): banks x min(C, NTB)."""
        return self.nb * min(self.C, self.NTB)

    def cores(self):
        return [c for grp in self.groups for c in grp]

    def build(self, x, w, wait_sem=None, signal=None, out=None, out_off=0):
        """co-schedulable part (ink2's ink_hnorm.launch format): (kernels, cbs, ios, semaphores, out).
        wait_sem = semaphore id (or (id, count)) on THIS part's cores: the weight slab streams into L1 first (CBs sized for the whole
          slab), the activation is read only after a producer bumped it (>= 1) on every core of cores().
        signal = (sem id, [CoreCoord, ...]): after its output tiles are written, every owner core bumps that semaphore
          on each listed consumer core; a consumer waits for owners() bumps.
        Uses semaphore id 0 and CB ids 0-5, 16 on columns 0..banks-1 x rows 0..C-1."""
        dev = self.dev
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, self.NP]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        wsem = (wait_sem, 1) if isinstance(wait_sem, int) else wait_sem   # (semaphore id, bumps to wait for)
        sig = []
        if signal is not None:
            sid, cons = signal
            sig = [sid, len(cons)] + [v for c in cons for v in (lambda n: (n.x, n.y))(dev.worker_core_from_logical_core(c))]
        rd, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        nbo = dev.dram_grid_size().x   # out_off (pages, a multiple of the bank count): same banks, base + off / banks pages
        assert out_off % nbo == 0
        for b, grp in enumerate(self.groups):
            for q, c in enumerate(grp):
                rd[c.x][c.y] = ([x.buffer_address(), w.buffer_address(), out.buffer_address() + (out_off // nbo) * 2048, self.ones.buffer_address(),
                                 q * self.KS, b * self.NTB, q] + self.nocs[b] + (list(wsem) if wait_sem is not None else []) + sig)
                rc[c.x][c.y] = [q]
        defs = ([("DSK_WAITX", "1")] if wait_sem is not None else []) + ([("DSK_SIGNAL", "1")] if signal is not None else [])
        defs += [("DSK_M", str(self.M))] if self.M > 1 else []
        ct = [self.KS, self.NT, self.NTB, self.RK, self.C, self.NOWN] + acc(x, w, out, self.ones)
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,  # noqa: E731
                                                             core_ranges=self.crs, compile_time_args=cta, runtime_args=rt, config=cfg, defines=defs)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False)
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        CHT = self.RK * self.NTB
        NCH = self.KS // self.RK
        nwc = (NCH + 1) // 2 * CHT if wait_sem is not None else 2 * CHT     # whole slab resident when waiting for x
        cbs = [cb(0, self.KS, ttnn.bfloat16, 2048), cb(1, nwc, ttnn.bfloat8_b, 1088), cb(2, nwc, ttnn.bfloat8_b, 1088),
               cb(3, self.M, ttnn.bfloat16, 2048), cb(4, self.NOWN * self.M, ttnn.float32, 4096), cb(5, self.NTB, ttnn.float32, 4096),
               cb(16, 2, ttnn.bfloat16, 2048)]
        kernels = [kd("dsk2_dm.cpp", [0] + ct, rd, ttnn.ReaderConfigDescriptor()), kd("dsk2_dm.cpp", [1] + ct, rd, ttnn.WriterConfigDescriptor()),
                   kd("dsk2_compute.cpp", [self.KS, self.NTB, self.RK, self.SB, self.C, self.NOWN], rc, cc)]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.crs, initial_value=0)]
        if wait_sem is not None and wsem[0] != 0:
            sems.append(ttnn.SemaphoreDescriptor(id=wsem[0], core_ranges=self.crs, initial_value=0))
        return kernels, cbs, [x, w, out, self.ones], sems, out

    def __call__(self, x, w):
        k, c, ios, sems, out = self.build(x, w)
        ttnn.generic_op(ios, ttnn.ProgramDescriptor(kernels=k, semaphores=sems, cbs=c))
        return out


def dsk_pair(dev, parts, out):
    """ink2: several dsk2 projections as ONE program on disjoint row bands (DSK2(..., r0=)); parts = [(dsk, x, w, out_off)],
    each writes its tiles into `out` from page out_off (e.g. k | v of a loop visit: kvn reads them with xp0 = 0 / 32)."""
    ks, cbs, ios, sems = [], [], [], {}
    for (dk, x, w, off) in parts:
        k, c, io, sm, _ = dk.build(x, w, out=out, out_off=off)
        ks += k; cbs += c; ios += io
        for sd in sm:
            sems.setdefault(sd.id, []).append(dk.crs)
    sd = []
    for i, rs in sems.items():
        u = rs[0]
        for r in rs[1:]:
            u = u.merge(r)
        sd.append(ttnn.SemaphoreDescriptor(id=i, core_ranges=u, initial_value=0))
    ttnn.generic_op(ios, ttnn.ProgramDescriptor(kernels=ks, semaphores=sd, cbs=cbs))
    return out
