"""bsfp4 S40: prefill expert matmul straight from the bsfp4 codes (kernels/pfx_*): ExpertMM v2's job layout
(slot, N tile) with BsDec's decode of each weight column in L1 (BF8 precise) instead of a BF8 stack in DRAM.
Drop-in for  BsDec(w, used) + ExpertMM(xs, stack, stack positions):  call  PfxMM(xs, w, sid_ids, ns, out=...)  with
the REAL expert id per slot (uint16 [1,1,1,NS] RM). Same BF8 weights and the same k-order HiFi2 accumulation, so the
output is meant to be bitwise equal to the two-program path."""
import os
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class PfxMM:
    def __init__(self, mesh, bsdec, n_cores=None):
        self.mesh, self.bd = mesh, bsdec   # bsdec: an ink_bsdec.BsDec (its Sel tiles and g tables)
        g = mesh.compute_with_storage_grid_size()
        n = n_cores or int(os.environ.get("INK_PFX_CORES", str(g.x * g.y)))
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(n)]
        w_ = min(n, g.x)
        full, rest = divmod(n, w_)
        rngs = [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(w_ - 1, full - 1))] if full else []
        if rest:
            rngs.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rest - 1, full)))
        self.crs = ttnn.CoreRangeSet(rngs)

    def __call__(self, xs, w, ids, nslot, out=None, nslot_ct=None, layer=None, which=None, ver=None):
        """ver 3 (bsfp4 S50, INK_PFX_VER=3): transposed bf16 decode, LoFi scale expansion, transposed HiFi2 matmul
        (kernels/pfx3_compute.cpp; not bitwise, tolerance gate)."""
        ver = ver or int(os.environ.get("INK_PFX_VER", "3"))
        NS = nslot_ct or nslot
        K, N = w.K, w.N
        KT, NT = K // 32, N // 32
        BT = self.bd.bt
        NSO = (KT + 15) // 16
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nslot, 32, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                                 ttnn.DRAM_MEMORY_CONFIG)
        gt = self.bd.gtable(layer, which)
        jobs, nc = nslot * NT, len(self.cores)
        per, ex = divmod(jobs, nc)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        j0 = 0
        for i, c in enumerate(self.cores):
            nj = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [w.codes.buffer_address(), w.scales.buffer_address(), ids.buffer_address(), self.bd.sel.buffer_address(),
                            gt.buffer_address(), xs.buffer_address(), out.buffer_address(), j0, nj]
            rc[c.x][c.y] = [nj, j0]
            j0 += nj
        ct = [KT, NT, BT, w.spg, w.goff, NS] + acc(w.codes, w.scales, ids, self.bd.sel, gt, xs, out)
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=cta, runtime_args=rt, config=cfg)
        D3 = int(os.environ.get("INK_PFX3_D", "4"))
        RBK = 2 * D3
        if ver == 3:   # S50: pfx3_dm (codes on the reader, D in flight; A / scales / g / outputs on the writer)
            kernels = [kd("pfx3_dm.cpp", [0] + ct + [RBK], rr, ttnn.ReaderConfigDescriptor()),
                       kd("pfx3_dm.cpp", [1] + ct + [RBK], rr, ttnn.WriterConfigDescriptor()),
                       kd("pfx3_compute.cpp", [KT, NT], rc, self.bd._cc())]
            kernels[0].defines = kernels[1].defines = [("PFX3_D", str(D3))]
            kernels[2].defines = [(d_, "1") for d_ in os.environ.get("INK_PFX_DEFS", "PFX3_HIFI3,PFX3_FUSE,PFX3_KEEPFE,PFX3_FPUMUL").split(",") if d_]
        else:
            kernels = [kd("pfx_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
                       kd("pfx_dm.cpp", [1] + ct, rr, ttnn.WriterConfigDescriptor()),
                       kd("pfx_compute.cpp", [KT, NT], rc, self.bd._cc())]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [cb(0, (RBK if ver == 3 else 2) * BT, ttnn.bfloat4_b, 512), cb(1, 2 * NSO, ttnn.DataType.FP8_E4M3, 1024), cb(2, KT, ttnn.bfloat16, 2048),
               cb(8, 1, ttnn.uint16, max(64, 2 * NS)),
               cb(3, 2, ttnn.float32, 4096), cb(6, 1, ttnn.uint16, max(64, 2 * NS)), cb(7, 16, ttnn.bfloat16, 2048),
               cb(16, 2, ttnn.bfloat16, 2048), cb(24, KT, ttnn.bfloat16, 2048), cb(25, NSO, ttnn.bfloat16, 2048),
               cb(26, KT, ttnn.bfloat16, 2048) if ver == 3 else cb(26, KT, ttnn.bfloat8_b, 1088)] + ([cb(27, 4, ttnn.bfloat16, 2048)] if ver == 3 else [])
        ttnn.generic_op([w.codes, w.scales, ids, self.bd.sel, gt, xs, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out


def _groups(sid_rows, rmax):
    """slots (sorted by expert) -> groups of <= rmax consecutive slots of one expert: [(first slot, count, expert)]."""
    g, i, n = [], 0, len(sid_rows)
    while i < n:
        j = i
        while j < n and sid_rows[j] == sid_rows[i] and j - i < rmax:
            j += 1
        g.append((i, j - i, int(sid_rows[i])))
        i = j
    return g


def grouped(self, xs, w, sid_rows, nslot, out=None, layer=None, which=None, rmax=None):
    """bsfp4 S41 v2: expert-major jobs; sid_rows = the expert of each slot (python list, sorted)."""
    import torch
    rmax = rmax or int(os.environ.get("INK_PFX_RMAX", "2"))
    K_, N = w.K, w.N
    KT, NT = K_ // 32, N // 32
    BT = self.bd.bt
    NSO = (KT + 15) // 16
    groups = _groups(list(sid_rows[:nslot]), rmax)
    G = len(groups)
    assert G <= 128
    if out is None:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nslot, 32, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                             ttnn.DRAM_MEMORY_CONFIG)
    tbl = torch.zeros(1, 128 * 3, dtype=torch.int32)
    for gi, (a, c, e) in enumerate(groups):
        tbl[0, 3 * gi:3 * gi + 3] = torch.tensor([a, c, e], dtype=torch.int32)
    tt = ttnn.from_torch(tbl, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh)
    gt = self.bd.gtable(layer, which)
    jobs, nc = G * NT, len(self.cores)
    per, ex = divmod(jobs, nc)
    acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
    rr, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    j0 = 0
    for i, c in enumerate(self.cores):
        nj = per + (1 if i < ex else 0)
        rr[c.x][c.y] = [w.codes.buffer_address(), w.scales.buffer_address(), tt.buffer_address(), self.bd.sel.buffer_address(),
                        gt.buffer_address(), xs.buffer_address(), out.buffer_address(), j0, nj, tt.buffer_address()]
        meta = []
        for q in range(nj):
            jb = j0 + q
            g_ = jb // NT
            new = int(q == 0 or (jb - 1) // NT != g_)
            meta.append(groups[g_][1] | (new << 8))
        rc[c.x][c.y] = [nj] + meta + [0] * (-(-128 * NT // nc) + 1 - len(meta))   # fixed length (the program cache keeps the arg count)
        j0 += nj
    ct = [KT, NT, BT, w.spg, w.goff, 128] + acc(w.codes, w.scales, tt, self.bd.sel, gt, xs, out, tt)
    kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
        kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
        compile_time_args=cta, runtime_args=rt, config=cfg, defines=[("PFX_RMAX", str(rmax))])
    kernels = [kd("pfx2_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
               kd("pfx2_dm.cpp", [1] + ct, rr, ttnn.WriterConfigDescriptor()),
               kd("pfx2_compute.cpp", [KT, NT], rc, self.bd._cc())]
    cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                   format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
    cbs = [cb(0, 2 * BT, ttnn.bfloat4_b, 512), cb(1, 2 * NSO, ttnn.DataType.FP8_E4M3, 1024), cb(2, rmax * KT, ttnn.bfloat16, 2048),
           cb(3, 2, ttnn.float32, 4096), cb(6, 1, ttnn.uint16, 256), cb(7, 16, ttnn.bfloat16, 2048),
           cb(8, 1, ttnn.uint32, 128 * 12), cb(9, 1, ttnn.uint32, 128 * 12),
           cb(16, 2, ttnn.bfloat16, 2048), cb(24, KT, ttnn.bfloat16, 2048), cb(25, NSO, ttnn.bfloat16, 2048),
           cb(26, KT, ttnn.bfloat8_b, 1088)]
    ttnn.generic_op([w.codes, w.scales, tt, self.bd.sel, gt, xs, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


PfxMM.grouped = grouped
