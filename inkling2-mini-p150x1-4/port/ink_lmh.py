"""ink2-small: LM head as one generic program (kernels/lmh_*): the head's tiles (the same BF8 tiles as head [H, V])
stored N-major as a [NT * H, 32] TILE tensor (page nt * KT + kt = tile (kt, nt) of head; the KT tiles of one logit tile
are consecutive pages), all cores, contiguous logit-tile ranges, each RISC streams runs of
consecutive pages (half of the K tiles each). x [1,1,1,H] bf16 TILE -> logits [1,1,1,V] fp32 TILE (DRAM)."""
import os
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class LMHead:
    @staticmethod
    def nmajor(head):
        """torch head [H, V] -> [NT * H, 32]: tile (kt, nt) at page nt * KT + kt (tile contents unchanged)."""
        H, V = head.shape
        return head.reshape(H // 32, 32, V // 32, 32).permute(2, 0, 1, 3).reshape(V // 32 * H, 32).contiguous()

    def __init__(self, mesh, headN, H, V, bk=None):
        bk = bk or int(os.environ.get("INK_LMH_BK", "6"))
        self.mesh, self.w = mesh, headN
        self.V, self.H = V, H
        self.KT, self.NT = self.H // 32, self.V // 32
        assert self.KT % 2 == 0 and (self.KT // 2) % bk == 0
        self.bk = bk
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        self.tb = {ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048, ttnn.bfloat4_b: 576}[headN.dtype]

    def __call__(self, x, out=None, amax=None, valid=None, rows=1):
        """rows = M > 1 (S62, verify): x [1,1,32,H] (token rows 0..M-1) -> logits [1,1,32,V] fp32, row m = token m (bitwise
        per row vs the one-row call); amax = uint32 RM [1,1,M,16]: page m = [key, col] of row m."""
        """amax: a ROW_MAJOR uint32 [1,1,1,16] tensor: also writes the greedy [key, col] page (ink_greedy format)."""
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1 if rows == 1 else 32, self.V]), ttnn.float32, ttnn.TILE_LAYOUT, self.mesh,
                                                 ttnn.DRAM_MEMORY_CONFIG)
        nc = len(self.cores)
        per, ex = divmod(self.NT, nc)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        n0 = 0
        cn = self.mesh.worker_core_from_logical_core(self.cores[0])
        for i, c in enumerate(self.cores):
            nn = per + (1 if i < ex else 0)
            args = [x.buffer_address(), self.w.buffer_address(), out.buffer_address(), n0, nn]
            if amax is not None:
                args += [amax.buffer_address(), i, cn.x, cn.y]
            rr[c.x][c.y] = args
            rw[c.x][c.y] = args
            rc[c.x][c.y] = [nn]
            n0 += nn
        ct = [self.KT, self.bk, self.tb] + acc(x, self.w, out) + (acc(amax) if amax is not None else [])
        dfs = [("LMH_AMAX", "1"), ("LMH_NC", str(nc)), ("LMH_VALID", str(valid or self.V))] if amax is not None else []
        dfs = dfs + [(d_, "1") for d_ in os.environ.get("INK_LMH_DEFS", "").split("+") if d_]
        if rows > 1:
            dfs = dfs + [("LMH_ROWS", str(rows))]
        if os.environ.get("INK_LMH_OWN", "1") == "1" and os.environ.get("INK_LMH_PIPE", "0") != "1":
            dfs = dfs + [("LMH_OWN", "1")]
            if os.environ.get("INK_LMH_AF"):
                dfs = dfs + [("LMH_AF", os.environ["INK_LMH_AF"])]
            if os.environ.get("INK_LMH_BANK", "0") == "1" and self.KT % 8 == 0:
                dfs = dfs + [("LMH_BANK", "1")]   # bsfp4 S24: one read per DRAM bank per logit tile
        if os.environ.get("INK_LMH_PIPE", "0") == "1":
            dfs = dfs + [("LMH_PIPE", "1")]
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=cta, runtime_args=rt, config=cfg, defines=dfs)
        fid = getattr(ttnn.MathFidelity, os.environ.get("INK_LMH_FID", "HiFi2"))
        kernels = [kd("lmh_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
                   kd("lmh_dm.cpp", [1] + ct, rw, ttnn.WriterConfigDescriptor()),
                   kd("lmh_compute.cpp", [self.KT, self.bk], rc,
                      ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False))]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        wp = 2 * self.KT if any(k == "LMH_BANK" for k, _ in dfs) else 4 * self.bk
        cbs = [cb(0, self.KT, ttnn.bfloat16, 2048), cb(1, wp, self.w.dtype, self.tb), cb(2, wp, self.w.dtype, self.tb),
               cb(16, per + 1, ttnn.float32, 4096), cb(3, 1, ttnn.uint32, 16 * nc * max(1, rows))]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.crs, initial_value=0)]
        ttnn.generic_op([x, self.w, out] + ([amax] if amax is not None else []),
                        ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return out
