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

    def __call__(self, x, out=None, amax=None, valid=None, rows=1, topk=0, row0=0, noout=False, af=None):
        """rows = M > 1 (S62, verify): x [1,1,32,H] (token rows row0..row0+M-1) -> logits [1,1,32,V] fp32, row m = token m;
        amax = uint32 RM [1,1,M,16] (if topk==0: [key, col] per row) OR uint32 RM [1,1,M,2*topk] (if topk>0: [vals_f32[topk], ids_u32[topk]]).
        noout=True (requires amax) skips writing the full [32, V] fp32 logit tensor to DRAM (uses a 1-tile dummy buffer)."""
        if noout:
            assert amax is not None, "LMHead noout=True requires amax tensor"
        if out is None:
            if noout:
                if getattr(self, "_dummy_out", None) is None:
                    self._dummy_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.float32,
                                                                     ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
                out = self._dummy_out
            else:
                out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1 if (rows == 1 and row0 == 0) else 32, self.V]),
                                                     ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        nc = len(self.cores)
        per, ex = divmod(self.NT, nc)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        n0 = 0
        cn = self.mesh.worker_core_from_logical_core(self.cores[0])
        fast_lmh = os.environ.get("Q4_DF2_LMH_FAST", "0") == "1" and self.w.dtype == ttnn.bfloat4_b and (rows > 1 or topk > 0)
        use_topk_fast = fast_lmh and amax is not None and topk > 0 and nc > 6 and rows <= nc
        tree_g = 6 if use_topk_fast else (11 if (amax is not None and topk > 0 and nc > 11) else 0)
        for i, c in enumerate(self.cores):
            nn = per + (1 if i < ex else 0)
            args = [x.buffer_address(), self.w.buffer_address(), out.buffer_address(), n0, nn]
            if amax is not None:
                args += [amax.buffer_address(), i, cn.x, cn.y]
                if tree_g > 0:
                    ln = self.mesh.worker_core_from_logical_core(self.cores[(i // tree_g) * tree_g])
                    args += [ln.x, ln.y]
            rr[c.x][c.y] = args
            rw[c.x][c.y] = args
            rc[c.x][c.y] = [nn]
            n0 += nn
        cra_w = []
        if use_topk_fast:
            for r_ in range(max(1, rows)):
                rc_ = self.mesh.worker_core_from_logical_core(self.cores[r_])
                cra_w += [rc_.x, rc_.y]
        ct = [self.KT, self.bk, self.tb] + acc(x, self.w, out) + (acc(amax) if amax is not None else [])
        dfs = []
        if amax is not None:
            if topk > 0:
                dfs += [("LMH_TOPK", str(topk)), ("LMH_NC", str(nc)), ("LMH_VALID", str(valid or self.V))]
                if tree_g > 0:
                    dfs += [("LMH_TREE_G", str(tree_g))]
                if use_topk_fast:
                    dfs += [("LMH_TOPK_FAST", "1")]
            else:
                dfs += [("LMH_AMAX", "1"), ("LMH_NC", str(nc)), ("LMH_VALID", str(valid or self.V))]
        if noout:
            dfs += [("LMH_NOOUT", "1")]
        dfs = dfs + [(d_, "1") for d_ in os.environ.get("INK_LMH_DEFS", "").split("+") if d_ and (d_ != "LMH_NOOUT" or not noout)]
        if rows > 1:
            dfs = dfs + [("LMH_ROWS", str(rows))]
        if row0 > 0:
            dfs = dfs + [("LMH_ROW0", str(row0))]
        if os.environ.get("INK_LMH_OWN", "1") == "1" and os.environ.get("INK_LMH_PIPE", "0") != "1":
            dfs = dfs + [("LMH_OWN", "1")]
            af_ = str(af) if af is not None else os.environ.get("INK_LMH_AF")
            if not af_ and rows > 1 and noout:
                if use_topk_fast:
                    af_ = "94"
                else:
                    af_ = "100" if (topk > 0 and self.w.dtype == ttnn.bfloat4_b) else "88"
            if af_:
                dfs = dfs + [("LMH_AF", af_)]
            if (fast_lmh or os.environ.get("INK_LMH_BANK", "0") == "1") and self.KT % 8 == 0:
                dfs = dfs + [("LMH_BANK", "1")]   # bsfp4 S24: one read per DRAM bank per logit tile
        if os.environ.get("INK_LMH_PIPE", "0") == "1":
            dfs = dfs + [("LMH_PIPE", "1")]
        kd = lambda src, cta, rt, cfg, cra=None: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=cta, runtime_args=rt, common_runtime_args=cra or [], config=cfg, defines=dfs)
        fid_name = os.environ.get("INK_LMH_FID", "LoFi" if fast_lmh else "HiFi2")
        fid = getattr(ttnn.MathFidelity, fid_name)
        kernels = [kd("lmh_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
                   kd("lmh_dm.cpp", [1] + ct, rw, ttnn.WriterConfigDescriptor(), cra=cra_w),
                   kd("lmh_compute.cpp", [self.KT, self.bk], rc,
                      ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False))]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        wp = 2 * self.KT if any(k == "LMH_BANK" for k, _ in dfs) else 4 * self.bk
        if topk > 0:
            if use_topk_fast:
                nl_ = (nc + tree_g - 1) // tree_g
                slot_bytes = 8 * topk * (tree_g * max(1, rows) + max(1, rows) + nl_)
            else:
                nslot_b = (tree_g + (nc + tree_g - 1) // tree_g) if tree_g > 0 else nc
                slot_bytes = 8 * topk * nslot_b * max(1, rows)
        else:
            slot_bytes = 16 * nc * max(1, rows)
        cbs = [cb(0, self.KT, ttnn.bfloat16, 2048), cb(1, wp, self.w.dtype, self.tb), cb(2, wp, self.w.dtype, self.tb),
               cb(16, per + 1, ttnn.float32, 4096), cb(3, 1, ttnn.uint32, slot_bytes)]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.crs, initial_value=0)]
        if tree_g > 0:
            sems.append(ttnn.SemaphoreDescriptor(id=1, core_ranges=self.crs, initial_value=0))
        ttnn.generic_op([x, self.w, out] + ([amax] if amax is not None else []),
                        ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return out
