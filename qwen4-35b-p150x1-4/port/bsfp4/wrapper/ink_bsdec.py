"""bsfp4 BsDec: decode selected experts' bsfp4 codes (BsW, SWAP layout) into a reused BF8 expert stack [1, 128, K, N]
(the layout of the BF8 prefill stacks), expert u of the selection at batch position u, for the batched prefill's
ExpertMM (kernels/bsdec_*). W = V(code) * S(block scale) * g (fp32, SFPU) rounded to BF8 by the packer."""
import os
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class BsDec:
    def __init__(self, mesh, bt=4):
        self.mesh, self.bt = mesh, bt
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        sel = torch.zeros(16, 32, 32)
        for t in range(16):
            sel[t, :16, 2 * t] = 1.0
            sel[t, 16:, 2 * t + 1] = 1.0
        self.sel = ttnn.from_torch(sel.reshape(1, 16, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
        self.stack = {}
        self.g = {}

    @staticmethod
    def _cc():
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        cc.bfp8_pack_precise = os.environ.get("INK_BSDEC_PRECISE", "1") == "1"   # round-to-nearest BF8 packing
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[3] = ttnn.UnpackToDestMode.UnpackToDestFp32   # g in fp32 (exact)
        cc.unpack_to_dest_mode = utd
        return cc

    def scratch(self, K, N):
        if (K, N) not in self.stack:
            self.stack[(K, N)] = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 128, K, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT,
                                                                self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        return self.stack[(K, N)]

    def gtable(self, layer, which):
        """[128, 64] fp32: g = amax / denominator per expert (as ink_w._dequant), repeated 64 times."""
        key = (layer, which)
        if key not in self.g:
            import ink_w as W
            fh = W.f()
            p = f"model.llm.layers.{layer}.mlp.experts." + ("w13" if which == "gu" else "w2")
            g = fh.get_tensor(p + "_weight_amax").float() / fh.get_tensor(p + "_weight_outer_scale_denominator").float()
            self.g[key] = ttnn.from_torch(g.reshape(128, 1).repeat(1, 64).contiguous(), dtype=ttnn.float32,
                                          layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh)
        return self.g[key]

    def __call__(self, w, used, out=None, layer=None, which=None, per_card=None):
        """w: BsW (codes, scales, K, N, spg, goff); used: expert ids (<= 128). Returns the [1, 128, K, N] BF8 stack with
        expert used[u] at batch position u.
        per_card (bsfp4 S37, mesh prefill): one used list per mesh coordinate (1 x N); card c decodes only its list into
        its own stack (positions = index in its list), from a sharded id tensor: one launch, no replicated decode."""
        K, N = w.K, w.N
        KT, NT = K // 32, N // 32
        out = out or self.scratch(K, N)
        gt = self.gtable(layer, which)
        if per_card is not None:
            nm = len(per_card)
            assert all(len(u) <= 128 for u in per_card)
            ids = torch.zeros(nm, 1, 1, 128, dtype=torch.int32)
            for c_, u in enumerate(per_card):
                ids[c_, 0, 0, :len(u)] = torch.as_tensor(list(u), dtype=torch.int32)
            idt = ttnn.from_torch(ids, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                                  mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))
            mpd = ttnn.MeshProgramDescriptor()
            for c_, u in enumerate(per_card):
                r_ = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, c_), ttnn.MeshCoordinate(0, c_))
                mpd[r_] = self._desc(w, len(u), idt, out, gt)
            ttnn.generic_op([w.codes, w.scales, idt, self.sel, out, gt], mpd)
            return out
        assert KT % self.bt == 0 and KT % 4 == 0 and len(used) <= 128
        ids = torch.zeros(1, 1, 1, 128, dtype=torch.int32)
        ids[0, 0, 0, :len(used)] = torch.as_tensor(list(used), dtype=torch.int32)
        idt = ttnn.from_torch(ids, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh)
        ttnn.generic_op([w.codes, w.scales, idt, self.sel, out, gt], self._desc(w, len(used), idt, out, gt))
        return out

    def _desc(self, w, nused, idt, out, gt):
        """the decode program of nused experts (ids in idt) into out."""
        K, N = w.K, w.N
        KT, NT = K // 32, N // 32
        assert KT % self.bt == 0 and KT % 4 == 0 and nused <= 128
        nc = len(self.cores)
        per, ex = divmod(nused * NT, nc)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        j0 = 0
        for i, c in enumerate(self.cores):
            nj = per + (1 if i < ex else 0)
            args = [w.codes.buffer_address(), w.scales.buffer_address(), idt.buffer_address(), self.sel.buffer_address(),
                    out.buffer_address(), j0, nj, gt.buffer_address()]
            rr[c.x][c.y] = args
            rw[c.x][c.y] = args
            rc[c.x][c.y] = [nj]
            j0 += nj
        ct = [KT, NT, self.bt, w.spg, w.goff] + acc(w.codes, w.scales, idt, self.sel, out, gt)
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=cta, runtime_args=rt, config=cfg,
            defines=[("BSD_BF16RNE", "1")] if os.environ.get("INK_BSDEC_BF16", "0") == "1" else [])
        kernels = [kd("bsdec_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
                   kd("bsdec_dm.cpp", [1] + ct, rw, ttnn.WriterConfigDescriptor()),
                   kd("bsdec_compute.cpp", [KT], rc, self._cc())]
        NSO = (KT + 15) // 16
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [cb(0, 2 * self.bt, ttnn.bfloat4_b, 512), cb(1, 2 * NSO, ttnn.DataType.FP8_E4M3, 1024),
               cb(3, 2, ttnn.float32, 4096), cb(6, 1, ttnn.uint16, 256), cb(7, 16, ttnn.bfloat16, 2048),
               cb(16, 4, ttnn.bfloat8_b, 1088), cb(24, KT, ttnn.bfloat16, 2048), cb(25, NSO, ttnn.bfloat16, 2048)]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
