"""ink2: VerifyTT (bsfp4 S66) on the EP mesh (InklingEP, 1 x N, attention by heads, slot EP experts), section 13.6
step 3. Everything replicated stays VerifyTT's code (the M-row kernels run the same program on every card); the
differences are exactly where the EP decode exchanges:
  attention   VerifyTT.attention on this card's heads (m.nh / m.nkv, sharded wqm / caches / wo) -> the wo partial
              [1,1,M,H] bf16 -> M-row AGX (XAG_M) -> fp32 sum in card order -> the attn conv (Conv4M, x fp32)
  MoE         Route8XM (replicated) -> ExpertMMVEP (kr = the decode's slot split) -> combine partial -> AGX -> fp32 sum
              -> Conv4M res; BF8 layers: the EP decode's one-token expert path per token (its gathered rows summed)
  head        vocab-sharded logits, gathered on the host for the argmax
Bitwise per row vs M plain EP decode steps requires the decode's fp32 sum of the gathered bf16 parts (Conv4N), which
the fp32 sum + Conv4M x32 reproduces (moem_ep_test, 8fa1453). To be folded into VerifyTT as an ep= option (bsfp4)."""
import os
import torch
import ttnn

import ink_w as W
from ink_bsfp4 import BsW
from ink_verify import VerifyTT
from ink_emmv_ep import ExpertMMVEP
from ink_xag import AGX

BF16, F32, TILE = ttnn.bfloat16, ttnn.float32, ttnn.TILE_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG


class SumN:
    """ink2: out [1,1,M,H] fp32 = sum of the NX gathered parts g [1,NX,M,H] bf16 (kernels/sumn_*: one program, fp32
    SFPU adds in part order = conv4n_compute's sum)."""
    KD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")

    def __init__(self, dev, max_cores=72):
        self.dev, self.max_cores = dev, max_cores
        self.g = dev.compute_with_storage_grid_size()

    def __call__(self, g, NX, M, out=None):
        H = g.shape[-1]
        HT = H // 32
        nc = min(HT, self.max_cores)
        while HT % nc:
            nc -= 1
        per = HT // nc
        cores = [ttnn.CoreCoord(i % self.g.x, i // self.g.x) for i in range(nc)]
        from ink_crs import rect_crs
        crs = rect_crs(cores)
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), F32, TILE, self.dev, DRAM)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i * per, per, g.buffer_address(), out.buffer_address()]
            rw[c.x][c.y] = [i * per, per, g.buffer_address(), out.buffer_address()]
            rc[c.x][c.y] = [per]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{self.KD}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        ct = [NX, HT] + acc(g, out)
        kernels = [kd("sumn_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
                   kd("sumn_dm.cpp", [1] + ct, rw, ttnn.WriterConfigDescriptor()),
                   kd("sumn_compute.cpp", [NX], rc, cc)]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        ttnn.generic_op([g, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb(0, 2 * NX, BF16, 2048), cb(16, 2, F32, 4096)]))
        return out


class VerifyEP(VerifyTT):
    def __init__(self, m, M):
        # VerifyTT.__init__ copies the models' PT tables through ttnn.to_torch (one device): on the mesh let it copy card
        # 0's, then rebuild every table per card (the tables of the per-card heads may differ)
        real = ttnn.to_torch
        ttnn.to_torch = lambda t, *a, **k: real(ttnn.get_device_tensors(t)[0], *a, **k) if t.storage_type() == ttnn.StorageType.DEVICE and len(ttnn.get_device_tensors(t)) > 1 else real(t, *a, **k)  # noqa: E731
        try:
            super().__init__(m, M)
        finally:
            ttnn.to_torch = real
        # ink2 mk: lazily built host copies of REPLICATED weights (CtlMT.rep_weight, ...) read card 0 too; a call with a
        # mesh composer is unchanged
        if not getattr(ttnn.to_torch, "_ink_card0", False):
            def _tt(t, *a, **k):
                if not a and "mesh_composer" not in k and hasattr(t, "storage_type") and t.storage_type() == ttnn.StorageType.DEVICE                         and len(ttnn.get_device_tensors(t)) > 1:
                    return real(ttnn.get_device_tensors(t)[0], **k)
                return real(t, *a, **k)
            _tt._ink_card0 = True
            ttnn.to_torch = _tt
        self.N = m.n
        self._mesh_tables()
        if hasattr(self, "PT"):
            for l in list(self.PT):
                parts = [ttnn.to_torch(t).reshape(1, -1, 32).bfloat16() for t in ttnn.get_device_tensors(m.L[l]["PT"])]
                self.PT[l] = ttnn.from_torch(torch.cat(parts), dtype=BF16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev,
                                             memory_config=DRAM, mesh_mapper=ttnn.ShardTensorToMesh(self.dev, dim=0))
                self.PT[l] = ttnn.reshape(self.PT[l], (self.PT[l].shape[-2], 32))
        self.emv = ExpertMMVEP(self.dev, RB=int(os.environ.get("INK_VER_EMMV_RB", "16")))
        self.emv.PMAXB = int(os.environ.get("INK_VER_EMMV_PMAX", "1" if M <= 4 else "2"))   # as the VerifyTT pm0
        if hasattr(self.emv, "RMAX"):   # ink2 mk: bsfp4 S90 runs of <= RMAX slots (the S67 PMAX cap as in VerifyTT)
            r_ = self.emv.PMAXB * self.emv.PK
            if r_ < self.emv.RMAX:
                self.emv.RMAX = r_
                self.emv.defs = [d_ for d_ in self.emv.defs if d_[0] != "EMMV_RMAX"] + [("EMMV_RMAX", str(r_))]
        self.agx = AGX(self.dev, W.H, M=M)

    def _cards(self, t, fn, dtype, layout):
        """a host-built table per card: fn(card's torch data) -> torch [1, ...]; sharded so card c gets its own."""
        if isinstance(t, torch.Tensor) or len(ttnn.get_device_tensors(t)) == 1:
            return ttnn.from_torch(fn(t if isinstance(t, torch.Tensor) else ttnn.to_torch(t)), dtype=dtype, layout=layout, device=self.dev)
        parts = [fn(ttnn.to_torch(d)) for d in ttnn.get_device_tensors(t)]
        return ttnn.from_torch(torch.cat(parts), dtype=dtype, layout=layout, device=self.dev,
                               mesh_mapper=ttnn.ShardTensorToMesh(self.dev, dim=0))

    def _mesh_tables(self):
        """HNormM.scale_tile (per-head q scales) and BiasBM.pt2 (per-head position tables) read device tensors on the
        host: on the mesh the heads are per card, so build them per card."""
        import types
        vt = self
        hm, bbm = self.hm, self.bbm

        def scale_tile(self_, scale, rows, Wd):
            key = (id(scale), tuple(rows), Wd)
            if key not in self_._sc:
                def f(sh):
                    sh = sh.float().reshape(-1, Wd)
                    t = torch.zeros(1, 1, 32, Wd)
                    for q, (_, h) in enumerate(rows):
                        t[0, 0, q] = sh[h]
                    return t
                self_._sc[key] = (vt._cards(scale, f, ttnn.float32, TILE), scale)
            return self_._sc[key][0]

        def pt2(self_, pt):
            e = self_._pt2.get(id(pt))
            if e is None:
                def f(t):
                    t = t.reshape(-1, 32)
                    return t.reshape(1, 1, t.shape[0] // 32, 1024).contiguous().bfloat16()
                e = (vt._cards(pt, f, BF16, ttnn.ROW_MAJOR_LAYOUT), pt)
                self_._pt2[id(pt)] = e
            return e[0]
        hm.scale_tile = types.MethodType(scale_tile, hm)
        bbm.pt2 = types.MethodType(pt2, bbm)
        hp = getattr(self, "hp", None)
        if hp is not None and hasattr(hp, "stile"):   # vt-good-1: the packed q-norm (HNormMP) scale tiles, per card
            def stile(self_, scale, groups):
                key = (id(scale), len(groups))
                if key not in self_._sc:
                    def f(qs):
                        qs = qs.float().reshape(-1, 128)
                        t = torch.zeros(len(groups), 32, 32)
                        for i, grp in enumerate(groups):
                            for k, (_, h, _) in enumerate(grp):
                                for c in range(4):
                                    t[i, 4 * c + k] = qs[h, 32 * c:32 * c + 32]
                        return t.reshape(1, 1, 32 * len(groups), 32)
                    self_._sc[key] = (vt._cards(scale, f, ttnn.float32, TILE), scale)
                return self_._sc[key][0]
            hp.stile = types.MethodType(stile, hp)

    def _sum(self, part):
        """per-card partial rows [1,1,M,H] -> the fp32 sum over the cards (card order), replicated."""
        g = self.agx(part if part.dtype == BF16 else ttnn.typecast(part, BF16))
        return self._gsum(g, self.M)

    def _gsum(self, g, M):
        if os.environ.get("INK_VER_SUMN", "1") == "1":
            if not hasattr(self, "_sn"):
                self._sn = SumN(self.dev)
            return self._sn(g, self.N, M)
        acc = None
        for c in range(self.N):
            p = ttnn.typecast(ttnn.slice(g, (0, c, 0, 0), (1, c + 1, M, W.H)), F32)
            acc = p if acc is None else ttnn.add(acc, p)
        return acc

    def seed(self):
        """Conv4M row buffers from the model's histories (card 0's copy: the histories are replicated)."""
        def host(hist):
            h1, h2, h3 = (ttnn.to_torch(ttnn.get_device_tensors(h)[0]).float().reshape(-1) for h in hist)
            e = torch.zeros(1, 1, 32, h1.numel())
            e[0, 0, 0], e[0, 0, 1], e[0, 0, 2] = h3, h2, h1
            return e
        if self.E is None:
            self.E = [{c: ttnn.from_torch(host(st.hist), dtype=F32, layout=TILE, device=self.dev, memory_config=DRAM)
                       for c, st in cv.items()} for cv in self.m.conv]
        else:   # in place: a captured trace keeps these buffers
            for Ev, cv in zip(self.E, self.m.conv):
                for c, st in cv.items():
                    ttnn.copy_host_to_device_tensor(ttnn.from_torch(host(st.hist), dtype=F32, layout=TILE), Ev[c])

    def attention(self, v, Ld, xq, xk, xv):
        return self._sum(super().attention(v, Ld, xq, xk, xv))

    def moe(self, v, l, xm, resid):
        m, d, M = self.m, self.d, self.M
        Ld = m.L[l]
        E = self.E[v]
        xl = ttnn.to_memory_config(xm, L1)
        gu, dn = m.EXP[l]
        if isinstance(gu, BsW):
            ids, w = self.rx(xl, Ld["router"], Ld["rbias_d"], M)
            _, _, y = self.emv(xl, gu, dn, ids, M, w=w, y=ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, W.H]), BF16, TILE, self.dev, DRAM))
            ys = self._sum(y)
        else:   # BF8 layers: the EP decode's one-token expert path per token -> its gathered [1,N,1,H] rows
            rows = []
            for t in range(M):
                xt = ttnn.slice(xm, (0, 0, t, 0), (1, 1, t + 1, W.H))
                ids16, w1 = m._rtx(xt, Ld["router"], Ld["rbias_d"])
                m._want_tail = False
                g = m._experts(l, xt, ids16, w1)
                if getattr(g, "_xc_pending", False):
                    g = g.resolve()
                rows.append(self._gsum(g, 1))
            ys = ttnn.concat(rows, dim=2)
        return self.cm.step(ys, E["mlp"], self.cidx, Ld["mlpconv"], M, res=d.f32(resid), rnd=True, out_dtype=BF16, out_mc=DRAM)

    def run(self, tokens, pos, c, record=None, pprev=None):
        self.set_inputs(tokens, pos, c, pprev)
        if self.trace is not None and record is None:
            ttnn.execute_trace(self.dev, self.trace, cq_id=0, blocking=True)
            lg = self.trace_out
        else:
            lg = self.forward()
        lg = torch.cat([ttnn.to_torch(t).float().reshape(self.M, -1) for t in ttnn.get_device_tensors(lg)], -1)[:, :W.VOCAB]
        return lg.argmax(-1).tolist(), lg
