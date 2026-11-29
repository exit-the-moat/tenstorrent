"""ink2: VerifyMS = VerifyTT for S streams x R rows in ONE pass (Phase C, section 16.10 v2), 1 card.
Row block s (rows s*R .. s*R+R-1 of every [1,1,S*R,*] activation) is stream s.
- Shared over all S*R rows (one call, the weights streamed once): the attention input reads (ARes4M) and loop
  controllers (CtlM*), the q / k / v / wo projections (the decode's prefetched matmuls), the router, the union experts
  (ExpertMMV), the final read and the LM head.
- Per stream on its own state (the slot's K / V caches, conv row buffers E and position inputs): the k / v convs + norms
  + cache rows, the q norm and the bias (CS), AttD, the output gate, the attention conv and the MLP conv tail.
Every op keeps its kernels; per-row results equal the S separate R-row passes (rows are independent in the shared ops,
and VerifyTT at M rows is bitwise vs M plain steps). Only the default VerifyTT configuration is supported."""
import os
import torch
import ttnn
import ink_w as W
import ink_tt as T
import ink_verify as IV
from ink_verify import VerifyTT, BF16, F32, DRAM

assert hasattr(IV, "BF16") and hasattr(IV, "DRAM")


GMC = DRAM if os.environ.get("MS_GDRAM", "1") == "1" else None   # global-visit k / v conv rows in DRAM


DBGV = int(os.environ.get("MS_DBGV", "-1"))


class _Slot:
    pass


class _NoCommit:
    """stands in for the KVC during the shared forward (truthy, so the ring-exact AttD path stays on)."""

    def __init__(self, real):
        self.real = real

    def __call__(self, *a, **k):
        return None


class VerifyMS(VerifyTT):
    def __init__(self, m, R, S, slot_state):
        """slot_state: list of S objects with .K, .V, .conv (the slot's target caches / conv histories)."""
        if S * R * (m.nh // m.nkv) > 32:   # ink2 S89: per-stream AttD at R rows; the shared M-row AttD constants are not used
            os.environ["INK_VER_BATCHED"] = "1"
            os.environ.setdefault("INK_VER_ATTDSHARE", "0")
        if S >= 2:   # bsfp4 16.17: the union kernel's ring 4 KB smaller next to the per-slot buffers (PMAX 2 kept)
            os.environ.setdefault("INK_VER_EMMV_RB", "18")
        if S * R > 32:   # ink2 S98: InkNormM covers 32 rows now (was > 10: one grid row per token row)
            os.environ.setdefault("INK_VER_NM", "0")
        if S * R > 16:   # the k / v share tile holds 32 rows: v rows at M = 32 do not fit it
            os.environ.setdefault("INK_VER_KVSHARE", "0")
        super().__init__(m, S * R)
        self.R, self.S = R, S
        if os.environ.get("MS_POOLN"):   # ink2 S103 (test): a smaller free-core pool, as on a mesh card with fewer free cores
            self._pool = self._pool[:int(os.environ["MS_POOLN"])]
        self.ROWB = os.environ.get("MS_ROWB", "1" if S * R > 8 else "0") == "1"   # row bases instead of slices / concats
        dev = self.dev
        i32 = lambda x: ttnn.from_torch(torch.tensor([x], dtype=torch.int32), dtype=ttnn.int32, device=dev)  # noqa: E731
        self.sl = []
        for s in range(S):
            z = _Slot()
            z.K, z.V, z.conv = slot_state[s].K, slot_state[s].V, slot_state[s].conv
            z.E = None
            z.pos_last, z.p0_dev = i32(0), i32(0)
            z.pprev = ttnn.from_torch(torch.zeros(1, 1, 1, 16, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            z.pos_t = {loc: i32(0) for loc in (True, False)}
            z.idxr = {loc: ttnn.from_torch(torch.zeros(1, 1, R, T.LL if loc else T.L, dtype=torch.int32), dtype=ttnn.uint32,
                                           layout=ttnn.ROW_MAJOR_LAYOUT, device=dev) for loc in (True, False)}
            z.cidx = self.cm.cidx(0)
            if os.environ.get("MS_OWNBIAS", "1") == "1":   # per-stream bias output (no reuse across the streams' launches)
                z.bias_out = {loc: ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.NKV * 32, T.LL if loc else T.L]), BF16,
                                                                  ttnn.TILE_LAYOUT, dev, DRAM) for loc in (True, False)}
            else:
                z.bias_out = self.bias_out
            self.sl.append(z)
        self.PAGE = os.environ.get("MS_PAGE", "1") == "1"   # one host -> device copy per kind per tick, unpacked inside the trace
        if self.PAGE:
            RM_ = ttnn.ROW_MAJOR_LAYOUT
            self.pk_i = ttnn.from_torch(torch.zeros(1, 1, 5 * S, 16, dtype=torch.int32), dtype=ttnn.int32, layout=RM_, device=dev)
            self.pk_u = ttnn.from_torch(torch.zeros(1, 1, S, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=RM_, device=dev)
            self.pk_idx = {loc: ttnn.from_torch(torch.zeros(1, 1, S * R, T.LL if loc else T.L, dtype=torch.int32), dtype=ttnn.uint32,
                                                layout=RM_, device=dev) for loc in (True, False)}
        self._shared = dict(M=self.M, pos_last=self.pos_last, p0_dev=self.p0_dev, pprev=self.pprev, pos_t=self.pos_t,
                            idxr=self.idxr, cidx=self.cidx, bias_out=self.bias_out)
        self._cur = None

    # ------------------------------------------------------------ binding
    def bind(self, s):
        """per-stream view: R rows, slot s's caches / conv buffers / position inputs."""
        z = self.sl[s]
        self.M = self.R
        self.m.K, self.m.V = z.K, z.V
        self.E = z.E
        self.pos_last, self.p0_dev, self.pprev, self.pos_t, self.idxr, self.cidx = z.pos_last, z.p0_dev, z.pprev, z.pos_t, z.idxr, z.cidx
        self.bias_out = z.bias_out
        self._cur = s

    def unbind(self):
        if self._cur is not None:
            self.sl[self._cur].E = self.E
        for k, v in self._shared.items():
            setattr(self, k, v)
        self._cur = None

    def seed_slot(self, s):
        """slot s's conv row buffers from its conv histories (in place once they exist)."""
        z = self.sl[s]
        mc = self.m.conv
        self.m.conv = z.conv
        self.E = z.E
        try:
            self.seed()
        finally:
            z.E = self.E
            self.m.conv = mc
            self.E = None

    def _pbuf(self, key, shape, dt):
        """persistent per-stream output buffers (DRAM, allocated in the eager warm-up pass, never freed): no buffer is
        reused by a later program, which may run beside the earlier one on disjoint cores."""
        if os.environ.get("MS_PBUF", "0") != "1":   # default off (16.13b: no effect on the traced hazard)
            return None
        if not hasattr(self, "_pb"):
            self._pb = {}
        if key not in self._pb:
            assert not getattr(self, "_capturing", False) and not IV.tracing(), f"persistent buffer {key} first needed inside a capture"
            self._pb[key] = ttnn.from_torch(torch.zeros(*shape), dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.dev,
                                            memory_config=DRAM)   # zeroed: the padding rows stay zero
        return self._pb[key]

    def kv_sep(self, Ld, xk, xv):
        """> 8 rows on a loop visit: the decode's KVPAIR dsk2 pair in chunks of 8 rows (the M-row mode's limit), the chunk
        outputs concatenated to one [1,1,S*R,2N] (k columns | v columns, rows stream-major)."""
        m = self.m
        if self.M <= 8 or not (T.KVPAIR and "wk_dsk" in Ld and hasattr(m, "_dskk")) or (hasattr(m, "_pf") and m._pf.started and m._pf.has(self._l, "kv2")):
            return super().kv_sep(Ld, xk, xv)
        from ink_dsk import dsk_pair
        N = Ld["wk_dsk"].shape[-1]
        outs = []
        for c0 in range(0, self.M, 8):
            o = self._persist(("kvl", self._v, c0), [1, 1, 8, 2 * N], BF16)
            dsk_pair(self.dev, [(self._dskg("k", m._dskk, 8), ttnn.slice(xk, (0, 0, c0, 0), (1, 1, c0 + 8, xk.shape[-1]), memory_config=DRAM), Ld["wk_dsk"], 0),
                                (self._dskg("v", m._dskv, 8), ttnn.slice(xv, (0, 0, c0, 0), (1, 1, c0 + 8, xv.shape[-1]), memory_config=DRAM), Ld["wv_dsk"], N // 32)], o)
            outs.append(o)
        out = ttnn.concat(outs, dim=2, memory_config=DRAM)
        self._vrow = 0
        return out, out, 0, N // 32

    def _dskg(self, name, one, M8):
        """the decode's DSK2 instance as an M8-row twin (ink2 5580e5c M-row mode)."""
        if not hasattr(self, "_dsk8"):
            self._dsk8 = {}
        k = (name, M8)
        if k not in self._dsk8:
            from ink_dsk import DSK2
            self._dsk8[k] = DSK2(self.dev, one.KT * 32, one.NP, C=one.C, RK=one.RK, SB=one.SB, r0=one.r0, M=M8)
        return self._dsk8[k]

    def _persist(self, key, shape, dt):
        """a buffer that lives as long as the trace (allocated in the eager warm-up pass)."""
        if not hasattr(self, "_ps"):
            self._ps = {}
        if key not in self._ps:
            assert not getattr(self, "_capturing", False) and not IV.tracing(), f"{key} first needed inside a capture"
            self._ps[key] = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dt, ttnn.TILE_LAYOUT, self.dev, DRAM)
        return self._ps[key]

    def _dk(self, v, name, t):
        """debug: intermediate t of visit DBGV into a persistent copy (allocated in the eager warm-up)."""
        if v != DBGV:
            return
        if not hasattr(self, "_dbgi"):
            self._dbgi = {}
        k = (name, self._cur)
        if k not in self._dbgi:
            assert not getattr(self, "_capturing", False) and not IV.tracing()
            self._dbgi[k] = ttnn.clone(t, memory_config=DRAM)
        else:
            ttnn.copy(t, self._dbgi[k])

    def rows_of(self, t, s, r0=0):
        """rows r0 + s*R .. r0 + s*R + R - 1 of a [1,1,*,N] activation (its own tensor)."""
        R = self.R
        return ttnn.slice(t, (0, 0, r0 + s * R, 0), (1, 1, r0 + (s + 1) * R, t.shape[-1]), memory_config=DRAM)

    def cat(self, ts):
        return ts[0] if len(ts) == 1 else ttnn.concat(ts, dim=2, memory_config=DRAM)

    # ------------------------------------------------------------ inputs
    def set_inputs_ms(self, per):
        """per = S tuples (tokens [R], pos, c, pprev): every slot's rows (free slots: any tokens; their state is reset on
        admission)."""
        if getattr(self, "PAGE", False):
            return self.set_inputs_page(per)
        R, S, m = self.R, self.S, self.m
        toks = [t for (tk, _, _, _) in per for t in tk]
        emb = torch.stack([m.emb_sl[int(t)].reshape(W.H) for t in toks]).reshape(1, 1, S * R, W.H)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(emb, dtype=BF16, layout=ttnn.TILE_LAYOUT), self.emb)
        i32 = lambda x: ttnn.from_torch(torch.tensor([x], dtype=torch.int32), dtype=ttnn.int32)  # noqa: E731
        for s, (tk, pos, c, pprev) in enumerate(per):
            z = self.sl[s]
            assert len(tk) == R and pos + R < W.LS_FLOOR
            ttnn.copy_host_to_device_tensor(i32(pos + R - 1), z.pos_last)
            ttnn.copy_host_to_device_tensor(i32(pos), z.p0_dev)
            if pprev is None and c > 0:
                pprev = pos - c
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([pprev or 0] + [0] * 15, dtype=torch.int32).reshape(1, 1, 1, 16),
                                                            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), z.pprev)
            self.M = R
            try:
                for loc in (True, False):
                    pp = pos % W.WIN if (loc and T.RING) else pos
                    ttnn.copy_host_to_device_tensor(i32(pp), z.pos_t[loc])
                    rows = self.qidx_rows(loc, pos)
                    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.stack(rows).reshape(1, 1, R, -1).int(), dtype=ttnn.uint32,
                                                                    layout=ttnn.ROW_MAJOR_LAYOUT), z.idxr[loc])
            finally:
                self.M = S * R
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([c] + [0] * 15, dtype=torch.int32).reshape(1, 1, 1, 16),
                                                            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), z.cidx)

    def set_inputs_page(self, per):
        """the same inputs as set_inputs_ms as 4 packed copies (+ emb): rows k * S + s of pk_i = slot s's [pos_last, p0,
        pos_t local, pos_t global, pprev][k] at element 0; pk_u row s = c; pk_idx[loc] rows s * R .. = slot s's index rows."""
        R, S, m = self.R, self.S, self.m
        toks = [t for (tk, _, _, _) in per for t in tk]
        emb = torch.stack([m.emb_sl[int(t)].reshape(W.H) for t in toks]).reshape(1, 1, S * R, W.H)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(emb, dtype=BF16, layout=ttnn.TILE_LAYOUT), self.emb)
        pi = torch.zeros(1, 1, 5 * S, 16, dtype=torch.int32)
        pu = torch.zeros(1, 1, S, 16, dtype=torch.int32)
        idx = {True: [], False: []}
        self.M = R
        try:
            for s_, (tk, pos, c, pprev) in enumerate(per):
                assert len(tk) == R and pos + R < W.LS_FLOOR
                if pprev is None and c > 0:
                    pprev = pos - c
                vals = [pos + R - 1, pos, pos % W.WIN if T.RING else pos, pos, pprev or 0]
                for k_, v_ in enumerate(vals):
                    pi[0, 0, k_ * S + s_, 0] = v_
                pu[0, 0, s_, 0] = c
                for loc in (True, False):
                    idx[loc].append(torch.stack(self.qidx_rows(loc, pos)).reshape(R, -1).int())
        finally:
            self.M = S * R
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(pi, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), self.pk_i)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(pu, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.pk_u)
        for loc in (True, False):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.cat(idx[loc]).reshape(1, 1, S * R, -1), dtype=ttnn.uint32,
                                                            layout=ttnn.ROW_MAJOR_LAYOUT), self.pk_idx[loc])

    def _unpack_page(self):
        """inside the trace: the packed page into every slot's own position / index / commit tensors."""
        R, S = self.R, self.S
        row = lambda t, r: ttnn.slice(t, (0, 0, r, 0), (1, 1, r + 1, 16))  # noqa: E731
        for s_, z in enumerate(self.sl):
            for k_, dst in enumerate((z.pos_last, z.p0_dev, z.pos_t[True], z.pos_t[False])):
                ttnn.copy(ttnn.reshape(ttnn.slice(row(self.pk_i, k_ * S + s_), (0, 0, 0, 0), (1, 1, 1, 1)), dst.shape), dst)
            ttnn.copy(row(self.pk_i, 4 * S + s_), z.pprev)
            ttnn.copy(row(self.pk_u, s_), z.cidx)
            for loc in (True, False):
                ttnn.copy(ttnn.slice(self.pk_idx[loc], (0, 0, s_ * R, 0), (1, 1, (s_ + 1) * R, self.pk_idx[loc].shape[-1])), z.idxr[loc])

    def tokens_ms(self):
        a = [int(x) for x in ttnn.to_torch(self.am_page).reshape(self.S * self.R, 16)[:, 1].tolist()]
        return [a[s * self.R:(s + 1) * self.R] for s in range(self.S)]

    # ------------------------------------------------------------ forward pieces
    def forward(self, record=None):
        """the parent's forward; the KVC commit runs per stream (each slot's accepted rows of its previous pass) and the
        parent's own (shared-binding) commit is a no-op."""
        if self.PAGE:
            self._unpack_page()
        kvc = self.kvc
        if kvc is not None:
            m = self.m
            for s in range(self.S):
                self.bind(s)
                try:
                    for v, (l, p) in enumerate(m.vis):
                        if m.L[l]["local"]:
                            kvc(m.K[v], m.V[v], self.cidx, self.pprev)
                finally:
                    self.unbind()
            self.kvc = _NoCommit(kvc)
        try:
            return super().forward(record)
        finally:
            self.kvc = kvc

    def _conv_ms(self, x, kind, taps, res=None, **kw):
        """Conv4M per stream on its rows (slot s's E[kind]); outputs concatenated to S*R rows (ROWB: row bases into one
        persistent per-visit output, no slices)."""
        if self.ROWB and os.environ.get("MS_CROWB", "1") == "1":
            dt = kw.get("out_dtype", F32)
            out = self._persist(("conv", kind, self._v), [1, 1, self.S * self.R, x.shape[-1]], dt)
            if os.environ.get("MS_CMS", "1") == "1" and (res is not None or kw.get("cr")) and self.S * self.R <= 32:
                # ink2 S105: Conv4MS, all streams' rows in one tile (one program, conv4r), bitwise per stream
                from ink_hnorm import launch
                from ink_conv4ms import Conv4MS
                if not hasattr(self, "_c4ms"):
                    self._c4ms = Conv4MS(self.dev)
                Es, cis = [], []
                for s in range(self.S):
                    self.bind(s)
                    try:
                        Es.append(self.E[self._v][kind])
                        cis.append(self.cidx)
                    finally:
                        self.unbind()
                kws = dict(kw)
                kws.pop("out_mc", None)
                k_, c_, i_, _ = self._c4ms.build(x, Es, cis, taps, self.R, out, res=res, cores=self._pool, **kws)
                launch([(k_, c_, i_)])
                return out
            if os.environ.get("MS_CMERGE", "1") == "1":   # ink2 S101: every stream's Conv4M in ONE launch (pool slices)
                from ink_hnorm import launch
                pool = self._pool
                kpl = max(1, min(self.S, len(pool) // int(os.environ.get("MS_MINC", "6"))))   # streams per launch
                w_ = len(pool) // kpl
                parts_ = []
                for s in range(self.S):
                    if s and s % kpl == 0:
                        launch(parts_)
                        parts_ = []
                    self.bind(s)
                    try:
                        kws = dict(kw)
                        kws.pop("out_mc", None)
                        if res is not None:
                            kws["res"] = res
                        k_, c_, i_, _ = self.cm.build(x, self.E[self._v][kind], self.cidx, taps, self.R, out=out, row0=s * self.R,
                                                      cores=pool[(s % kpl) * w_:(s % kpl + 1) * w_], **kws)
                        parts_.append((k_, c_, i_))
                    finally:
                        self.unbind()
                launch(parts_)
                return out
            for s in range(self.S):
                self.bind(s)
                try:
                    kws = dict(kw)
                    kws.pop("out_mc", None)
                    if res is not None:
                        kws["res"] = res
                    self.cm.step(x, self.E[self._v][kind], self.cidx, taps, self.R, out=out, row0=s * self.R, **kws)
                finally:
                    self.unbind()
            return out
        outs = []
        for s in range(self.S):
            self.bind(s)
            try:
                kws = dict(kw)
                if res is not None:
                    kws["res"] = self.rows_of(res, s)
                outs.append(self.cm.step(self.rows_of(x, s), self.E[self._v][kind], self.cidx, taps, self.R, **kws))
            finally:
                self.unbind()
        return self.cat(outs)

    def layer(self, v, l, h, blocks, mlist):
        """VerifyTT.layer (default configuration) with the attention conv per stream."""
        m, d, M = self.m, self.d, self.M
        Ld = m.L[l]
        self._l, self._v = l, v
        boundary = l % W.NBLK == 0
        self._block_in = h
        if Ld["local"]:
            if mlist is None and Ld["aq"] is not None and self.am is not None:
                xq = xk = xv = self.ares(Ld["aq"], blocks + [h], norm=Ld["norm_in"])
            elif mlist is None:
                a = h if Ld["aq"] is None else self.ares(Ld["aq"], blocks + [h])
                xq = xk = xv = self.wn(a, Ld["norm_in"])
            else:
                a = h if Ld["aq"] is None else self.ares(Ld["aq"], blocks + [h])
                kw_ = {}
                self._kvshare = None
                if hasattr(m, "_pf") and m._pf.started and m._pf.has(l, "kv2") and os.environ.get("INK_VER_KVSHARE", "1") == "1":
                    shared = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, W.H]), BF16, ttnn.TILE_LAYOUT, self.dev, DRAM)
                    bv = M + (M % 2)
                    kw_ = dict(outs=[None, shared, shared], bases=[0, 0, bv])
                o3 = self.ctl_m([(Ld["ctl_q"], d.f32(a), mlist[0], Ld["norm_in"]), (Ld["ctl_k"], d.f32(a), mlist[1], Ld["norm_in"]),
                                 (Ld["ctl_v"], d.f32(a), mlist[2], Ld["norm_in"])], M, out_mc=DRAM, **kw_)
                xq, xk, xv = (self.rows(o) for o in o3)
                if kw_:
                    self._kvshare = (id(xk), id(xv), shared, bv)
        else:
            fused3 = mlist is None and Ld["aq"] is not None and self.am is not None
            if fused3:
                xq, xk, xv = self.ares(Ld["aq"], blocks + [h], norm=[Ld["norm_q"], Ld["norm_k"], Ld["norm_v"]])
            else:
                if Ld["aq"] is None:
                    aq = ak = av = h
                else:
                    aq, ak, av = self.ares(Ld["aq"], blocks + [h])
                if mlist is not None:
                    o3 = self.ctl_m([(Ld["ctl_q"], d.f32(aq), mlist[0], Ld["norm_q"]), (Ld["ctl_k"], d.f32(ak), mlist[1], Ld["norm_k"]),
                                     (Ld["ctl_v"], d.f32(av), mlist[2], Ld["norm_v"])], M, out_mc=DRAM)
                    xq, xk, xv = (self.rows(o) for o in o3)
                else:
                    xq, xk, xv = self.wn(aq, Ld["norm_q"]), self.wn(ak, Ld["norm_k"]), self.wn(av, Ld["norm_v"])
        ao = self.attention(v, Ld, xq, xk, xv)
        self._l, self._v = l, v
        lblocks = blocks + [h] if boundary else blocks
        if boundary:
            hs = self._conv_ms(ao, "attn", Ld["attnconv"], out_dtype=F32, cr=True, out_mc=DRAM)
        else:
            hs = self._conv_ms(ao, "attn", Ld["attnconv"], res=h, rnd=True, out_dtype=F32, out_mc=DRAM)
        if mlist is None and self.am is not None:
            xm = self.ares(Ld["mq"], lblocks + [hs], norm=Ld["norm_mlp"])
        elif mlist is None:
            xm = self.wn(self.ares(Ld["mq"], lblocks + [hs]), Ld["norm_mlp"])
        else:
            a_m = self.ares(Ld["mq"], lblocks + [hs])
            xm = self.rows(self.ctl_m([(Ld["ctl_mlp"], d.f32(a_m), mlist[3], Ld["norm_mlp"])], M, out_mc=DRAM)[0])
        out = self.moe(v, l, xm, hs)
        if getattr(self, "_dbgt", None) is not None:   # debug: every visit's output rows into a persistent tensor
            ttnn.copy(out, self._dbgt[v])
        return out

    def moe(self, v, l, xm, resid):
        """VerifyTT.moe (bsfp4 union experts / BF8 ExpertMM8XM) over all rows; the MLP conv tail per stream."""
        m, d, M = self.m, self.d, self.M
        Ld = m.L[l]
        self._v = v
        xl = ttnn.to_memory_config(xm, IV.L1)
        gu, dn = m.EXP[l]
        if isinstance(gu, IV.BsW):
            ids, w = self.rx(xl, Ld["router"], Ld["rbias_d"], M)
            kw_ = {}
            if M > 8 and os.environ.get("MS_EMMV_DRAM", "0") == "1":   # mid / out of 8 M slots do not fit L1 next to the model at 32 rows
                kw_ = dict(out=self._persist(("emv_out", dn.NT), [1, 8 * M, 1, dn.NT * 32], BF16))   # mid stays L1 (the down phase reads it from L1)
            _, _, y = self.emv(xl, gu, dn, ids, M, w=w, y=ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, W.H]), BF16, ttnn.TILE_LAYOUT, self.dev, DRAM), **kw_)
        else:
            assert self.e8m is not None and getattr(m, "_emm8n", None) is not None and id(gu) in m._emm8n.map
            ids, w = self.rx(xl, Ld["router"], Ld["rbias_d"], M)
            emm = m._emm8n
            y = self.e8m(xl, emm.map[id(gu)][1], emm.map[id(dn)][1], ids, w, M, gu.shape[-2], gu.shape[-1], dn.shape[-2], dn.shape[-1],
                         y=ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, W.H]), BF16, ttnn.TILE_LAYOUT, self.dev, DRAM))
        return self._conv_ms(y, "mlp", Ld["mlpconv"], res=d.f32(resid), rnd=True, out_dtype=BF16, out_mc=DRAM)

    def attention(self, v, Ld, xq, xk, xv):
        """shared projections (S*R rows), the stateful middle per stream, the wo projection shared."""
        m, d = self.m, self.d
        NH, NKV, NG, R, S = self.NH, self.NKV, self.NG, self.R, self.S
        loc = Ld["local"]
        y = self.proj(xq, Ld, "wqm")
        C = NKV * W.HD
        s0 = 2 * NH * W.HD + NH * W.DREL
        self._v = v
        # shared k / v projections
        if loc:
            if "wkv" in Ld and xk is xq and xv is xq:
                kv, kp, vp, krow0, vrow0 = self.proj(xq, Ld, "wkv"), 0, C // 32, 0, 0
                kx_all = vx_all = kv
            else:
                self._vrow = 0
                kx_all, vx_all, kp, vp = self.kv_sep(Ld, xk, xv)
                krow0, vrow0 = 0, getattr(self, "_vrow", 0)
        else:
            if self.ROWB and os.environ.get("MS_GROWB", "1") == "1":   # ink2 S107: on (with MS_GMERGE: 8x4 90.05 -> 85.65 ms; was 111.45 vs 108.80 before the row-base HNormM / merges)
                return self._attn_global_rowb(v, Ld, y, xk, xv, s0)
            # VerifyTT's order on a global visit: q norm and bias first, then the k / v dsk2 pair
            gqb = []
            for s in range(S):
                self.bind(s)
                try:
                    ys = self.rows_of(y, s)
                    bargs = (ys, self.PT[self._l], self.idxr[loc], T.L, NKV, NG, s0, (Ld["rscale"], W.REL_CLIP, (NH * W.HD) // 32), R)
                    bkw = dict(pos=self.pos_last, nrt=None, out=self.bias_out[loc])
                    gqb.append((ys, self.hp.attdm_q(ys, W.QK_CLIP, Ld["qscale"], R, NKV, NG, key=(v, s)), self.bbm(*bargs, **bkw)))
                finally:
                    self.unbind()
            from ink_dsk import dsk_pair
            G8 = 8 if S * R > 8 else S * R   # the dsk2 M-row mode takes <= 8 rows: chunks of 8 rows (row-bitwise)
            kvgs = []
            if not ("wkg_dsk" in Ld and hasattr(m, "_dskgk")):   # ink2 mesh: no fused dsk2 pair (the TP heads): the
                kvgs = None                                       # VerifyTT fallback, projections shared over all rows
                kva = (self.proj(xk, Ld, "wk"), self.proj(xk, Ld, "kwproj"), self.proj(xv, Ld, "wv"), self.proj(xv, Ld, "vwproj"))
            else:
                Ng, Ck = Ld["wkg_dsk"].shape[-1], Ld["wk"].shape[-1]
            for c0 in (range(0, S * R, G8) if kvgs is not None else ()):
                kvg_c = self._persist(("kvg", v, c0), [1, 1, G8, 2 * Ng], BF16)
                xk_c = xk if G8 == S * R else ttnn.slice(xk, (0, 0, c0, 0), (1, 1, c0 + G8, xk.shape[-1]), memory_config=DRAM)
                xv_c = xv if G8 == S * R else ttnn.slice(xv, (0, 0, c0, 0), (1, 1, c0 + G8, xv.shape[-1]), memory_config=DRAM)
                dsk_pair(self.dev, [(self._dskg("gk", m._dskgk, G8), xk_c, Ld["wkg_dsk"], 0),
                                    (self._dskg("gv", m._dskgv, G8), xv_c, Ld["wvg_dsk"], Ng // 32)], kvg_c)
                kvgs.append(kvg_c)
        if self.ROWB and loc and os.environ.get("MS_LROWB", "1") == "1":
            return self._attn_local_rowb(v, Ld, y, kx_all, vx_all, kp, vp, krow0, vrow0, s0)
        ogs = []
        for s in range(S):
            self.bind(s)
            try:
                E = self.E[v]
                ys = self.rows_of(y, s)
                bargs = (ys, self.PT[self._l], self.idxr[loc], T.LL if loc else T.L, NKV, NG, s0,
                         (Ld["rscale"], W.REL_CLIP, (NH * W.HD) // 32), R)
                bkw = dict(pos=self.pos_last, nrt=W.WIN // 32 if (loc and T.RING) else None, out=self.bias_out[loc])
                if loc:
                    kxs = self.rows_of(kx_all, s, krow0)
                    vxs = kxs if vx_all is kx_all and vrow0 == krow0 else self.rows_of(vx_all, s, vrow0)
                    q, bias = self._local_cs_s(v, Ld, ys, kxs, vxs, kp, vp, E, bargs, bkw, key=(v, s))
                else:
                    ys, q, bias = gqb[s]
                if not loc and kvgs is None:
                    kb = self.cm.step(self.rows_of(kva[0], s), E["k"], self.cidx, None, R, out_dtype=BF16,
                                      dsmall=self.rows_of(kva[1], s), sw=Ld["kstatic"], out_mc=GMC)
                    vb = self.cm.step(self.rows_of(kva[2], s), E["v"], self.cidx, None, R, out_dtype=BF16,
                                      dsmall=self.rows_of(kva[3], s), sw=Ld["vstatic"], out_mc=GMC)
                    rows = IV.HNormM.rows_by_token(R, NKV)
                    self.hm("l2", kb, W.QK_CLIP, None, W.HD, rows, cache=(m.K[v], self.pos_t[False], 0))
                    self.hm("rms", vb, W.EPS, None, W.HD, rows, cache=(m.V[v], self.pos_t[False], 0))
                elif not loc:
                    c_, off = (s * R) // G8, (s * R) % G8
                    kvs = ttnn.slice(kvgs[c_], (0, 0, off, 0), (1, 1, off + R, 2 * Ng), memory_config=DRAM)
                    sl = lambda a, b: ttnn.slice(kvs, (0, 0, 0, a), (1, 1, R, b))  # noqa: E731
                    kb = self.cm.step(kvs, E["k"], self.cidx, None, R, out_dtype=BF16, dsmall=sl(Ck, Ng), sw=Ld["kstatic"], out_mc=GMC)
                    vb = self.cm.step(kvs, E["v"], self.cidx, None, R, out_dtype=BF16, x_page0=Ng // 32, dsmall=sl(Ng + Ck, 2 * Ng),
                                      sw=Ld["vstatic"], out_mc=GMC)
                    self._dk(v, "kb", kb); self._dk(v, "vb", vb); self._dk(v, "kvs", kvs)
                    rows = IV.HNormM.rows_by_token(R, NKV)
                    self.hm("l2", kb, W.QK_CLIP, None, W.HD, rows, cache=(m.K[v], self.pos_t[False], 0))
                    self.hm("rms", vb, W.EPS, None, W.HD, rows, cache=(m.V[v], self.pos_t[False], 0))
                o = self.attd.verify_m(q, m.K[v], m.V[v], bias, W.HD ** -0.5, bool(loc), self.pos_last, self.p0_dev, R, NG,
                                       nrt=W.WIN // 32 if (loc and T.RING) else None, exact_ring=bool(loc) and self.kvc is not None)
                self._dk(v, "q", q); self._dk(v, "bias", bias); self._dk(v, "o", o); self._dk(v, "ys", ys)
                ogs.append(self.sgm(o, ys, R, NKV, NG, g_page0=(NH * W.HD + NH * W.DREL) // 32,
                                    out=self._pbuf(("og", v, s), [1, 1, R, NH * W.HD], BF16)))
            finally:
                self.unbind()
        og = self.cat(ogs)
        return self.d.bf(self.proj(og, Ld, "wo", dtype=m.red_dt))

    def _attn_global_rowb(self, v, Ld, y, xk, xv, s0):
        """a global visit on the shared rows: per stream q norm + bias (row bases), the k / v dsk2 pairs in 8-row chunks
        (concatenated once), per-stream conv4d with row bases into shared outputs, the HNormM cache rows per stream (row
        slices until HNormM takes a row base), per-stream AttD, the gate into a shared output (row bases)."""
        from ink_dsk import dsk_pair
        m, NH, NKV, NG, R, S = self.m, self.NH, self.NKV, self.NG, self.R, self.S
        qb = []
        for s_ in range(S):
            self.bind(s_)
            try:
                q = self.hp.attdm_q(y, W.QK_CLIP, Ld["qscale"], R, NKV, NG, key=(v, s_), row0=s_ * R)
                bias = self.bbm(y, self.PT[self._l], self.idxr[False], T.L, NKV, NG, s0, (Ld["rscale"], W.REL_CLIP, (NH * W.HD) // 32), R,
                                out=self.bias_out[False], pos=self.pos_last, nrt=None, row0=s_ * R)
                qb.append((q, bias))
            finally:
                self.unbind()
        Ng, Ck = Ld["wkg_dsk"].shape[-1], Ld["wk"].shape[-1]
        G8 = 8 if S * R > 8 else S * R
        kvgs = []
        for c0 in range(0, S * R, G8):
            kvg_c = self._persist(("kvg", v, c0), [1, 1, G8, 2 * Ng], BF16)
            xk_c = xk if G8 == S * R else ttnn.slice(xk, (0, 0, c0, 0), (1, 1, c0 + G8, xk.shape[-1]), memory_config=DRAM)
            xv_c = xv if G8 == S * R else ttnn.slice(xv, (0, 0, c0, 0), (1, 1, c0 + G8, xv.shape[-1]), memory_config=DRAM)
            dsk_pair(self.dev, [(self._dskg("gk", m._dskgk, G8), xk_c, Ld["wkg_dsk"], 0),
                                (self._dskg("gv", m._dskgv, G8), xv_c, Ld["wvg_dsk"], Ng // 32)], kvg_c)
            kvgs.append(kvg_c)
        kvg = self.cat(kvgs)
        dk = ttnn.slice(kvg, (0, 0, 0, Ck), (1, 1, S * R, Ng), memory_config=DRAM)
        dv = ttnn.slice(kvg, (0, 0, 0, Ng + Ck), (1, 1, S * R, 2 * Ng), memory_config=DRAM)
        kb = self._persist(("gkb", v), [1, 1, S * R, Ck], BF16)
        vb = self._persist(("gvb", v), [1, 1, S * R, Ck], BF16)
        og = self._persist(("og", v), [1, 1, S * R, NH * W.HD], BF16)
        rows = IV.HNormM.rows_by_token(R, NKV)
        if os.environ.get("MS_GMERGE", "1") == "1" and os.environ.get("MS_HNXROW", "1") == "1":
            # ink2 S102: the global visit with shared launches: all streams' k / v conv4d in one launch, all cache-row
            # norms in one launch (pool slices), AttD via verify_ms, all gates in one launch. Every part unchanged.
            from ink_hnorm import launch
            pool = self._pool
            w_ = len(pool) // (2 * S)
            parts_ = []
            for s_ in range(S):
                self.bind(s_)
                try:
                    E = self.E[v]
                    for j_, (Ek, xp0, dsm, swk, ob) in enumerate(((E["k"], 0, dk, Ld["kstatic"], kb), (E["v"], Ng // 32, dv, Ld["vstatic"], vb))):
                        k_, c_, i_, _ = self.cm.build(kvg, Ek, self.cidx, None, R, out_dtype=BF16, x_page0=xp0, dsmall=dsm, sw=swk,
                                                      out=ob, row0=s_ * R, cores=pool[(2 * s_ + j_) * w_:(2 * s_ + j_ + 1) * w_])
                        parts_.append((k_, c_, i_))
                finally:
                    self.unbind()
            launch(parts_)
            nh_ = len(rows) * 8   # cores per HNormM call (split 8)
            per_l = max(1, len(pool) // nh_)
            jobs = []
            for s_ in range(S):
                self.bind(s_)
                try:
                    jobs.append(("l2", kb, W.QK_CLIP, (m.K[v], self.pos_t[False], 0), s_ * R))
                    jobs.append(("rms", vb, W.EPS, (m.V[v], self.pos_t[False], 0), s_ * R))
                finally:
                    self.unbind()
            for j0 in range(0, len(jobs), per_l):
                parts_ = []
                for i_, (md, xb, pp, cch, xr) in enumerate(jobs[j0:j0 + per_l]):
                    k_, c_, u_, _ = self.hm.build(md, xb, pp, None, W.HD, rows, cores=pool[i_ * nh_:(i_ + 1) * nh_], cache=cch, xrow0=xr)
                    parts_.append((k_, c_, u_))
                launch(parts_)
            calls = []
            for s_ in range(S):
                self.bind(s_)
                try:
                    q, bias = qb[s_]
                    calls.append((q, m.K[v], m.V[v], bias, W.HD ** -0.5, False, self.pos_last, self.p0_dev, R, NG, None))
                finally:
                    self.unbind()
            if not hasattr(self, "_msouts"):
                self._msouts = {}
            outs = self.attd.verify_ms(calls, exact_ring=False, outs=self._msouts.get(("g", v)))
            self._msouts[("g", v)] = outs
            w_ = len(pool) // S
            parts_ = []
            for s_ in range(S):
                kk, cc, ii, _ = self.sgm.build(outs[s_], y, R, NKV, NG, g_page0=(NH * W.HD + NH * W.DREL) // 32, out=og,
                                               row0=s_ * R, cores=pool[s_ * w_:(s_ + 1) * w_])
                parts_.append((kk, cc, ii))
            launch(parts_)
            return self.d.bf(self.proj(og, Ld, "wo", dtype=m.red_dt))
        for s_ in range(S):
            self.bind(s_)
            try:
                E = self.E[v]
                self.cm.step(kvg, E["k"], self.cidx, None, R, out_dtype=BF16, dsmall=dk, sw=Ld["kstatic"], out=kb, row0=s_ * R)
                self.cm.step(kvg, E["v"], self.cidx, None, R, out_dtype=BF16, x_page0=Ng // 32, dsmall=dv, sw=Ld["vstatic"], out=vb,
                             row0=s_ * R)
                if os.environ.get("MS_HNXROW", "1") == "1":   # ink2 S98: x row base, no per-stream slices
                    self.hm("l2", kb, W.QK_CLIP, None, W.HD, rows, cache=(m.K[v], self.pos_t[False], 0), xrow0=s_ * R)
                    self.hm("rms", vb, W.EPS, None, W.HD, rows, cache=(m.V[v], self.pos_t[False], 0), xrow0=s_ * R)
                else:
                    self.hm("l2", self.rows_of(kb, s_), W.QK_CLIP, None, W.HD, rows, cache=(m.K[v], self.pos_t[False], 0))
                    self.hm("rms", self.rows_of(vb, s_), W.EPS, None, W.HD, rows, cache=(m.V[v], self.pos_t[False], 0))
                q, bias = qb[s_]
                o = self.attd.verify_m(q, m.K[v], m.V[v], bias, W.HD ** -0.5, False, self.pos_last, self.p0_dev, R, NG,
                                       nrt=None, exact_ring=False)
                kk, cc, ii, _ = self.sgm.build(o, y, R, NKV, NG, g_page0=(NH * W.HD + NH * W.DREL) // 32, out=og, row0=s_ * R)
                ttnn.generic_op(ii, ttnn.ProgramDescriptor(kernels=kk, semaphores=[], cbs=cc))
            finally:
                self.unbind()
        return self.d.bf(self.proj(og, Ld, "wo", dtype=m.red_dt))

    def _attn_local_rowb(self, v, Ld, y, kx, vx, kp, vp, krow0, vrow0, s0):
        """a local visit for all streams on the shared rows: per stream q norm + bias (row bases), ONE KVNCMF launch for
        every stream's k / v conv + norm + cache rows + E, per-stream AttD, the gate into a shared output (row bases)."""
        from ink_hnorm import launch
        m, NH, NKV, NG, R, S = self.m, self.NH, self.NKV, self.NG, self.R, self.S
        if not hasattr(self, "kvf"):
            from ink_kvncmf import KVNCMF
            self.kvf = KVNCMF(self.dev)
        pool = self._pool
        qs, biases = [], []
        merge = os.environ.get("MS_LMERGE", "1") == "1"
        nq = self.hp.ncores(R, NKV, NG)
        k_ = max(1, min(S, len(pool) // (nq + R))) if merge else 1   # ink2 S99: streams per q norm + bias launch
        for g0 in range(0, S, k_):
            w_ = len(pool) // k_ if merge else len(pool)
            parts_ = []
            for i_, s in enumerate(range(g0, min(S, g0 + k_))):
                sl_ = pool[i_ * w_:(i_ + 1) * w_]
                self.bind(s)
                try:
                    qk, qc, qio, q = self.hp.build(y, W.QK_CLIP, Ld["qscale"], R, NKV, NG, key=(v, s), cores=sl_[:nq], row0=s * R)
                    bp = self.bbm.pool
                    self.bbm.pool = sl_[nq:]
                    try:
                        bparts, bias = self.bbm.build(y, self.PT[self._l], self.idxr[True], T.LL, NKV, NG, s0,
                                                      (Ld["rscale"], W.REL_CLIP, (NH * W.HD) // 32), R, out=self.bias_out[True],
                                                      pos=self.pos_last, nrt=W.WIN // 32 if T.RING else None, row0=s * R)
                    finally:
                        self.bbm.pool = bp
                    parts_ += [(qk, qc, qio)] + bparts
                    qs.append(q)
                    biases.append(bias)
                finally:
                    self.unbind()
            launch(parts_)
        st_k, st_v = [], []
        for s in range(S):
            z = self.sl[s]
            st_k.append((z.E[v]["k"], z.cidx, z.K[v], self.pos_pad))
            st_v.append((z.E[v]["v"], z.cidx, z.V[v], self.pos_pad))
        jobs = [dict(x=kx, xp0=kp, xrow=krow0, taps=Ld["kconv"], mode="l2", p=W.QK_CLIP, nh=NKV, win=0, streams=st_k),
                dict(x=vx, xp0=vp, xrow=vrow0, taps=Ld["vconv"], mode="rms", p=W.EPS, nh=NKV, win=0, streams=st_v)]
        launch(self.kvf.build(jobs, R, pool))
        og = self._persist(("og", v), [1, 1, S * R, NH * W.HD], BF16)
        if merge:   # ink2 S99: AttD of all streams via verify_ms, then all gates in one launch
            calls = []
            for s in range(S):
                self.bind(s)
                try:
                    calls.append((qs[s], m.K[v], m.V[v], biases[s], W.HD ** -0.5, True, self.pos_last, self.p0_dev, R, NG,
                                  W.WIN // 32 if T.RING else None))
                finally:
                    self.unbind()
            if not hasattr(self, "_msouts"):
                self._msouts = {}
            outs = self.attd.verify_ms(calls, exact_ring=self.kvc is not None, outs=self._msouts.get(("l", v)))
            self._msouts[("l", v)] = outs
            if os.environ.get("MS_DBGDUMMY") == "1":   # debug: a tiny program between the last AttD and the gates
                if not hasattr(self, "_dmy"):
                    self._dmy = ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=BF16, layout=ttnn.TILE_LAYOUT, device=self.dev)
                ttnn.add(self._dmy, self._dmy, output_tensor=self._dmy)
            if os.environ.get("MS_SGM1", "1") == "1" and len(pool) >= S:   # ink2 S108: one kernel set for all gates
                gpool = pool
                if os.environ.get("MS_SGMFREE", "0") == "1":   # the gates on cores the last AttD launch does not use
                    busy = {(c.x, c.y) for c in getattr(self.attd, "_ms_last", [])}
                    gpool = [c for c in pool if (c.x, c.y) not in busy] or pool
                kk, cc, ii, _ = self.sgm.build_multi(outs, y, R, NKV, NG, (NH * W.HD + NH * W.DREL) // 32, og,
                                                     [s * R for s in range(S)], gpool)
                launch([(kk, cc, ii)])
                return self.d.bf(self.proj(og, Ld, "wo", dtype=m.red_dt))
            kpl = max(1, min(S, len(pool) // int(os.environ.get("MS_MINC", "6"))))
            w_ = len(pool) // kpl
            parts_ = []
            for s in range(S):
                if s and s % kpl == 0:
                    launch(parts_)
                    parts_ = []
                kk, cc, ii, _ = self.sgm.build(outs[s], y, R, NKV, NG, g_page0=(NH * W.HD + NH * W.DREL) // 32, out=og,
                                               row0=s * R, cores=pool[(s % kpl) * w_:(s % kpl + 1) * w_])
                parts_.append((kk, cc, ii))
            launch(parts_)
            return self.d.bf(self.proj(og, Ld, "wo", dtype=m.red_dt))
        for s in range(S):
            self.bind(s)
            try:
                o = self.attd.verify_m(qs[s], m.K[v], m.V[v], biases[s], W.HD ** -0.5, True, self.pos_last, self.p0_dev, R, NG,
                                       nrt=W.WIN // 32 if T.RING else None, exact_ring=self.kvc is not None)
                kk, cc, ii, _ = self.sgm.build(o, y, R, NKV, NG, g_page0=(NH * W.HD + NH * W.DREL) // 32, out=og, row0=s * R)
                ttnn.generic_op(ii, ttnn.ProgramDescriptor(kernels=kk, semaphores=[], cbs=cc))
            finally:
                self.unbind()
        return self.d.bf(self.proj(og, Ld, "wo", dtype=m.red_dt))

    def _local_cs_s(self, v, Ld, ys, kx, vx, kp, vp, E, bargs, bkw, key):
        """VerifyTT.local_cs for one stream with its k / v projection rows given (row 0 = the stream's first token)."""
        from ink_hnorm import launch
        m, R, NKV, NG = self.m, self.R, self.NKV, self.NG
        pool = self._pool
        nq = self.hp.ncores(R, NKV, NG)
        qk, qc, qio, q = self.hp.build(ys, W.QK_CLIP, Ld["qscale"], R, NKV, NG, key=key, cores=pool[:nq])
        jobs = [dict(x=kx, xp0=kp, E=E["k"], taps=Ld["kconv"], cache=m.K[v], pos=self.pos_pad, mode="l2", p=W.QK_CLIP, nh=NKV, win=0),
                dict(x=vx, xp0=vp, E=E["v"], taps=Ld["vconv"], cache=m.V[v], pos=self.pos_pad, mode="rms", p=W.EPS, nh=NKV, win=0)]
        parts, rs, pi = [(qk, qc, qio)], [], nq
        ncv = int(os.environ.get("INK_VER_CS_CONV", "24"))
        for j in jobs:
            k, c, ios, r = self.kvm.cm.build(j["x"], j["E"], self.cidx, j["taps"], R, out_dtype=BF16, x_page0=j["xp0"],
                                             cores=pool[pi:pi + ncv], x_row0=0,
                                             out=self._pbuf(("kvr", v, key, j["mode"]), [1, 1, R, j["E"].shape[-1]], BF16))
            pi += self.kvm.cm.ncores
            parts.append((k, c, ios))
            rs.append(r)
        bp = self.bbm.pool
        self.bbm.pool = pool[pi:]
        try:
            bparts, bias = self.bbm.build(*bargs, **bkw)
        finally:
            self.bbm.pool = bp
        launch(parts + bparts)
        parts, pi = [], 0
        for j, r in zip(jobs, rs):
            k, c, ios, n = self.kvm.norm_build(j["mode"], r, j["p"], R, j["nh"], j["cache"], j["pos"], j.get("win", 0), pool[pi:])
            pi += n
            parts.append((k, c, ios, self.kvm.sems8))
        launch(parts)
        return q, bias
