"""ink2: the DSpark drafter of Inkling-2-Mini on a p150a (section 13.4 step 3), v1 (traceable draft).

Golden = ink2's CPU reference `ink_dspark.DSpark` (aafdd5a): this class takes its weights / folded Markov head from a
DSpark instance and mirrors add_context / draft on the card (token-identical on the long_window golden with bf16).
- Context K/V per draft layer: a cache [1, NKV, CAP + 32, HD] bf16. Slots 0..CAP-1 = positions (written by
  add_context, eager, slice_write); slots CAP..CAP+7 = the draft block's own K/V (fixed place, so the draft traces).
- draft: 8 rows (anchor embedding + 7 mask_embed) at positions p..p+7 through 3 dense layers; attention over the whole
  cache with a mask input ([lo, p) for the context, local layers lo = p - 1024, plus the block slots); base logits of
  rows 1..7 = hidden @ the target LM head, then 7 sequential Markov steps (argmax + w1 lookup on the card).
- Trace inputs (copied before each replay): x0 [8, H] (anchor + mask rows), cos / sin rows of p..p+7, the two masks,
  f_rnn [1, H] and the anchor token. capture() records one draft; draft_traced() replays it.
Env: DST_WDT = bf16 | bf8 (dense + folded head weights), DST_CAP (context slots, default 4096).
"""
import os
import torch
import ttnn
import ink_w as W

BF16, F32 = ttnn.bfloat16, ttnn.float32
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DR = ttnn.DRAM_MEMORY_CONFIG


def _ft(t, **kw):
    """from_torch onto the device with the model's replicated topology (the target's tensors carry it; ops such as
    indexed_fused_update_cache refuse mixed topologies; also replicates over a 1 x N mesh)."""
    if kw.get("device") is not None and "mesh_mapper" not in kw:
        if not hasattr(_ft, "maps"):
            _ft.maps = {}
        d = kw["device"]
        if id(d) not in _ft.maps:   # 2D replicate over the device mesh shape (the target tensors: MeshShape([1, N]))
            _ft.maps[id(d)] = ttnn.create_mesh_mapper(d, ttnn.MeshMapperConfig([ttnn.PlacementReplicate(), ttnn.PlacementReplicate()]))
        kw["mesh_mapper"] = _ft.maps[id(d)]
    return ttnn.from_torch(t, **kw)


class MkHead:
    """ink2: the Markov step head as one generic program on all cores (kernels/mkh_dm.cpp + ink2-small's
    lmh_compute.cpp): x [1,1,1,320] = [latent | 1, 0.. | one-hot row i] @ [fold_w^T; fold_b; 0; base] (KT = 10; k tile 9
    from the base tensor), fused greedy argmax over the first VALID columns -> amax page [key, col, ...] uint32."""

    def __init__(self, dev, fold_w, fold_b, V, valid, wdt, bk=5):
        from ink_lmh import LMHead
        R = fold_w.shape[1]
        self.KT, self.NT, self.V, self.valid, self.bk = 10, V // 32, V, valid, bk
        Wf = torch.zeros(self.KT * 32, V)
        Wf[:R] = fold_w.float().t()
        Wf[R] = fold_b.float()
        self.w = _ft(LMHead.nmajor(Wf).bfloat16(), dtype=wdt, layout=TILE, device=dev, memory_config=DR)
        self.wdt, self.dev = wdt, dev
        self.tb = {ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048}[wdt]
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])

    def __call__(self, x, base, amax, page=0):
        nc = len(self.cores)
        per, ex = divmod(self.NT, nc)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        n0 = 0
        cn = self.dev.worker_core_from_logical_core(self.cores[0])
        for i, c in enumerate(self.cores):
            nn = per + (1 if i < ex else 0)
            args = [x.buffer_address(), self.w.buffer_address(), 0, n0, nn, amax.buffer_address(), i, cn.x, cn.y,
                    base.buffer_address(), page]
            rr[c.x][c.y] = args
            rw[c.x][c.y] = args
            rc[c.x][c.y] = [nn]
            n0 += nn
        ct = [self.KT, self.bk, self.tb] + acc(x, self.w, amax, base)
        dfs = [("LMH_NC", str(nc)), ("LMH_VALID", str(self.valid)), ("LMH_OWN", "1")]
        kdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{kdir}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=cta, runtime_args=rt, config=cfg, defines=dfs)
        fid = getattr(ttnn.MathFidelity, os.environ.get("DST_MKH_FID", "HiFi4"))
        kernels = [kd("mkh_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
                   kd("mkh_dm.cpp", [1] + ct, rw, ttnn.WriterConfigDescriptor()),
                   kd("lmh_compute.cpp", [self.KT, self.bk], rc,
                      ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False))]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [cb(0, self.KT, ttnn.bfloat16, 2048), cb(1, 4 * self.bk, self.wdt, self.tb), cb(2, 4 * self.bk, self.wdt, self.tb),
               cb(16, per + 1, ttnn.float32, 4096), cb(3, 1, ttnn.uint32, 16 * nc)]   # the writer reads its weights before draining: room for all
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.crs, initial_value=0)]
        ttnn.generic_op([x, self.w, amax, base], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return amax


class DSparkTT:
    def __init__(self, dev, ref):
        self.dev, self.ref = dev, ref
        self.NL, self.H, self.NH, self.NKV, self.HD, self.N = ref.NL, ref.H, ref.NH, ref.NKV, ref.HD, ref.N
        self.R, self.win, self.theta = ref.R, ref.win, ref.theta
        self.CAP = int(os.environ.get("DST_CAP", "4096"))
        self.S = self.CAP + 32
        wdt = ttnn.bfloat8_b if os.environ.get("DST_WDT", "bf16") == "bf8" else BF16
        up = lambda t, dt=BF16, lay=TILE: _ft(t.contiguous(), dtype=dt, layout=lay, device=dev, memory_config=DR)  # noqa: E731
        self.up = up
        self.L = []
        for Ld in ref.L:
            d = {k: up(Ld[k].t().bfloat16(), wdt) for k in ("wq", "wk", "wv", "wkc", "wvc", "wo", "wg", "wu", "wd")}
            for k in ("in_norm", "post_norm", "dflare", "qn", "kn", "knc"):
                d[k] = up(Ld[k].reshape(1, 1, 1, -1).bfloat16())
            self.L.append(d)
        self.norm = up(ref.norm.reshape(1, 1, 1, -1).bfloat16())
        self.mask_rows = ref.mask.reshape(1, -1).bfloat16()
        self.head = up(ref.head.t().contiguous(), ttnn.bfloat8_b if os.environ.get("DST_HEADDT") == "bf8" else BF16)                    # [H, V] (the target LM head, bf16)
        self.V = ref.head.shape[0]
        self.fold_w = up(ref.fold_w.t().bfloat16(), wdt)                  # [R, V]
        self.fold_b32 = up(ref.fold_b.reshape(1, -1).bfloat16(), F32)
        self.rnn_ctx_w = up(ref.rnn_w[:, 2 * self.R:].t().bfloat16())     # [2H, 3R]
        self.rnn_in_w = up(ref.rnn_w[:, :2 * self.R].t().bfloat16())      # [2R, 3R]
        self.rnn_b = up(ref.rnn_b.reshape(1, -1).bfloat16(), F32)
        self.w1 = _ft(ref.w1.bfloat16().contiguous(), dtype=BF16, layout=RM, device=dev, memory_config=DR)   # [V, R]
        self.alpha = ref.alpha
        self.mk_norm = up(ref.mk_norm.reshape(1, 1, 1, -1).bfloat16())
        inv = self.theta ** (-torch.arange(0, self.HD, 2, dtype=torch.float64) / self.HD)
        ang = torch.arange(self.CAP + 64, dtype=torch.float64).reshape(-1, 1) * inv.reshape(1, -1)
        self.cos_h, self.sin_h = ang.cos().float(), ang.sin().float()
        z = torch.zeros(1, self.NKV, self.S, self.HD)
        # persistent ROW_MAJOR caches (written in place by slice_write; the trace keeps referring to the same buffers)
        # DST_KV=idx: TILE caches [1, NKV, CAP, HD], position q at slot q (the draft block at its own positions p..p+7,
        # overwritten by add_context of the committed tokens), written with indexed_fused_update_cache (device index
        # tensor, -1 = skip: traceable), attention = decode SDPA with the 8 rows as 192 "heads" (GQA groups of 24),
        # cur_pos = p + 7, sliding window for the local layers.
        self.KVI = os.environ.get("DST_KV", "idx") == "idx"
        if self.KVI:
            z = torch.zeros(1, self.NKV, self.CAP, self.HD)
            self.ck = [_ft(z, dtype=BF16, layout=TILE, device=dev) for _ in range(self.NL)]
            self.cv = [_ft(z, dtype=BF16, layout=TILE, device=dev) for _ in range(self.NL)]
            self.SWIN = int(os.environ.get("DST_SWIN", str(self.win + self.N + 1)))
            g = dev.compute_with_storage_grid_size()
            self.sdpa_pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(g.x, g.y), q_chunk_size=32,
                                                  k_chunk_size=int(os.environ.get("DST_KCH", "128")), exp_approx_mode=False)
        else:
            self.ck = [_ft(z, dtype=BF16, layout=RM, device=dev) for _ in range(self.NL)]
            self.cv = [_ft(z, dtype=BF16, layout=RM, device=dev) for _ in range(self.NL)]
        self.last_feat = None
        self.hifi = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                      fp32_dest_acc_en=True, packer_l1_acc=True)
        self.tid = None
        # top-K Markov (DST_TOPK=K, 0 = exact): the vocab bias only for the base logits' top K per row.
        # Table [V, R+32]: fold_w row | fold_b | zeros, gathered once per draft for the 7 x K candidates.
        self.TK = int(os.environ.get("DST_TOPK", "0"))
        tab = torch.zeros(self.V, self.R + 32)
        tab[:, :self.R] = ref.fold_w.float()
        tab[:, self.R] = ref.fold_b.float()
        self.fold_tab = _ft(tab.bfloat16(), dtype=BF16, layout=RM, device=dev, memory_config=DR)
        # DST_MK=fast: exact-path restructure: one matmul [lat, 1] @ [fold_w; fold_b]^T -> bf16 bias, one add with the
        # (vocab-masked) base row, multicore argmax (rounding: bias rounds once from fp32, as the reference).
        self.MK = os.environ.get("DST_MK", "fast")
        self.foldT = up(tab.t().contiguous().bfloat16(), wdt)                  # [R+32, V]
        self.AMC = os.environ.get("DST_AMC", "1") == "1"
        if self.MK == "head":
            self.mkh = MkHead(dev, ref.fold_w, ref.fold_b, self.V, W.VOCAB, wdt)
            self.eh = []
            for i in range(self.N):
                e = torch.zeros(1, 1, 1, 32)
                e[..., i] = 1.0
                self.eh.append(up(e.bfloat16()))
            self.amax_all = _ft(torch.zeros(1, 1, 8, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=RM, device=dev)
        e = torch.zeros(1, 1, 1, 32)
        e[..., 0] = 1.0
        self.one32 = up(e.bfloat16())
        vm = torch.zeros(1, 1, 1, self.V)
        vm[..., W.VOCAB:] = -1e30
        self.vmask = up(vm, F32)
        self.arK = {k: up(torch.arange(k, dtype=torch.float32).reshape(1, 1, 1, k), F32) for k in (32, 64, 128)}
        self.inp = None

    # ---- helpers
    def _mm(self, x, w, dtype=BF16):
        return ttnn.matmul(x, w, dtype=dtype, compute_kernel_config=self.hifi)

    def _rms(self, x, w):
        return ttnn.rms_norm(x, weight=w, epsilon=1e-6, compute_kernel_config=self.hifi)

    def _cos_sin(self, pos0, T):
        c, s = self.cos_h[pos0:pos0 + T], self.sin_h[pos0:pos0 + T]
        return torch.cat([c, c], -1).reshape(1, 1, T, self.HD), torch.cat([-s, s], -1).reshape(1, 1, T, self.HD)

    def _rope(self, x, cos, sin):
        """neox RoPE on x [1, heads, T, HD] bf16 with cos / sin [1, 1, T, HD] fp32 (sin = [-s, s])."""
        T, h = x.shape[2], self.HD // 2
        x32 = ttnn.typecast(x, F32)
        x1 = ttnn.slice(x32, (0, 0, 0, 0), (1, x.shape[1], T, h))
        x2 = ttnn.slice(x32, (0, 0, 0, h), (1, x.shape[1], T, self.HD))
        rot = ttnn.concat([x2, x1], dim=-1)
        return ttnn.typecast(ttnn.add(ttnn.multiply(x32, cos), ttnn.multiply(rot, sin)), BF16)

    def _heads(self, x, n):
        T = x.shape[-2]
        return ttnn.permute(ttnn.reshape(x, (1, T, n, self.HD)), (0, 2, 1, 3))

    def _write(self, cache, x, pos0):
        """x [1, NKV, T, HD] into the row-major cache slots pos0..pos0+T-1, in place."""
        ttnn.experimental.slice_write(ttnn.to_layout(x, RM), cache, [0, 0, pos0, 0], [1, self.NKV, pos0 + x.shape[2], self.HD], [1, 1, 1, 1])

    def _widx(self, k, v, i, idx):
        T = k.shape[2]
        if T < 32:
            k = ttnn.pad(k, [(0, 0), (0, 0), (0, 32 - T), (0, 0)], 0.0)
            v = ttnn.pad(v, [(0, 0), (0, 0), (0, 32 - T), (0, 0)], 0.0)
        if os.environ.get("DST_TOPO") == "1" and len({str(t.tensor_topology()) for t in (k, v, idx, self.ck[i])}) > 1:
            for nm, t in (("ck", self.ck[i]), ("k", k), ("cv", self.cv[i]), ("v", v), ("idx", idx)):
                print("DST_TOPO", nm, t.tensor_topology(), flush=True)
        ct = self.ck[i].tensor_topology()
        for t in (k, v, idx):   # the op wants one topology; tensors from the target (taps) and the drafter can differ
            if str(t.tensor_topology()) != str(ct):
                t.update_tensor_topology(ct)
        ttnn.experimental.indexed_fused_update_cache(self.ck[i], k, self.cv[i], v, idx)

    @staticmethod
    def _idx(pos0, T):
        t = torch.full((1, 32), -1, dtype=torch.int32)
        t[0, :T] = torch.arange(pos0, pos0 + T, dtype=torch.int32)
        return t

    # ---- context (eager)
    def add_context(self, feats, pos0):
        if self.KVI and feats.shape[0] > 32:   # chunks of <= 32 rows (one index tensor each)
            for a in range(0, feats.shape[0], 32):
                self.add_context(feats[a:a + 32], pos0 + a)
            return
        """feats [T, 4, H] (bf16 host) of committed tokens at positions pos0..pos0+T-1."""
        T = feats.shape[0]
        assert pos0 + T <= self.CAP
        cos, sin = self._cos_sin(pos0, T)
        cos = _ft(cos, dtype=F32, layout=TILE, device=self.dev)
        sin = _ft(sin, dtype=F32, layout=TILE, device=self.dev)
        for i, d in enumerate(self.L):
            mix = (feats.float() * self.alpha[i].reshape(1, -1, 1)).sum(1)
            x = _ft(mix.reshape(1, 1, T, self.H).bfloat16(), dtype=BF16, layout=TILE, device=self.dev)
            x = self._rms(x, d["dflare"])
            k = self._rope(self._rms(self._heads(self._mm(x, d["wkc"]), self.NKV), d["knc"]), cos, sin)
            v = self._heads(self._mm(x, d["wvc"]), self.NKV)
            if self.KVI:
                self._widx(k, v, i, _ft(self._idx(pos0, T), dtype=ttnn.int32, layout=RM, device=self.dev))
            else:
                self._write(self.ck[i], k, pos0)
                self._write(self.cv[i], v, pos0)
        self.last_feat = feats[-1:]

    # ---- draft (traceable body)
    def _host_inputs(self, anchor, p):
        from ink_dspark import rms
        NB = self.N + 1
        e = torch.as_tensor(self.ref.emb[int(anchor)]).float().reshape(1, -1)
        x0 = torch.cat([rms(e, self.ref.emb_norm).bfloat16(), self.mask_rows.expand(self.N, -1)]).reshape(1, 1, NB, self.H)
        cos, sin = self._cos_sin(p, NB)
        masks = []
        for local in (() if self.KVI else (True, False)):
            m = torch.full((1, 1, 32, self.S), -1e30)
            lo = max(0, p - self.win) if local else 0
            m[..., lo:p] = 0.0
            m[..., self.CAP:self.CAP + NB] = 0.0
            masks.append(m)
        mixf = (self.last_feat.float() * self.alpha[self.NL].reshape(1, -1, 1)).sum(1).reshape(1, 1, 1, self.H).bfloat16()
        tok = torch.tensor([[int(anchor)]], dtype=torch.int32)
        if self.KVI:
            return dict(x0=(x0, BF16, TILE), cos=(cos, F32, TILE), sin=(sin, F32, TILE), mixf=(mixf, BF16, TILE),
                        tok=(tok, ttnn.uint32, RM), widx=(self._idx(p, NB), ttnn.int32, RM),
                        cpos=(torch.full((self.NKV,), p + NB - 1, dtype=torch.int32), ttnn.int32, RM))
        return dict(x0=(x0, BF16, TILE), cos=(cos, F32, TILE), sin=(sin, F32, TILE), mloc=(masks[0], BF16, TILE),
                    mglob=(masks[1], BF16, TILE), mixf=(mixf, BF16, TILE), tok=(tok, ttnn.uint32, RM))

    def _set_inputs(self, hi):
        if self.inp is None:
            self.inp = {}
        for k, (t, dt, lay) in hi.items():
            if k not in self.inp:
                self.inp[k] = _ft(t, dtype=dt, layout=lay, device=self.dev)
            else:
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, dtype=dt, layout=lay), self.inp[k])

    # ---- traceable context step (the verify pass's taps -> context K/V + f_rnn)
    def _ctx_host(self, feats, pos0, taps=True):
        """feats [c, 4, H] (c <= 32) committed at pos0..pos0+c-1. taps=False: the taps tensor is already on the card
        (the verify pass's export [1, 4, 32, H], rows >= c ignored)."""
        c = feats.shape[0]
        cos, sin = self._cos_sin(pos0, 32)
        sel = torch.zeros(1, 1, 1, 32)
        sel[..., c - 1] = 1.0
        d = dict(cidx=(self._idx(pos0, c), ttnn.int32, RM), ccos=(cos, F32, TILE), csin=(sin, F32, TILE), csel=(sel, BF16, TILE))
        if taps:
            t = torch.zeros(1, 4, 32, self.H)
            t[0, :, :c] = feats.float().permute(1, 0, 2)
            d["taps"] = (t.bfloat16(), BF16, TILE)
        return d

    def _mix_dev(self, i):
        acc = None
        for t in range(4):
            x = ttnn.multiply(ttnn.typecast(ttnn.slice(self.inp["taps"], (0, t, 0, 0), (1, t + 1, 32, self.H)), F32), float(self.alpha[i][t]))
            acc = x if acc is None else ttnn.add(acc, x)
        return ttnn.typecast(acc, BF16)

    def _ctx_kv(self):
        """context K/V of the taps rows (cidx: their positions, -1 = skip) into the drafter caches."""
        cos, sin = self.inp["ccos"], self.inp["csin"]
        for i, d in enumerate(self.L):
            x = self._rms(self._mix_dev(i), d["dflare"])
            k = self._rope(self._rms(self._heads(self._mm(x, d["wkc"]), self.NKV), d["knc"]), cos, sin)
            v = self._heads(self._mm(x, d["wvc"]), self.NKV)
            self._widx(k, v, i, self.inp["cidx"])

    def _frnn(self):
        self.mixf_dev = self._mm(self.inp["csel"], self._mix_dev(self.NL))   # row c-1 (exact one-hot selection)

    def _ctx_body(self):
        self._ctx_kv()
        self._frnn()

    # ---- commit-into-verify split (DST_SPLIT): the verify pass writes the context K/V of ALL its M rows (taps of the
    # pass, positions p .. p+M-1; rows past the accepted count are rewritten by the next draft block before any read);
    # the drafter step then only selects f_rnn (row c-1) and drafts.
    def capture_split(self, feats0, anchor, p):
        self.use_ctx = True
        self.last_feat = feats0[-1:]
        self._set_inputs(self._pack_host(feats0, 0, anchor, p))
        self._unpack(); self._ctx_body(); self._body(); ttnn.synchronize_device(self.dev)
        self.tid_ctx = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self._unpack(False); self._ctx_body()
        ttnn.end_trace_capture(self.dev, self.tid_ctx, cq_id=0)
        self.tid_vctx = ttnn.begin_trace_capture(self.dev, cq_id=0)     # = the part that joins the verify trace
        self._unpack(False); self._ctx_kv()
        ttnn.end_trace_capture(self.dev, self.tid_vctx, cq_id=0)
        self.tid_draft = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self._unpack(); self._frnn(); self.toks = self._body()
        ttnn.end_trace_capture(self.dev, self.tid_draft, cq_id=0)

    def vctx_split(self, feats8, pos0):
        """the verify pass's part: taps of its M rows at pos0 .. pos0+M-1 (all written)."""
        self._set_inputs(self._pack_host(feats8, pos0))
        ttnn.execute_trace(self.dev, self.tid_vctx, cq_id=0, blocking=False)

    def draft_split(self, feats_c, pos0, anchor):
        """after the verify pass: c accepted rows (feats_c, only for f_rnn's row c-1; the taps stay on the card)."""
        h = self._pack_host(feats_c, pos0, anchor, pos0 + feats_c.shape[0], taps=False)
        self.last_feat = feats_c[-1:]
        self._set_inputs(h)
        ttnn.execute_trace(self.dev, self.tid_draft, cq_id=0, blocking=False)
        return [int(v) for v in ttnn.to_torch(self.amax_all).reshape(8, 16)[:self.N, 1].tolist()]

    # ---- packed step inputs (DST_PACK=1): one int32 tensor, one fp32 trig tensor, x0, csel (+ taps in tests)
    def _pack_host(self, feats, pos0, anchor=None, p=None, taps=True):
        c = feats.shape[0]
        if not hasattr(self, "cos_cat"):
            self.cos_cat = torch.cat([self.cos_h, self.cos_h], -1)
            self.sin_cat = torch.cat([-self.sin_h, self.sin_h], -1)
            self.erow = {}
        ints = torch.full((1, 128), -1, dtype=torch.int32)
        ints[0, :c] = torch.arange(pos0, pos0 + c, dtype=torch.int32)
        trig = torch.zeros(1, 1, 128, self.HD)
        trig[0, 0, 0:32] = self.cos_cat[pos0:pos0 + 32]
        trig[0, 0, 32:64] = self.sin_cat[pos0:pos0 + 32]
        sel = torch.zeros(1, 1, 1, 32)
        sel[..., c - 1] = 1.0
        d = dict(cselr=(sel, BF16, RM))
        if taps:
            t = torch.zeros(1, 4, 32, self.H, dtype=torch.bfloat16)
            t[0, :, :c] = feats.permute(1, 0, 2)
            d["taps"] = (t, BF16, TILE)
        if anchor is not None:
            NB = self.N + 1
            ints[0, 32:32 + NB] = torch.arange(p, p + NB, dtype=torch.int32)
            ints[0, 64:72] = p + NB - 1
            ints[0, 72] = int(anchor)
            trig[0, 0, 64:64 + NB] = self.cos_cat[p:p + NB]
            trig[0, 0, 96:96 + NB] = self.sin_cat[p:p + NB]
            a = int(anchor)
            if a not in self.erow:
                from ink_dspark import rms
                e = torch.as_tensor(self.ref.emb[a]).float().reshape(1, -1)
                self.erow[a] = rms(e, self.ref.emb_norm).bfloat16()
            x0 = torch.cat([self.erow[a], self.mask_rows.expand(self.N, -1)]).reshape(1, 1, NB, self.H)
            d["x0r"] = (x0, BF16, RM)
        d["ints"] = (ints, ttnn.int32, RM)
        # the cache index rows as their own uploads: a slice of ints loses the 2D mesh topology that
        # indexed_fused_update_cache wants to match the caches
        d["cidxu"] = (ints[:, 0:32].contiguous(), ttnn.int32, RM)
        if anchor is not None:
            d["widxu"] = (ints[:, 32:64].contiguous(), ttnn.int32, RM)
        d["trigr"] = (trig, F32, RM)
        return d

    def _unpack(self, draft=True):
        """trace-internal views of the packed inputs (the names the bodies read)."""
        ints, NB = self.inp["ints"], self.N + 1
        trig = ttnn.to_layout(self.inp["trigr"], TILE)          # host uploads row-major (no host tilize)
        self.inp["csel"] = ttnn.to_layout(self.inp["cselr"], TILE)
        if draft:
            self.inp["x0"] = ttnn.to_layout(self.inp["x0r"], TILE)
        self.inp["cidx"] = self.inp["cidxu"]
        self.inp["ccos"] = ttnn.slice(trig, (0, 0, 0, 0), (1, 1, 32, self.HD))
        self.inp["csin"] = ttnn.slice(trig, (0, 0, 32, 0), (1, 1, 64, self.HD))
        if draft:
            self.inp["widx"] = self.inp["widxu"]
            self.inp["cpos"] = ttnn.reshape(ttnn.slice(ints, (0, 64), (1, 72)), (8,))
            self.inp["tok"] = ttnn.reshape(ttnn.typecast(ttnn.slice(ints, (0, 72), (1, 73)), ttnn.uint32), (1, 1))
            self.inp["cos"] = ttnn.slice(trig, (0, 0, 64, 0), (1, 1, 64 + NB, self.HD))
            self.inp["sin"] = ttnn.slice(trig, (0, 0, 96, 0), (1, 1, 96 + NB, self.HD))

    def capture_packed(self, feats0, anchor, p):
        self.use_ctx = True
        self.last_feat = feats0[-1:]
        self._set_inputs(self._pack_host(feats0, 0, anchor, p))
        self._unpack(); self._ctx_body(); self._body(); ttnn.synchronize_device(self.dev)
        self.tid_ctx = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self._unpack(False); self._ctx_body()
        ttnn.end_trace_capture(self.dev, self.tid_ctx, cq_id=0)
        self.tid_step = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self._unpack(); self._ctx_body(); self.toks = self._body()
        ttnn.end_trace_capture(self.dev, self.tid_step, cq_id=0)

    def ctx_packed(self, feats, pos0):
        self._set_inputs(self._pack_host(feats, pos0))
        ttnn.execute_trace(self.dev, self.tid_ctx, cq_id=0, blocking=False)
        self.last_feat = feats[-1:]

    def step_packed(self, feats, pos0, anchor, taps=True):
        import time as _t
        t0 = _t.perf_counter()
        h = self._pack_host(feats, pos0, anchor, pos0 + feats.shape[0], taps=taps)
        self.last_feat = feats[-1:]
        t1 = _t.perf_counter()
        self._set_inputs(h)
        t2 = _t.perf_counter()
        ttnn.execute_trace(self.dev, self.tid_step, cq_id=0, blocking=False)
        r = ttnn.to_torch(self.amax_all).reshape(8, 16)[:self.N, 1].tolist()
        t3 = _t.perf_counter()
        self.tprof = getattr(self, "tprof", [])
        self.tprof.append((t1 - t0, t2 - t1, t3 - t2))
        return [int(v) for v in r]

    def capture_loop(self, feats0, anchor, p):
        """two traces: tid_ctx (32-row context step only, for the prompt) and tid_step (context step + draft)."""
        self.use_ctx = True
        self._set_inputs(self._ctx_host(feats0, 0))
        self.last_feat = feats0[-1:]
        self._set_inputs(self._host_inputs(anchor, p))
        self._ctx_body()
        self._body()
        ttnn.synchronize_device(self.dev)
        self.tid_ctx = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self._ctx_body()
        ttnn.end_trace_capture(self.dev, self.tid_ctx, cq_id=0)
        self.tid_step = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self._ctx_body()
        self.toks = self._body()
        ttnn.end_trace_capture(self.dev, self.tid_step, cq_id=0)

    def ctx_traced(self, feats, pos0):
        self._set_inputs(self._ctx_host(feats, pos0))
        ttnn.execute_trace(self.dev, self.tid_ctx, cq_id=0, blocking=False)
        self.last_feat = feats[-1:]

    def step_traced(self, feats, pos0, anchor):
        """commit feats at pos0.. then draft after anchor at p = pos0 + len(feats); -> 7 tokens."""
        import time as _t
        t0 = _t.perf_counter()
        hc = self._ctx_host(feats, pos0)
        self.last_feat = feats[-1:]
        hi = self._host_inputs(anchor, pos0 + feats.shape[0])
        hi.pop("mixf", None)
        t1 = _t.perf_counter()
        self._set_inputs(hc)
        self._set_inputs(hi)
        t2 = _t.perf_counter()
        ttnn.execute_trace(self.dev, self.tid_step, cq_id=0, blocking=False)
        r = [int(ttnn.to_torch(t).reshape(-1)[0]) for t in self.toks]
        t3 = _t.perf_counter()
        self.tprof = getattr(self, "tprof", [])
        self.tprof.append((t1 - t0, t2 - t1, t3 - t2))
        return r

    def _attn(self, i, q, k, v):
        NB = self.N + 1
        if self.KVI:
            self._widx(k, v, i, self.inp["widx"])
            G = self.NH // self.NKV
            q2 = ttnn.reshape(q, (1, self.NKV, G * NB, self.HD))           # batch = kv head, 24 "heads" = 3 heads x 8 rows
            K = ttnn.reshape(self.ck[i], (self.NKV, 1, self.CAP, self.HD))
            V = ttnn.reshape(self.cv[i], (self.NKV, 1, self.CAP, self.HD))
            kw = dict(sliding_window_size=self.SWIN) if i in self.ref.local else {}
            o = ttnn.transformer.scaled_dot_product_attention_decode(q2, K, V, is_causal=True, cur_pos_tensor=self.inp["cpos"],
                                                                     scale=self.HD ** -0.5, compute_kernel_config=self.hifi,
                                                                     program_config=self.sdpa_pc, **kw)
            o = ttnn.slice(o, (0, 0, 0, 0), (1, self.NKV, G * NB, self.HD))
            o = ttnn.reshape(o, (1, self.NH, NB, self.HD))
            return ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), (1, 1, NB, self.NH * self.HD))
        self._write(self.ck[i], k, self.CAP)
        self._write(self.cv[i], v, self.CAP)
        mask = self.inp["mloc"] if i in self.ref.local else self.inp["mglob"]
        qp = ttnn.pad(q, [(0, 0), (0, 0), (0, 32 - NB), (0, 0)], 0.0)
        if os.environ.get("DST_STOP") == "noattn":   # timing study: skip the cache attention
            return ttnn.reshape(ttnn.permute(ttnn.repeat(ttnn.slice(q, (0, 0, 0, 0), (1, self.NH, NB, self.HD)), ttnn.Shape([1, 1, 1, 1])), (0, 2, 1, 3)), (1, 1, NB, self.NH * self.HD))
        K, V = ttnn.to_layout(self.ck[i], TILE), ttnn.to_layout(self.cv[i], TILE)
        o = ttnn.transformer.scaled_dot_product_attention(qp, K, V, is_causal=False, attn_mask=mask,
                                                            scale=self.HD ** -0.5, compute_kernel_config=self.hifi)
        o = ttnn.slice(o, (0, 0, 0, 0), (1, self.NH, NB, self.HD))
        return ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), (1, 1, NB, self.NH * self.HD))

    def _body(self):
        NB, R = self.N + 1, self.R
        cos, sin = self.inp["cos"], self.inp["sin"]
        x = self.inp["x0"]
        res = None
        for i, d in enumerate(self.L):
            res = ttnn.typecast(x, F32) if res is None else ttnn.add(res, ttnn.typecast(x, F32))
            h = ttnn.typecast(self._rms(res, d["in_norm"]), BF16)
            q = self._rope(self._rms(self._heads(self._mm(h, d["wq"]), self.NH), d["qn"]), cos, sin)
            k = self._rope(self._rms(self._heads(self._mm(h, d["wk"]), self.NKV), d["kn"]), cos, sin)
            v = self._heads(self._mm(h, d["wv"]), self.NKV)
            o = self._attn(i, q, k, v)
            res = ttnn.add(res, ttnn.typecast(self._mm(o, d["wo"]), F32))
            h2 = ttnn.typecast(self._rms(res, d["post_norm"]), BF16)
            gu = ttnn.typecast(ttnn.multiply(ttnn.silu(self._mm(h2, d["wg"], F32)), self._mm(h2, d["wu"], F32)), BF16)
            x = self._mm(gu, d["wd"])
        hid = ttnn.typecast(self._rms(ttnn.add(res, ttnn.typecast(x, F32)), self.norm), BF16)
        hid = ttnn.slice(hid, (0, 0, 1, 0), (1, 1, NB, self.H))
        if self.MK == "head":   # zero rows 7..31: the base tile's padding rows are multiplied by the one-hot zeros
            hid = ttnn.pad(hid, [(0, 0), (0, 0), (0, 32 - self.N), (0, 0)], 0.0)
        if os.environ.get("DST_STOP") == "layers":   # timing study
            return [hid]
        base = self._mm(hid, self.head)
        if self.MK == "head":
            hid = ttnn.slice(hid, (0, 0, 0, 0), (1, 1, self.N, self.H))
        if os.environ.get("DST_STOP") == "head":
            return [base]
        f = ttnn.typecast(self._rms(self.mixf_dev if getattr(self, "use_ctx", False) else self.inp["mixf"], self.mk_norm), BF16)
        fr = ttnn.repeat(f, ttnn.Shape([1, 1, self.N, 1]))
        ctx = ttnn.add(self._mm(ttnn.concat([hid, fr], dim=-1), self.rnn_ctx_w, F32), self.rnn_b)
        state = ttnn.multiply(ttnn.slice(ctx, (0, 0, 0, 0), (1, 1, 1, R)), 0.0)   # zeros [1,1,1,R] (fp32)
        state = ttnn.typecast(state, BF16)
        tok = self.inp["tok"]
        toks = []
        TK = self.TK
        if self.MK == "head":
            bmk = base if self.mkh.wdt == BF16 else ttnn.typecast(base, self.mkh.wdt)
        if self.MK == "fast" and not TK:
            bm = ttnn.typecast(ttnn.add(ttnn.typecast(base, F32), self.vmask), BF16)
        if TK:
            bm = ttnn.typecast(ttnn.add(ttnn.typecast(base, F32), self.vmask), BF16)
            vals, idx = ttnn.topk(bm, TK, dim=-1, largest=True, sorted=True)              # [1,1,7,K]
            vals32 = ttnn.typecast(vals, F32)
            idxf = ttnn.typecast(idx, F32)
            ir = ttnn.reshape(ttnn.to_layout(idx, RM), (1, self.N * TK))
            G = ttnn.reshape(ttnn.to_layout(ttnn.embedding(ir, self.fold_tab), TILE), (1, self.N, TK, R + 32))
        for i in range(int(os.environ.get("DST_MKSTEPS", self.N))):
            w1r = ttnn.reshape(ttnn.to_layout(ttnn.embedding(tok, self.w1), TILE), (1, 1, 1, R))
            raw = ttnn.add(self._mm(ttnn.concat([state, w1r], dim=-1), self.rnn_in_w, F32), ttnn.slice(ctx, (0, 0, i, 0), (1, 1, i + 1, 3 * R)))
            rb = lambda t: ttnn.typecast(ttnn.typecast(t, BF16), F32)  # noqa: E731
            gate = rb(ttnn.sigmoid(rb(ttnn.slice(raw, (0, 0, 0, 0), (1, 1, 1, R)))))
            cand = rb(ttnn.tanh(rb(ttnn.slice(raw, (0, 0, 0, R), (1, 1, 1, 2 * R)))))
            o = rb(ttnn.slice(raw, (0, 0, 0, 2 * R), (1, 1, 1, 3 * R)))
            t1 = rb(ttnn.multiply(gate, ttnn.typecast(state, F32)))
            t2 = rb(ttnn.multiply(rb(ttnn.rsub(gate, 1.0)), cand))
            state = ttnn.typecast(ttnn.add(t1, t2), BF16)
            lat = ttnn.typecast(ttnn.tanh(o), BF16)
            if self.MK == "head":
                x1 = ttnn.concat([lat, self.one32, self.eh[i]], dim=-1)
                am = self.mkh(x1, bmk, self.amax_all, page=i)
                tok = ttnn.reshape(ttnn.slice(am, (0, 0, i, 1), (1, 1, i + 1, 2)), (1, 1))
                toks.append(tok)
                continue
            if self.MK == "fast" and not TK:
                lat1 = ttnn.concat([lat, self.one32], dim=-1)
                bias = ttnn.matmul(lat1, self.foldT, dtype=BF16, compute_kernel_config=self.hifi)
                lg = ttnn.add(ttnn.slice(bm, (0, 0, i, 0), (1, 1, i + 1, self.V)), bias, dtype=BF16)
                a = ttnn.argmax(ttnn.to_layout(lg, RM), dim=-1)
                tok = ttnn.reshape(a, (1, 1))
                toks.append(tok)
                continue
            if TK:
                lat1 = ttnn.concat([lat, self.one32], dim=-1)
                Gi = ttnn.slice(G, (0, i, 0, 0), (1, i + 1, TK, R + 32))
                bias = rb(ttnn.matmul(lat1, Gi, transpose_b=True, dtype=F32, compute_kernel_config=self.hifi))
                lg = ttnn.typecast(ttnn.add(ttnn.slice(vals32, (0, 0, i, 0), (1, 1, i + 1, TK)), bias), BF16)
                a = ttnn.argmax(ttnn.to_layout(lg, RM), dim=-1)
                af = ttnn.typecast(ttnn.to_layout(ttnn.reshape(a, (1, 1, 1, 1)), TILE), F32)
                oh = ttnn.eq(self.arK[TK], af)
                tf = ttnn.sum(ttnn.multiply(ttnn.typecast(oh, F32), ttnn.slice(idxf, (0, 0, i, 0), (1, 1, i + 1, TK))), dim=-1, keepdim=True)
                tok = ttnn.reshape(ttnn.to_layout(ttnn.typecast(tf, ttnn.uint32), RM), (1, 1))
                toks.append(tok)
                continue
            bias = rb(ttnn.add(self._mm(lat, self.fold_w, F32), self.fold_b32))
            bi = ttnn.typecast(ttnn.slice(base, (0, 0, i, 0), (1, 1, i + 1, self.V)), F32)
            lg = ttnn.typecast(ttnn.add(bi, bias), BF16)
            lg = ttnn.slice(lg, (0, 0, 0, 0), (1, 1, 1, W.VOCAB))
            tok = ttnn.reshape(ttnn.argmax(ttnn.to_layout(lg, RM), dim=-1), (1, 1))
            toks.append(tok)
        return toks

    def draft(self, anchor, p):
        """eager draft (also the reference for the traced one)."""
        self._set_inputs(self._host_inputs(anchor, p))
        return [int(ttnn.to_torch(t).reshape(-1)[0]) for t in self._body()]

    def capture(self, anchor, p):
        self._set_inputs(self._host_inputs(anchor, p))
        self._body()                                     # warm-up (compiles)
        ttnn.synchronize_device(self.dev)
        self.tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self.toks = self._body()
        ttnn.end_trace_capture(self.dev, self.tid, cq_id=0)
        self.tid_valid = True

    def draft_traced(self, anchor, p):
        self._set_inputs(self._host_inputs(anchor, p))
        ttnn.execute_trace(self.dev, self.tid, cq_id=0, blocking=False)
        return [int(ttnn.to_torch(t).reshape(-1)[0]) for t in self.toks]


DEV = None   # set by a harness that opens the device itself (or pass dev=)


class DSparkCard:
    """ink2: the card drafter with ink_dspark.DSpark's protocol for ink2's spec_gate (SG_DRAFTER=card,
    SG_DCLS=DSparkCard): reset(); add_context(feats [T,4,H] bf16, pos0); draft(anchor, p) -> 7 tokens. Eager, on the
    harness device (dev=, module DEV, or ttnn.GetDefaultDevice()). Default config = the gated one (bf8 dense / fold /
    LM head, fused Markov head, indexed TILE caches); env DST_* overrides."""

    def __init__(self, dev=None):
        import ink_w as W_
        from ink_dspark import DSpark
        for k, v in (("DST_MK", "head"), ("DST_WDT", "bf8"), ("DST_HEADDT", "bf8"), ("DST_KV", "idx"), ("DST_KCH", "128")):
            os.environ.setdefault(k, v)
        dev = dev or DEV or ttnn.GetDefaultDevice()
        emb = W_.f().get_slice("model.llm.embed.weight")
        self.ref = DSpark(W_.get("unembed.weight").bfloat16(), emb, W_.get("embed_norm.weight"))
        self.tt = DSparkTT(dev, self.ref)
        if os.environ.get("DST_CARD_WARM", "1") == "1":
            self.warm()

    def warm(self):
        """allocate every persistent input tensor now (one dummy context + draft): build DSparkCard BEFORE the target's
        trace captures. Persistent buffers first allocated after a capture land in freed trace memory and are
        overwritten by the next replay (ink2's spec_gate hang with the card drafter, 23 Nov)."""
        import ink_w as W_
        z = torch.zeros(1, 4, W_.H, dtype=torch.bfloat16)
        self.tt.add_context(z, 0)
        self.tt.draft(0, 1)
        ttnn.synchronize_device(self.tt.dev)
        self.reset()

    def reset(self):
        self.tt.last_feat = None   # stale cache rows stay masked: positions restart at 0 and are rewritten first

    def add_context(self, feats, pos0):
        self.tt.add_context(feats.bfloat16(), pos0)

    def draft(self, anchor, p):
        return self.tt.draft(anchor, p)
