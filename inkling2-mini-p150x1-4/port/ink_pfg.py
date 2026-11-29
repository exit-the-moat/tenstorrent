"""bsfp4 PF1: PfgMM, the grouped prefill expert matmul (kernels/pfg_*). Slots (32 token rows each, sorted by expert)
form groups of <= CMAX consecutive slots of one expert; a job = (group, column job): the job's bsfp4 columns are decoded
ONCE (pfx3's scaled bf16 decode) and multiplied with every slot of the group (pfx3 decodes once per slot).
  act=True  (gate_up): columns gate p / up NT/2 + p, the capped SwiGLU in the epilogue -> mid [1, S, 32, N/2]
  act=False (down):    column p -> out [1, S, 32, N]
Inputs as PfxMM.grouped: xs [1, S, 32, K] bf16 slot tiles, sid_rows = the expert of each slot (sorted, python list)."""
import os
import struct
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def groups(sid_rows, cmax):
    """slots (sorted by expert) -> [(first slot, count, expert)], runs of <= cmax slots of one expert."""
    g, i, n = [], 0, len(sid_rows)
    while i < n:
        j = i
        while j < n and sid_rows[j] == sid_rows[i] and j - i < cmax:
            j += 1
        g.append((i, j - i, int(sid_rows[i])))
        i = j
    return g


class _BF8W:   # TR1: the BsW fields the launch reads, for a BF8 N-major stack
    def __init__(self, t, K, N):
        self.codes = self.scales = t
        self.K, self.N, self.spg, self.goff, self.bf8 = K, N, 1088, 0, True


class PfgMM:
    def __init__(self, mesh, bsdec, n_cores=None, gcap=4.0, ucap=25.0):
        self.mesh, self.bd = mesh, bsdec
        g = mesh.compute_with_storage_grid_size()
        n = n_cores or int(os.environ.get("INK_PFG_CORES", str(g.x * g.y)))
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(n)]
        w_ = min(n, g.x)
        full, rest = divmod(n, w_)
        rngs = [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(w_ - 1, full - 1))] if full else []
        if rest:
            rngs.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rest - 1, full)))
        self.crs = ttnn.CoreRangeSet(rngs)
        self.gs, self.us = 1.0 / gcap, 1.0 / ucap

    def __call__(self, *a, **k):
        """PF3: a static-CB clash with resident L1 buffers (the decode model's, after its capture) retries with half the
        slots per group (CMAX 4 -> 2 -> 1: the A reservation is CMAX x KT tiles), remembered per phase."""
        act = a[4] if len(a) > 4 else k["act"]
        key = "gu" if act else "dn"
        self._cm = getattr(self, "_cm", {})
        while True:
            try:
                return self._call(*a, cmax=k.pop("cmax", None) or self._cm.get(key), **k)
            except RuntimeError as e:
                cm = self._cm.get(key) or int(os.environ.get("INK_PFG_CMAX", "4"))
                if "clash" not in str(e) or cm <= 1:
                    raise
                self._cm[key] = cm // 2
                print(f"bsfp4 PfgMM {key}: CMAX {cm} -> {cm // 2} (CBs clash with L1 buffers)", flush=True)

    def _call(self, xs, w, sid_rows, nslot, act, out=None, layer=None, which=None, cmax=None, wt=None, rowmap=None, ob=None,
              table=None, kn=None):
        """TR1: w a BF8 N-major stack (ink_emm8n map entry) with kn = (K, N) instead of a BsW."""
        if kn is not None:
            w = _BF8W(w, kn[0], kn[1])
        """PF2: wt [1, S, 32, 32] fp32 (gate_up: the activation rows times their routing weight); rowmap [1, 1, S, 32]
        uint32 + ob [1, 1, K M, H] fp32 (down: rows scattered to their k-major rows; out is not written)."""
        import time as _t
        _t0 = _t.perf_counter()
        cmax = cmax or int(os.environ.get("INK_PFG_CMAX", "4"))
        K, N = w.K, w.N
        KT, NT = K // 32, N // 32
        NP = NT // 2 if act else NT
        BT = self.bd.bt
        NSO = (KT + 15) // 16
        NCOL = 2 if act else 1
        import torch
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nslot, 32, NP * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                 self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        gt = xs if getattr(w, "bf8", False) else self.bd.gtable(layer, which)
        # PF1b: groups (runs of <= cmax slots of one expert), jobs (group, p) group-major, all in torch
        if table is not None:   # PF4: the card built the job table (CRoute CR_PFG)
            return self._launch(xs, w, nslot, act, out, gt, wt, rowmap, ob, table, cmax, NP, KT, NT, BT, NSO, NCOL, _t, _t0)
        key = (tuple(int(v) for v in sid_rows[:nslot]), NP, cmax)
        plan = getattr(self, "_plans", {}).get(key)
        sid = torch.as_tensor(list(sid_rows[:nslot]), dtype=torch.int64)
        newrun = torch.ones(nslot, dtype=torch.bool)
        newrun[1:] = sid[1:] != sid[:-1]
        run_id = torch.cumsum(newrun.long(), 0) - 1
        run_start = torch.nonzero(newrun).flatten()
        pos_in_run = torch.arange(nslot) - run_start[run_id]
        gfirst = (pos_in_run % cmax) == 0
        ga = torch.nonzero(gfirst).flatten()                                   # group first slot
        gend = torch.cat([ga[1:], torch.tensor([nslot])])
        run_end = torch.cat([run_start[1:], torch.tensor([nslot])])[run_id[ga]]
        gc = torch.minimum(gend, run_end) - ga
        ge = sid[ga]
        G = len(ga)
        pj = torch.arange(NP).repeat(G)
        ja, jc, je = ga.repeat_interleave(NP), gc.repeat_interleave(NP), ge.repeat_interleave(NP)
        WD = float(os.environ.get("INK_PFG_WD", "1.5"))
        wts = NCOL * WD + jc.double() * NCOL
        cum = torch.cumsum(wts, 0)
        nc = len(self.cores)
        cuts = torch.searchsorted(cum, cum[-1] * torch.arange(1, nc).double() / nc, right=False) + 1
        bounds = torch.cat([torch.tensor([0]), cuts.clamp(max=len(pj)), torch.tensor([len(pj)])])
        cnt = (bounds[1:] - bounds[:-1])
        MAXJ = int(cnt.max())
        meta = (ja | (jc << 10) | (je << 14) | (pj << 22)).to(torch.int64)
        core_of = torch.repeat_interleave(torch.arange(nc), cnt)
        jidx = torch.arange(len(pj)) - bounds[core_of]
        first_on_core = jidx == 0
        prev_a = torch.cat([torch.tensor([-1]), ja[:-1]])
        meta |= ((first_on_core | (ja != prev_a)).long() << 30)
        RW = int(os.environ.get("INK_PFG_RW", "320"))                        # fixed row words (64-byte multiple): one program per shape
        assert MAXJ + 1 <= RW, f"PfgMM: {MAXJ} jobs on one core"
        tbl = torch.zeros(nc, RW, dtype=torch.int64)
        tbl[:, 0] = cnt
        tbl[core_of, 1 + jidx] = meta
        _ta = _t.perf_counter()
        if plan is None:   # the same routing again (e.g. a trace capture after an eager call): no new upload
            plan = ttnn.from_torch(tbl.to(torch.int32).reshape(1, 1, nc, RW).contiguous(), dtype=ttnn.uint32,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh)
            self._plans = {k_: v_ for k_, v_ in list(getattr(self, "_plans", {}).items())[-3:]}
            self._plans[key] = plan
        tt = plan
        _tb = _t.perf_counter()
        self.tp = getattr(self, "tp", [0.0, 0.0, 0.0]); self.tp[0] += _ta - _t0; self.tp[1] += _tb - _ta
        return self._launch(xs, w, nslot, act, out, gt, wt, rowmap, ob, tt, cmax, NP, KT, NT, BT, NSO, NCOL, _t, _t0)

    def _launch(self, xs, w, nslot, act, out, gt, wt, rowmap, ob, tt, cmax, NP, KT, NT, BT, NSO, NCOL, _t, _t0):
        selft = int(tt.shape[-1]) == 128 + 32 and len(tt.shape) == 2   # bsfp4: CRoute's cnt -> the cores build their rows
        RW = int(os.environ.get("INK_PFG_RW_SELF", "512")) if selft else int(tt.shape[-1])
        rowb = RW * 4
        _tb = _t.perf_counter()
        self._keep = tt   # alive until the next call (the program reads it)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr = ttnn.RuntimeArgs()
        wt_, rm_, ob_ = wt if wt is not None else xs, rowmap if rowmap is not None else xs, ob if ob is not None else out
        rr_ = wt if wt is not None else rowmap
        rowbytes = int(rr_.shape[-1]) * 4 if rr_ is not None else 0   # PF2b: wt / rowmap = single-page rows [1, SMAX*32]
        base = [w.codes.buffer_address(), w.scales.buffer_address(), self.bd.sel.buffer_address(), gt.buffer_address(),
                xs.buffer_address(), out.buffer_address(), tt.buffer_address(), rowb]
        for i, core in enumerate(self.cores):
            rr[core.x][core.y] = base + [i, wt_.buffer_address(), rm_.buffer_address(), ob_.buffer_address(),
                                         (ob.shape[-1] // 32) if ob is not None else 0, rowbytes]
        D3 = int(os.environ.get("INK_PFX3_D", "4"))
        RBK = 2 * D3
        ct = [KT, NT, BT, w.spg, w.goff, int(act), cmax] + acc(w.codes, w.scales, self.bd.sel, gt, xs, out) + [RBK] + acc(tt, wt_, rm_, ob_)
        bf8 = getattr(w, "bf8", False)
        dfs = [(d_, "1") for d_ in os.environ.get("INK_PFG_WDEFS", "").split("+") if d_] + [("PFX3_D", str(D3))] \
            + ([("PFG_SFAST", "1")] if os.environ.get("INK_PFG_SFAST", "0") == "1" else []) \
            + ([("PFG_AINC", "1")] if os.environ.get("INK_PFG_AINC", "0") == "1" else []) + ([("PFG_TRID", "1")] if os.environ.get("INK_PFG_TRID", "0") == "1" else []) + ([("PFG_WT", "1")] if wt is not None else []) + ([("PFG_SCAT", "1")] if ob is not None else []) \
            + ([("PFG_BF8", "1")] if bf8 else [])             + ([("PFG_SELF", "1"), ("PFG_NC", str(len(self.cores))), ("PFG_NOWN", str(self.mesh.get_num_devices() if hasattr(self.mesh, "get_num_devices") else 1))] if selft else [])
        _ord = __import__("ink_croute").slot_order(self.mesh.get_num_devices() if hasattr(self.mesh, "get_num_devices") else 1)
        if selft and _ord > 1 and os.environ.get("INK_PFG_ORD_OFF", "0") != "1":   # (OFF: negative test only) bsfp4 router step 1: CRoute's card-major slot order
            dfs = dfs + [("PFG_ORD", str(_ord))]
        kd = lambda src, cta, rt, cfg, d_: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=cta, runtime_args=rt, config=cfg, defines=d_)
        cdefs = ([("PFG_HIFI2", "1")] if os.environ.get("INK_PFG_FID", "HiFi2") == "HiFi2" else []) + ([("PFG_LOFI", "1")] if os.environ.get("INK_PFG_FID", "HiFi2") == "LoFi" else []) + ([("PFG_WT", "1")] if wt is not None else []) \
            + ([("PFG_BF8", "1")] if bf8 else [])
        cdefs = cdefs + [(d_, "1") for d_ in os.environ.get("INK_PFG_CDEFS", "").split("+") if d_]   # timing probes
        if os.environ.get("INK_PFG_AINC", "0") == "1":
            cdefs = cdefs + [("PFG_AINC", "1")]
        if os.environ.get("INK_PFG_PAIR", "0") == "1":
            cdefs = cdefs + [("PFG_PAIR", "1")]
        cc = self.bd._cc()
        if wt is not None:
            utd = list(cc.unpack_to_dest_mode)
            utd[29] = ttnn.UnpackToDestMode.UnpackToDestFp32   # the routing weights exact into DEST
            cc.unpack_to_dest_mode = utd
        kernels = [kd("pfg_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor(), dfs),
                   kd("pfg_dm.cpp", [1] + ct, rr, ttnn.WriterConfigDescriptor(), dfs),
                   kd("pfg_compute.cpp", [KT, NT, int(act), cmax, _bits(self.gs), _bits(self.us)], [], cc, cdefs)]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        B16 = ttnn.bfloat16
        F32 = ttnn.float32
        cbs = [cb(0, RBK * BT, ttnn.bfloat4_b, 512), cb(1, 2 * NSO, ttnn.DataType.FP8_E4M3, 1024), cb(2, cmax * KT, B16, 2048),
               cb(3, 2, ttnn.float32, 4096), cb(7, 16, B16, 2048),
               cb(16, 2, F32, 4096) if ob is not None else cb(16, 2, B16, 2048), cb(25, NSO, B16, 2048),
               cb(26, NCOL * KT, ttnn.bfloat8_b, 1088) if bf8 else cb(26, NCOL * KT, B16, 2048), cb(27, 4, B16, 2048), cb(28, 2, B16, 2048),
               cb(5, 1, ttnn.uint32, rowb), cb(6, 1, ttnn.uint32, rowb), cb(8, 1, ttnn.uint32, rowb)]
        if wt is not None:
            cbs += [cb(29, cmax, F32, 4096), cb(31, 1, F32, 4096 + 128)]
        if ob is not None:
            cbs.append(cb(30, 1, ttnn.uint32, cmax * 128))
        if selft:
            cbs += [cb(9, 1, ttnn.uint32, 1024), cb(10, 1, ttnn.uint32, 1024)]
        pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        assert rr_ is None or rowbytes >= nslot * 128
        _t1 = _t.perf_counter()
        ttnn.generic_op([w.codes, w.scales, self.bd.sel, gt, xs, out, tt] + [t for t in (wt, rowmap, ob) if t is not None], pd)
        _t2 = _t.perf_counter()
        self.th = getattr(self, "th", [0.0, 0.0, 0])
        self.th[0] += _t1 - _t0; self.th[1] += _t2 - _t1; self.th[2] += 1
        self.tp = getattr(self, "tp", [0.0, 0.0, 0.0]); self.tp[2] += _t1 - _tb
        return out


def combine_k(ob, M, K, H, out_dtype=ttnn.bfloat16):
    """PF2: y [1, 1, M, H] = sum over k of the k-major rows ob [1, 1, K M, H] (fp32, k ascending), cast to out_dtype."""
    acc = ttnn.slice(ob, (0, 0, 0, 0), (1, 1, M, H))
    for k in range(1, K):
        acc = ttnn.add(acc, ttnn.slice(ob, (0, 0, k * M, 0), (1, 1, (k + 1) * M, H)))
    return ttnn.typecast(acc, out_dtype) if out_dtype != ttnn.float32 else acc
