"""bsfp4 S66: VerifyTT, the speculation verify step on 1 card: one forward over M token rows (M = 1 + drafts) at
positions p .. p+M-1 on top of an InklingTT's weights, caches and states, traceable (positions, idx rows, the accepted
count are device inputs).

Per visit, mirroring InklingTT._forward / layer / attention / moe with M rows:
  reads / norms    the M-row ttnn chain (stopgap until ink2's M-row ARes): softmax over rms(src) . q per token
  controllers      CtlM (bsfp4 S64)
  q / r / bias     merged projection y = x @ wqm; HNormM.attdm_q (S60), BiasBM (S62 / S63)
  k / v            local: KVNCM (S57, conv + norm + cache rows at pos + t, ring); global: Conv4M dyn + HNormM cache rows
  attention        ink2's AttD-M (rows = M x NG, S47), SGateM (S61), x @ wo
  attn conv        Conv4M conv4r (+ residual h) (S55 / S66)
  MoE              Route8XM (S65) -> ExpertMMV + combine (S44-S51) -> Conv4M res (the tail, S58); BF8 layers: the
                   decode's one-token expert path per token, then Conv4M res
  head             bf16(final read) @ lm_head (M rows)
State: the KV caches are written at pos .. pos+M-1 (rejected rows are overwritten by the next pass); every conv
history is a Conv4M row buffer E (deferred commit at the accepted count c, a device value).
Limitation: on the local ring (1024 slots) the M new keys overwrite the oldest keys (distance WIN-M+1 ..) that the
earlier tokens of the block still see in the plain decode: exact only while p + M <= 1024 (fix: a larger verify ring)."""
import os
import torch
import ttnn

import ink_w as W
import ink_tt as T
from ink_bsfp4 import BsW
from ink_conv4m import Conv4M
from ink_hnormm import HNormM
from ink_hnormmp import HNormMP
from ink_kvncm import KVNCM
from ink_sgatem import SGateM
from ink_biasbm import BiasBM
from ink_ctlm import CtlM
from ink_rtxm import Route8XM
from ink_emmv import ExpertMMV
from ink_attd import AttD
from ink_ares4m import ARes4M
from ink_kvc import KVC

ARES4M = os.environ.get("INK_VER_ARES4M", "1") == "1"   # S68: ink2's ARes4M (bitwise per row vs the decode ARes4)
VRING = os.environ.get("INK_VER_RING", "1") == "1"      # S68: ink2's ring scheme (block rows in the padding slots, KVC)
TAPS = (4, 22, 40)                                        # drafter taps: h after these visits + the final normed state
PB = 1025                                                 # first padding slot of the local cache (sink tile)
CS = os.environ.get("INK_VER_CS", "1") == "1"   # S75: co-scheduled local visits (two launches for q norm, k/v, bias)
CRAM = os.environ.get("INK_VER_CRAM", "0") == "1"   # ink2 mk: conv -> ARes4M (mlp input) chained in one launch
CRAM_SEM = 7
VX = os.environ.get("INK_VER_VX", "1") == "1"   # S71: ink2's AttD.verify_m (S57/S59/S60: exact ring order + per-query partition)

BF16, F32, TILE, RM = ttnn.bfloat16, ttnn.float32, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG


# S79: whether a trace capture is open, whoever opened it (callers like ink2's spec_run capture forward() with their own
# begin_trace_capture): the decode prefetch request must then be captured INTO the trace (queue(capture=True)), else
# it is issued once at capture time and every replay's prefetched matmuls wait for blocks that never come (the hang).
_TRACING = [0]
KEEPL1 = os.environ.get("INK_VER_KEEPL1", "0") == "1"   # S80: also keep L1 buffers deallocated during a capture (L1 budget!)
if not getattr(ttnn, "_vt_trace_hook", False):
    _btc, _etc = ttnn.begin_trace_capture, ttnn.end_trace_capture

    def _begin(*a, **k):
        r = _btc(*a, **k)
        _TRACING[0] += 1
        return r

    def _end(*a, **k):
        _TRACING[0] = max(0, _TRACING[0] - 1)
        return _etc(*a, **k)
    ttnn.begin_trace_capture, ttnn.end_trace_capture = _begin, _end
    ttnn._vt_trace_hook = True


def tracing():
    return _TRACING[0] > 0


def _in_dram(t):
    try:
        return t.storage_type() == ttnn.StorageType.DEVICE and t.memory_config().buffer_type == ttnn.BufferType.DRAM
    except Exception:  # noqa: BLE001
        return False


class keep_allocs:
    """S69: keep every tensor the ttnn calls inside the block return (trace captures): a captured trace writes its
    intermediates on every replay, so their memory must never be handed to a later allocation (persistent buffers
    allocated after a capture into freed trace memory were silently overwritten: inf rows in the S69 diagnosis)."""
    _mods = None

    def __init__(self, keep):
        self.keep, self.saved = keep, []

    def __enter__(self):
        mods = [ttnn] + [getattr(ttnn, n) for n in ("experimental", "transformer") if hasattr(ttnn, n)]
        for mod in mods:
            for name in dir(mod):
                if name.startswith("_") or name in ("Tensor", "Shape", "MemoryConfig", "begin_trace_capture",
                                                    "end_trace_capture", "execute_trace", "release_trace", "synchronize_device"):
                    continue
                f = getattr(mod, name, None)
                if f is None or isinstance(f, type) or not callable(f) or type(f).__name__ == "module":
                    continue
                self.saved.append((mod, name, f))
                setattr(mod, name, self._dealloc_wrap(f) if name == "deallocate" else self._wrap(f))
        # S80 (ink2's finding): explicit deallocate() of a DRAM buffer during the capture frees memory the trace still
        # writes on replay: keep those (L1 ones are freed as before: keeping them would fill L1)
        self.tsaved = None
        try:
            od = ttnn.Tensor.deallocate
            keep = self.keep

            def tdealloc(t, *a, **k):
                if _in_dram(t) or KEEPL1:
                    keep.append(t)
                    return None
                return od(t, *a, **k)
            ttnn.Tensor.deallocate = tdealloc
            self.tsaved = od
        except (AttributeError, TypeError):
            pass
        return self

    def _dealloc_wrap(self, f):
        keep = self.keep

        def w(t, *a, **k):
            if isinstance(t, ttnn.Tensor) and (_in_dram(t) or KEEPL1):
                keep.append(t)
                return None
            return f(t, *a, **k)
        return w

    def _wrap(self, f):
        keep = self.keep

        def w(*a, **k):
            r = f(*a, **k)
            for x in (r if isinstance(r, (list, tuple)) else (r,)):
                if isinstance(x, ttnn.Tensor) and _in_dram(x):   # DRAM only: kept L1 intermediates would fill L1
                    keep.append(x)
            return r
        return w

    def __exit__(self, *exc):
        for mod, name, f in reversed(self.saved):
            setattr(mod, name, f)
        if self.tsaved is not None:
            ttnn.Tensor.deallocate = self.tsaved
        return False


class VerifyTT:
    def __init__(self, m, M):
        self.m, self.d, self.M = m, m.d, M
        dev = m.d.dev
        self.dev = dev
        self.NH, self.NKV = m.nh, m.nkv
        self.NG = self.NH // self.NKV
        self.cm = Conv4M(dev, max_cores=72)
        self.hm = HNormM(dev)
        self.hp = (HNormMP(dev) if (os.environ.get("INK_HN_PACK", "1") == "1" and os.environ.get("INK_HN_SPACK", "1") == "1"
                                    and os.environ.get("INK_VER_HNP", "1") == "1") else None)
        if os.environ.get("INK_VER_KVNCMP", "1") == "1":   # S74: ink2's KVNCMP (00b9191): the k / v norms in the decode's packed order
            from ink_kvncmp import KVNCMP
            self.kvm = KVNCMP(dev)
        else:
            self.kvm = KVNCM(dev)
        self.kvm.cm = self.cm
        self.sgm = SGateM(dev)
        self.bbm = BiasBM(dev)
        if M >= 4 and os.environ.get("INK_VER_CTLMT", "1") == "1":   # bsfp4 S91: tokens in the tile rows, weights once (default on, M >= 4)
            from ink_ctlmt import CtlMT
            self.ctl = CtlMT(dev, W.H, W.EPS)
        elif M > 3 and os.environ.get("INK_VER_CTLMR", "1") == "1":   # (M = 3: CtlM is faster)   # S78: weights once per group, tokens looped in-kernel
            from ink_ctlmr import CtlMR
            self.ctl = CtlMR(dev, W.H, W.EPS, nc=int(os.environ.get("INK_CTLF_NC", "8")))
        else:
            self.ctl = CtlM(dev, W.H, W.EPS, nc=int(os.environ.get("INK_CTLF_NC", "8")))
        if 3 <= M <= 32 and os.environ.get("INK_VER_RTXR", "1") == "1":   # ink2 S83: rows in the tile, router weights once
            from ink_rtxr import Route8XR
            self.rx = Route8XR(dev, W.E, W.K, scale=W.RSCALE * (W.GCAP * W.UCAP if T.ALG else 1.0))
        else:
            self.rx = Route8XM(dev, W.E, W.K, scale=W.RSCALE * (W.GCAP * W.UCAP if T.ALG else 1.0))
        rb0, pm0 = (16, 1) if 2 < M <= 4 else (20, 2)   # S73: the largest that fit next to the decode (PF on), traced M=8 / 4
        self.e8m = None
        if os.environ.get("INK_VER_E8M", "1") == "1":
            try:
                from ink_emm8xm import ExpertMM8XM
                self.e8m = ExpertMM8XM(dev, gcap=W.GCAP, ucap=W.UCAP)
            except ImportError:
                pass
        self.emv = ExpertMMV(dev, RB=int(os.environ.get("INK_VER_EMMV_RB", str(rb0))))
        self.emv.PMAXB = int(os.environ.get("INK_VER_EMMV_PMAX", str(pm0)))   # L1 next to the model's resident tensors
        if hasattr(self.emv, "RMAX"):   # ink2 mk: bsfp4 S90 (runs of <= RMAX slots) replaces the S67 PMAX cap, same L1
            r_ = self.emv.PMAXB * self.emv.PK
            if r_ < self.emv.RMAX:
                self.emv.RMAX = r_
                self.emv.defs = [d_ for d_ in self.emv.defs if d_[0] != "EMMV_RMAX"] + [("EMMV_RMAX", str(r_))]
        self._emv_fallback = [(16, 2), (16, 1), (12, 1), (8, 1)]
        self.attd = m.attd if getattr(m, "attd", None) is not None else AttD(dev, J=4)
        assert M <= 32 and (M * self.NG <= 32 or os.environ.get("INK_VER_BATCHED", "0") == "1")   # ink2 S89: the batched 8x4 pass runs the per-stream ops on R = M / S rows (row bases)
        if ARES4M and M > 10:   # ink2 mk: > 10 rows (8x4): ink2 S91 ARes4MS (shared reads per part), else S87 ARes4MT
            a4c = os.environ.get("INK_VER_A4CLS", "mw")   # mw: ARes4MW (ink2 f7c6755 fix; 8x4 probe lossless 90.60 ms vs ms 94.8)
            if a4c == "mw":   # ink2 S92 ARes4MW (357f0a2): the fastest 32-row read, bitwise
                from ink_ares4mw import ARes4MW as _A4
            elif a4c == "ms":
                from ink_ares4ms import ARes4MS as _A4
            else:
                from ink_ares4mt import ARes4MT as _A4
            self.am = _A4(dev, dim=W.H, M=M)
        else:
            self.am = ARes4M(dev, dim=W.H, M=M) if ARES4M else None
        from ink_addnm import InkNormM
        self.nm = InkNormM(dev, dim=W.H, n_cores=8, M=M) if os.environ.get("INK_VER_NM", "1") == "1" else None
        if self.am is not None and os.environ.get("INK_VER_A4SHARE", "1") == "1":
            self._share_a4_bf()
        if os.environ.get("INK_VER_ATTDSHARE", "1") == "1" and hasattr(self.attd, "consts"):
            # S71: the verify-mode AttD constants (cpt 0: [ones, e, I, 0], the same on every core): one J = 8 shard, also
            # used by the J = 4 (local) plan, whose cores are a subset (each core reads its own copy): 8 KB of L1
            o = self.attd.origin
            t8 = self.attd.consts(8, self.NKV, M * self.NG, 0)
            for J in range(1, 8):
                self.attd._cst.setdefault((J, self.NKV, M * self.NG, 0, o), t8)
        self.kvc = KVC(dev, pb=PB, win=W.WIN) if (VRING and T.RING) else None
        i32 = lambda x: ttnn.from_torch(torch.tensor([x], dtype=torch.int32), dtype=ttnn.int32, device=dev)  # noqa: E731
        self.pos_last = i32(0)   # p0 + M - 1: the AttD / BiasBM chunk skip
        self.pos_pad = i32(PB)   # local block rows go to the padding slots PB + t
        self.p0_dev = i32(0)     # S71: the block's first position (verify_m)
        self.am_page = ttnn.from_torch(torch.zeros(1, 1, M, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=RM, device=dev)
        g_ = dev.compute_with_storage_grid_size()
        self._pool = [ttnn.CoreCoord(i % g_.x, i // g_.x) for i in range(g_.x * g_.y)]
        self._dsk = {}           # S71: M-row dsk2 instances (ink2 5580e5c) mirroring the decode's one-row ones
        self.pprev = ttnn.from_torch(torch.zeros(1, 1, 1, 16, dtype=torch.int32), dtype=ttnn.int32, layout=RM, device=dev)
        self.c_prev = self.p_prev = None
        self.bias_out = {loc: ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.NKV * 32, T.LL if loc else T.L]), BF16, TILE, dev,
                                                             DRAM) for loc in (True, False)}   # reused by every visit (L1 is full)
        self.lm_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, 200064]), F32, TILE, dev, DRAM)
        self.taps_dev = []
        self._trace_keep = []
        self._settled = False
        self.emb = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, W.H]), BF16, TILE, dev, DRAM)
        self.pos_t = {loc: ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.int32, device=dev) for loc in (True, False)}
        self.idxr = {loc: ttnn.from_torch(torch.zeros(1, 1, M, T.LL if loc else T.L, dtype=torch.int32), dtype=ttnn.uint32,
                                          layout=RM, device=dev) for loc in (True, False)}
        self.cidx = self.cm.cidx(0)
        # BiasBM reads garbage from the model's PT tensors (S66 gate: no masks; a plain 2D DRAM copy works): own copies
        self.PT = {l: ttnn.from_torch(ttnn.to_torch(Ld["PT"]).reshape(-1, 32).bfloat16(), dtype=BF16, layout=RM, device=dev, memory_config=DRAM)
                   for l, Ld in enumerate(m.L) if Ld is not None and "PT" in Ld}
        self.dbg, self.dbgv = None, 0
        self.E = None
        self.trace = None

    # ---------------------------------------------------------------- state
    def seed(self):
        """the conv row buffers from the model's current histories (c = 0 for the first pass)."""
        new = [{c: self.cm.seed(st.hist, mem=DRAM) for c, st in cv.items()} for cv in self.m.conv]
        if self.E is None:
            self.E = new
            return
        for eo, en in zip(self.E, new):   # in place (a captured trace holds these addresses)
            for c in eo:
                ttnn.copy(en[c], eo[c])
                ttnn.deallocate(en[c])

    def qidx(self, loc, p, t):
        """bias index row of the query t at position p = p0 + t: the decode _idx rule; with the ring scheme (local) the
        block's keys 0..t sit in the padding slots PB + t' (distance t - t') and their ring slots (old keys) are masked
        (ink2's Verify._qidx)."""
        m = self.m
        p0 = m.pos
        m.pos = p
        m._idx_host = lambda idx: None
        try:
            m._idx(loc)
        finally:
            del m._idx_host
            m.pos = p0
        idx = m._last_idx.clone().reshape(-1)
        if loc and self.kvc is not None and not VX:
            for tp in range(t + 1):
                idx[(p - t + tp) % W.WIN] = 1025
                idx[PB + tp] = t - tp
        return idx

    def qidx_rows(self, loc, pos):
        """S80: the M idx rows at once (torch broadcasting; the decode's _idx rules exactly, incl. ink2's padding-masked
        rows when the exact ring order is off): ~10x less host time per pass than M qidx() calls."""
        M = self.M
        if os.environ.get("INK_VER_QIDXV", "1") != "1" or (loc and self.kvc is not None and not VX) or (loc and not T.RING):
            return [self.qidx(loc, pos + t, t) for t in range(M)]
        P = torch.arange(pos, pos + M, dtype=torch.int64).reshape(M, 1)
        if loc:
            LL = T.LL
            idx = torch.full((M, LL), 1025, dtype=torch.int32)
            r = torch.arange(W.WIN, dtype=torch.int64).reshape(1, -1)
            dist = (P - r) % W.WIN
            ok = (P - dist) >= 0
            idx[:, :W.WIN] = torch.where(ok, dist, torch.full_like(dist, 1025)).int()
            idx[:, W.WIN] = 1026
        else:
            L = T.L
            j = torch.arange(L, dtype=torch.int64).reshape(1, -1)
            dist = P - j
            ok = (dist >= 0) & (j < L - 1)
            near = ok & (dist < W.REXT)
            idx = torch.full((M, L), 1025, dtype=torch.int64)
            idx = torch.where(near, dist, idx)
            idx = torch.where(ok & ~near, torch.full_like(idx, 1024), idx)
            idx[:, L - 1] = 1026
            idx = idx.int()
        if os.environ.get("INK_VER_QIDX_CHECK", "0") == "1":
            ref = torch.stack([self.qidx(loc, pos + t, t) for t in range(M)])
            assert torch.equal(ref.int(), idx), f"qidx_rows mismatch loc={loc} pos={pos}"
        return list(idx)

    def set_inputs(self, tokens, pos, c, pprev=None):
        """tokens: the M input tokens of this pass, at positions pos .. pos+M-1; c: the previous pass's accepted count
        (pprev: that pass's first position, for the ring commit KVC; c = 0: nothing to commit)."""
        M, m = self.M, self.m
        assert len(tokens) == M and pos + M < W.LS_FLOOR, "positions past the log-scaling floor need tau rows"
        emb = torch.stack([m.emb_sl[int(t)].reshape(W.H) for t in tokens]).reshape(1, 1, M, W.H)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(emb, dtype=BF16, layout=TILE), self.emb)
        i32 = lambda x: ttnn.from_torch(torch.tensor([x], dtype=torch.int32), dtype=ttnn.int32)  # noqa: E731
        ttnn.copy_host_to_device_tensor(i32(pos + M - 1), self.pos_last)
        ttnn.copy_host_to_device_tensor(i32(pos), self.p0_dev)
        if pprev is None and c > 0:   # the previous pass started c positions earlier (ink2: callers without pprev)
            pprev = pos - c
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([pprev or 0] + [0] * 15, dtype=torch.int32).reshape(1, 1, 1, 16),
                                                        dtype=ttnn.int32, layout=RM), self.pprev)
        for loc in (True, False):
            pp = pos % W.WIN if (loc and T.RING) else pos
            ttnn.copy_host_to_device_tensor(i32(pp), self.pos_t[loc])
            rows = self.qidx_rows(loc, pos)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.stack(rows).reshape(1, 1, M, -1).int(), dtype=ttnn.uint32, layout=RM),
                                            self.idxr[loc])
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([c] + [0] * 15, dtype=torch.int32).reshape(1, 1, 1, 16),
                                                        dtype=ttnn.uint32, layout=RM), self.cidx)

    # ---------------------------------------------------------------- helpers
    def mm(self, x, w, dtype=BF16):
        return ttnn.matmul(x, w, compute_kernel_config=self.d.hifi2, dtype=dtype)

    def dskm(self, name, one):
        """the M-row twin of one of the decode's DSK2 instances (same K, NP, C, RK, SB, r0)."""
        if name not in self._dsk:
            from ink_dsk import DSK2
            self._dsk[name] = DSK2(self.dev, one.KT * 32, one.NP, C=one.C, RK=one.RK, SB=one.SB, r0=one.r0, M=self.M)
        return self._dsk[name]

    def pfm(self, x, key, dtype=BF16, **kw):
        """the decode's prefetcher matmul for (layer, key) if the decode streams that weight, else None (consumed in the
        decode's order: wqm, wkv / kv2, wo per visit). The decode has a prefetcher but it is not started (no plain step
        since load): a hard error, never a silent fallback to another (non-bitwise) kernel."""
        m = self.m
        m._vl = self._l   # for any decode-path fallback that keys on the current layer (m.lin)
        if hasattr(m, "_pf") and not m._pf.started:
            raise RuntimeError("VerifyTT: the decode prefetcher is not started (run one plain traced step or m.capture() first)")
        if hasattr(m, "_pf") and m._pf.has(self._l, key):
            return m._pf.mm(x, self._l, key, dtype, exact_n=False, **kw)
        return None

    def proj(self, x, Ld, key, dtype=BF16):
        """S69: the decode's own projection path for this weight (attention linears), M rows: dsk2 wqm, the
        DRAM-sharded lin (wkv / wk / wv / wo), the 1D d.mm (kwproj / vwproj); INK_VER_PROJ=0: plain ttnn.matmul."""
        m, d = self.m, self.d
        if os.environ.get("INK_VER_PROJ", "1") != "1":
            return self.mm(x, Ld[key], dtype)
        if key == "wqm":
            y = self.pfm(x, "wqm")
            if y is not None:
                return y
            if "wqm_dsk" in Ld and hasattr(m, "_dskq"):   # S71: ink2's M-row dsk2
                return self.dskm("q", m._dskq)(x, Ld["wqm_dsk"])
            return m.lin(x, Ld, "wqm") if "wqm" in T.DSATT else d.mmw(x, Ld["wqm"])
        if key in ("wkv", "wo"):
            y = self.pfm(x, key, dtype)
            if y is not None:
                return y
        if key in ("kwproj", "vwproj"):
            return d.mm(x, Ld[key])
        return m.lin(x, Ld, key, dtype=dtype)

    def rmsb(self, x):
        r = self._rc.get(id(x))
        if r is None:
            r = self.d.bf(self.d.rms(x))
            self._rc[id(x)] = r
            self._keep.append(x)
        return r

    def ares(self, q, srcs, norm=None, wait=None, pre=None):
        """M-row read: per token softmax_i(rms(src_i) . q / sqrt(H)) over the sources -> one [1,1,M,H] fp32 per query
        row of q (a list when q has several rows); norm: the weighted RMSNorm on each (-> bf16). ARes4M (S68): the decode's
        ARes4 per token row, bitwise; persistent outputs per call site."""
        d, M = self.d, self.M
        if "ares" in os.environ.get("INK_VER_ABL", ""):   # timing ablation only: no read (the last source, or its norm)
            nk_ = q.shape[-2]
            base = srcs[-1]
            if norm is not None:
                ns_ = norm if isinstance(norm, (list, tuple)) else [norm] * nk_
                outs_ = [base for _ in ns_]
            else:
                outs_ = [base] * nk_
            return outs_ if nk_ > 1 else outs_[0]
        if self.am is not None and 1 <= len(srcs) <= 8 and q.shape[-2] <= 4:
            qb = self._qb.get(id(q))
            if qb is None:
                qb = d.bf(ttnn.multiply(q, W.H ** -0.5))
                self._qb[id(q)] = qb
            self._site += 1
            prev = os.environ.get("INK_A4_CDRAM")
            os.environ["INK_A4_CDRAM"] = os.environ.get("INK_VER_A4_CDRAM", "1")   # the parts' constants from DRAM (L1 is full)
            try:
                outs = self.am(qb, srcs, M, norm=norm, key=self._site, wait=wait, pre=pre) if pre else self.am(qb, srcs, M, norm=norm, key=self._site)
            finally:
                if prev is None:
                    del os.environ["INK_A4_CDRAM"]
                else:
                    os.environ["INK_A4_CDRAM"] = prev
            if os.environ.get("INK_VER_A4CHK_ON") == "1":   # ink2 S103 debug (eager only): ARes4 class vs ARes4MS per call
                if not hasattr(self, "_am_ref"):
                    from ink_ares4ms import ARes4MS
                    self._am_ref = ARes4MS(self.dev, dim=W.H, M=M)
                    self._chk_seen = set()
                os.environ["INK_A4_CDRAM"] = os.environ.get("INK_VER_A4_CDRAM", "1")
                ro = self._am_ref(qb, srcs, M, norm=norm, key=("chk", self._site))
                for oi, (a_, b_) in enumerate(zip(outs, ro)):
                    ta, tb = ttnn.to_torch(a_).float()[0, 0, :M], ttnn.to_torch(b_).float()[0, 0, :M]
                    if not torch.equal(ta, tb):
                        bad = [t for t in range(M) if not torch.equal(ta[t], tb[t])]
                        sig = (len(srcs), q.shape[-2], norm is not None, tuple(str(x.dtype) for x in srcs), tuple(str(x.memory_config().buffer_type) for x in srcs))
                        print(f"A4CHK site {self._site} out {oi}: rows differ {bad} maxdiff {(ta - tb).abs().max().item():.3e} sig {sig}", flush=True)
                        if not getattr(self, "_chk_qp", False):
                            self._chk_qp = True
                            for pi_, pt_ in enumerate(self.am.parts[:3]):
                                e_ = pt_._qpad.get(id(qb))
                                qh = ttnn.to_torch(qb).float().reshape(-1, W.H)
                                if e_ is None:
                                    print(f"A4CHK part {pi_}: no qpad entry for this qb", flush=True)
                                    continue
                                pq = ttnn.to_torch(e_[1]).float().reshape(32, W.H)
                                okA = all(torch.equal(pq[2 * j + 1], qh[j]) for j in range(qh.shape[0]))
                                okB = all(torch.equal(pq[16 + 2 * j + 1], qh[j]) for j in range(qh.shape[0]))
                                print(f"A4CHK part {pi_}: qpad entry is this qb {e_[0] is qb}; rows A ok {okA}, rows B ok {okB}, nonzero rows {[r for r in range(32) if pq[r].abs().max() > 0]}", flush=True)
                        if not getattr(self, "_chk_cst", False):
                            self._chk_cst = True
                            for pi_, pt_ in enumerate(self.am.parts[:4]):
                                kk_, nn_ = q.shape[-2], len(srcs)
                                bf = getattr(pt_, "_bf_one", None)
                                if bf is not None:
                                    got_ = ttnn.to_torch(bf).float().reshape(-1, 32)
                                    exp_ = pt_._bf().reshape(1, -1, 32).repeat(pt_.nc, 1, 1).reshape(-1, 32)
                                    print(f"A4CHK part {pi_} bf16 shard (ones, Pm, Sel): equal {torch.equal(got_, exp_.bfloat16().float())}, diff rows {[r for r in range(got_.shape[0]) if not torch.equal(got_[r], exp_[r].bfloat16().float())][:12]}", flush=True)
                                cd_ = getattr(pt_, "_cdr", {}).get((kk_, nn_))
                                if cd_ is not None:
                                    mk_, rk_ = pt_._mk_host[(kk_, nn_)]
                                    exp_ = torch.cat([mk_, rk_, pt_._dm_host], 0).reshape(1, 1, 96, 32).repeat(1, 1, pt_.nc, 1).reshape(-1, 32)
                                    got_ = ttnn.to_torch(cd_).float().reshape(-1, 32)
                                    print(f"A4CHK part {pi_} fp32 DRAM consts: equal {torch.equal(got_, exp_)}", flush=True)
                        if not getattr(self, "_chk_copy", False):
                            self._chk_copy = True
                            cp_ = lambda x_: ttnn.from_torch(ttnn.to_torch(x_), dtype=x_.dtype, layout=ttnn.TILE_LAYOUT, device=self.dev)  # noqa: E731
                            nl_ = norm if isinstance(norm, (list, tuple)) else ([norm] if norm is not None else None)
                            for tag, args in (("copied srcs", (qb, [cp_(x_) for x_ in srcs], nl_)), ("copied norm", (qb, srcs, [cp_(w_) for w_ in nl_] if nl_ else None)),
                                              ("copied q", (cp_(qb), srcs, nl_))):
                                o3 = self.am(args[0], args[1], M, norm=args[2], key=("copy", tag, self._site))
                                t3 = ttnn.to_torch(o3[oi]).float()[0, 0, :M]
                                print(f"A4CHK same instance, {tag}: equal to MS {torch.equal(t3, tb)}; norm dtypes {[str(w_.dtype) for w_ in (nl_ or [])]} mc {[str(w_.memory_config().buffer_type) for w_ in (nl_ or [])]}", flush=True)
                        if not getattr(self, "_chk_rerun", False):
                            self._chk_rerun = True
                            for tag, inst in (("same instance", self.am), ("fresh instance", type(self.am)(self.dev, dim=W.H, M=M))):
                                o2 = inst(qb, srcs, M, norm=norm, key=("rerun", tag, self._site))
                                t2 = ttnn.to_torch(o2[oi]).float()[0, 0, :M]
                                print(f"A4CHK rerun ({tag}): equal to MS {torch.equal(t2, tb)}, equal to the first MW {torch.equal(t2, ta)}", flush=True)
                        if not getattr(self, "_chk_dumped", False):
                            self._chk_dumped = True
                            nl = norm if isinstance(norm, (list, tuple)) else ([norm] if norm is not None else [])
                            torch.save({"q": ttnn.to_torch(qb), "srcs": [ttnn.to_torch(x_) for x_ in srcs], "dt": [str(x_.dtype) for x_ in srcs],
                                        "norm": [ttnn.to_torch(w_) for w_ in nl], "shapes": [tuple(x_.shape) for x_ in srcs] + [tuple(qb.shape)],
                                        "padded": [tuple(x_.padded_shape) for x_ in srcs]}, "/out/a4chk_dump.pt")
                            print("A4CHK dumped /out/a4chk_dump.pt", [tuple(x_.shape) for x_ in srcs], tuple(qb.shape), [tuple(w_.shape) for w_ in nl], flush=True)
                if prev is None:
                    del os.environ["INK_A4_CDRAM"]
                else:
                    os.environ["INK_A4_CDRAM"] = prev
            raws = outs
            outs = [ttnn.reshape(o, ttnn.Shape([1, 1, M, W.H]), ttnn.Shape([1, 1, 32, W.H])) for o in outs]
            for o_, r_ in zip(outs, raws):
                self._raw[id(o_)] = r_
                self._keep.append(o_)
            return outs if q.shape[-2] > 1 else outs[0]
        R = [self.rmsb(s) for s in srcs]
        qb = self._qb.get(id(q))
        if qb is None:
            qb = d.bf(ttnn.multiply(q, W.H ** -0.5))
            self._qb[id(q)] = qb
        nk = q.shape[-2]
        sc = [ttnn.matmul(r, qb, transpose_b=True, compute_kernel_config=d.hifi, dtype=F32) for r in R]   # [1,1,M,nk]
        mx = sc[0]
        for t in sc[1:]:
            mx = ttnn.maximum(mx, t)
        e = [ttnn.exp(ttnn.subtract(t, mx)) for t in sc]
        z = e[0]
        for t in e[1:]:
            z = ttnn.add(z, t)
        rz = ttnn.reciprocal(z)
        wts = [ttnn.multiply(t, rz) for t in e]
        outs = []
        for k in range(nk):
            acc = None
            for wi, r in zip(wts, R):
                wk = wi if nk == 1 else ttnn.slice(wi, (0, 0, 0, k), (1, 1, M, k + 1))
                t = ttnn.multiply(d.f32(r), wk)
                acc = t if acc is None else ttnn.add(acc, t)
            outs.append(acc)
        if norm is not None:
            ns = norm if isinstance(norm, (list, tuple)) else [norm] * nk
            outs = [self.wn(o, w) for o, w in zip(outs, ns)]
        return outs if nk > 1 else outs[0]

    def wn(self, x, w):
        """bf16(RMSNorm(x) * w) on M rows: ink2's InkNormM (S72; the decode's addn wnorm per token row, one launch), else
        the decode wnorm per row (S68), else the d.rms chain"""
        if T.ADDN and self.nm is not None:
            self._site += 1
            x32 = self._raw.get(id(x))
            if x32 is None:
                x32 = ttnn.reshape(x, ttnn.Shape([1, 1, 32, W.H]))
            y = self.nm(x32, w, W.EPS, self.M, key=("wn", self._site))
            o = ttnn.reshape(y, ttnn.Shape([1, 1, self.M, W.H]), ttnn.Shape([1, 1, 32, W.H]))
            self._raw[id(o)] = y
            self._keep.append(o)
            return o
        if T.ADDN and os.environ.get("INK_VER_WN_ROWS", "1") == "1":
            return ttnn.concat([self.m.wnorm(ttnn.slice(x, (0, 0, t, 0), (1, 1, t + 1, W.H)), w) for t in range(self.M)], dim=2)
        return self.d.bf(self.d.rms(x, w))

    def P(self, v, name, t, kind="rows"):
        """debug probe: per-token rows of t at visit self.dbgv into self.dbg[name] ([M, ...] torch)"""
        if self.dbg is None or v != self.dbgv:
            return
        x = ttnn.to_torch(t).float()
        M, NKV, NG = self.M, self.NKV, self.NG
        if kind == "rows":
            x = x.reshape(-1, x.shape[-1])[:M]
        else:   # AttD-M layout [NKV*32, X]: row m*NG + j of tile g
            x = x.reshape(NKV, -1, x.shape[-1])[:, :M * NG].reshape(NKV, M, NG, -1).permute(1, 0, 2, 3).reshape(M, -1)
        self.dbg[name] = x

    def ctl_m(self, jobs, M, **kw):
        if "ctl" in os.environ.get("INK_VER_ABL", ""):   # timing ablation only: no controller program
            return [self.d.bf(j[1]) for j in jobs]
        if os.environ.get("INK_VER_CTLLOG", "0") == "1":   # bsfp4: controller call census (jobs per call)
            print(f"CTLLOG jobs {len(jobs)} M {M}", flush=True)
        if len(jobs) >= 2 and 3 <= M <= 8 and os.environ.get("INK_VER_CTLRT", "0") == "1":   # ink2 S84: rows in the tile
            if not hasattr(self, "_ctlrt"):
                from ink_ctlrt import CtlRT
                self._ctlrt = CtlRT(self.dev, W.H, W.EPS)
            return self._ctlrt.multi_m(jobs, M, **kw)
        return self.ctl.multi_m(jobs, M, **kw)

    def rows(self, t32):
        """[1,1,32,H] (CtlM output) -> [1,1,M,H]"""
        if t32.shape[-2] == self.M:
            return t32
        if os.environ.get("INK_VER_ROWSVIEW", "1") == "1":   # S76: a view of the padded tile rows (no slice program)
            o = ttnn.reshape(t32, ttnn.Shape([1, 1, self.M, t32.shape[-1]]), ttnn.Shape([1, 1, 32, t32.shape[-1]]))
            self._raw[id(o)] = t32
            self._keep.append(o)
            return o
        return ttnn.slice(t32, (0, 0, 0, 0), (1, 1, self.M, t32.shape[-1]))

    # ---------------------------------------------------------------- forward
    def forward(self, record=None):
        m, d, M = self.m, self.d, self.M
        self._rc, self._keep, self._site, self._raw = {}, [], 0, {}
        if hasattr(m, "_pf") and m._pf.started:   # the decode's prefetch request for one step's weights (in its order)
            m._pf.queue(bool(getattr(self, "_capturing", False)) or tracing())
        m._xs, m._keep = {}, []   # the decode lin's per-call activation shard cache (ids are only valid within one pass)
        if not hasattr(self, "_qb"):
            self._qb = {}   # persistent: ARes4 pads / caches per query tensor (no uploads inside a trace)
        if self.kvc is not None:   # the last pass's c accepted local k / v rows: padding slots -> ring slots (c = 0: none)
            for v, (l, p) in enumerate(m.vis):
                if m.L[l]["local"]:
                    self.kvc(m.K[v], m.V[v], self.cidx, self.pprev)
        h = self.wn(self.emb, m.embed_norm)
        self.taps_dev = []
        blocks = []
        pre_h = pre_blocks = prev_blocks = prev_h = None
        for v, (l, p) in enumerate(m.vis):
            if l == W.LOOP0:
                if p == 0:
                    pre_h, pre_blocks = h, list(blocks)
                else:
                    prev_blocks = blocks[len(pre_blocks) + 1:]
                    prev_h = h
                    h, blocks = pre_h, list(pre_blocks)
            mlist = self.ares(m.msg_q[l - W.LOOP0], prev_blocks + [prev_h]) if p > 0 else None
            h = self.layer(v, l, h, blocks, mlist)
            if l % W.NBLK == 0:
                blocks.append(self._block_in)
            if v in TAPS:
                self.taps_dev.append(h)
            if record is not None:
                record.append(ttnn.to_torch(h).float().reshape(M, -1)[:, :W.H])
        pf = getattr(m, "_pf", None)
        if pf is not None and pf.started and pf.pos != len(pf.order):
            # S77: the request of this pass must be consumed completely (a partly consumed request leaves blocks in the
            # global CB: the next pass reads stale weights and the prefetcher stalls -> a hang in a trace replay)
            done_ = set(pf.order[:pf.pos])
            miss = [k_ for k_ in pf.order[pf.pos:]][:12]
            raise RuntimeError(f"VerifyTT: the decode prefetch request was consumed {pf.pos} of {len(pf.order)}; next unconsumed {miss}")
        fin = self.ares(m.out_q, blocks + [h], norm=m.final_norm)
        self.taps_dev.append(fin)
        if record is not None:
            record.append(ttnn.to_torch(fin).float().reshape(-1, W.H)[:M])
        if hasattr(m, "_lmh") and os.environ.get("INK_VER_LMH", "1") == "1":   # S71: ink2's M-row LMHead (S62), + greedy page
            return m._lmh(d.bf(self._raw.get(id(fin), fin)), amax=self.am_page, valid=W.VOCAB, rows=M)
        return ttnn.matmul(d.bf(fin), m.head, compute_kernel_config=d.hifi2, dtype=F32)   # [1,1,M,200064]

    def layer(self, v, l, h, blocks, mlist):
        m, d, M = self.m, self.d, self.M
        Ld = m.L[l]
        self._l = l
        E = self.E[v]
        boundary = l % W.NBLK == 0
        self._block_in = h
        if Ld["local"]:
            if mlist is None and Ld["aq"] is not None and self.am is not None:   # decode S9b: read + norm in one program
                xq = xk = xv = self.ares(Ld["aq"], blocks + [h], norm=Ld["norm_in"])
            elif mlist is None:
                a = h if Ld["aq"] is None else self.ares(Ld["aq"], blocks + [h])
                xq = xk = xv = self.wn(a, Ld["norm_in"])
            else:
                a = h if Ld["aq"] is None else self.ares(Ld["aq"], blocks + [h])
                kw_ = {}
                self._kvshare = None
                if hasattr(m, "_pf") and m._pf.started and m._pf.has(l, "kv2") and os.environ.get("INK_VER_KVSHARE", "1") == "1":
                    # S80: k rows 0..M-1 and v rows bv.. of ONE tile = the prefetched k|v matmul's input (no concat: its
                    # C++ temporaries are freed inside the captured trace)
                    shared = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, W.H]), BF16, TILE, self.dev, DRAM)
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
                aq = ak = av = None
            elif Ld["aq"] is None:
                aq = ak = av = h
            else:
                aq, ak, av = self.ares(Ld["aq"], blocks + [h])
            if fused3:
                xq, xk, xv = self.ares(Ld["aq"], blocks + [h], norm=[Ld["norm_q"], Ld["norm_k"], Ld["norm_v"]])
            elif mlist is not None:
                o3 = self.ctl_m([(Ld["ctl_q"], d.f32(aq), mlist[0], Ld["norm_q"]), (Ld["ctl_k"], d.f32(ak), mlist[1], Ld["norm_k"]),
                                       (Ld["ctl_v"], d.f32(av), mlist[2], Ld["norm_v"])], M, out_mc=DRAM)
                xq, xk, xv = (self.rows(o) for o in o3)
            else:
                xq, xk, xv = self.wn(aq, Ld["norm_q"]), self.wn(ak, Ld["norm_k"]), self.wn(av, Ld["norm_v"])
        ao = self.attention(v, Ld, xq, xk, xv)
        lblocks = blocks + [h] if boundary else blocks
        ckw = dict(out_dtype=F32, cr=True, out_mc=DRAM) if boundary else dict(res=h, rnd=True, out_dtype=F32, out_mc=DRAM)
        cram = (CRAM and mlist is None and self.am is not None and 2 <= len(lblocks) + 1 <= 8 and Ld["mq"].shape[-2] <= 4
                and "ares" not in os.environ.get("INK_VER_ABL", ""))
        if cram:   # ink2 mk: the attention conv + residual and the MLP-input ARes4M as ONE launch (FUSE_CRA for M rows)
            acores = [c for pt in self.am.parts[:M] for c in pt.cores]
            aset = {(c.x, c.y) for c in acores}
            pool = [c for c in self._pool if (c.x, c.y) not in aset]
            kc, cc, iosc, hs = self.cm.build(ao, E["attn"], self.cidx, Ld["attnconv"], M, cores=pool, signal=(CRAM_SEM, acores), **ckw)
            nconv = self.cm.ncores
            self.P(v, "hs", hs)
            xm = self.ares(Ld["mq"], lblocks + [hs], norm=Ld["norm_mlp"], wait=(CRAM_SEM, nconv), pre=[(kc, cc, iosc)])
        else:
            hs = self.cm.step(ao, E["attn"], self.cidx, Ld["attnconv"], M, **ckw)
            self.P(v, "hs", hs)
        if cram:
            pass
        elif mlist is None and self.am is not None:
            xm = self.ares(Ld["mq"], lblocks + [hs], norm=Ld["norm_mlp"])
        elif mlist is None:
            xm = self.wn(self.ares(Ld["mq"], lblocks + [hs]), Ld["norm_mlp"])
        else:
            a_m = self.ares(Ld["mq"], lblocks + [hs])
            xm = self.rows(self.ctl_m([(Ld["ctl_mlp"], d.f32(a_m), mlist[3], Ld["norm_mlp"])], M, out_mc=DRAM)[0])
        self.P(v, "xm", xm)
        r = self.moe(v, l, xm, hs)
        self.P(v, "out", r)
        return r

    def attention(self, v, Ld, xq, xk, xv):
        m, d, M = self.m, self.d, self.M
        if os.environ.get("INK_VER_ABL", "") == "att":   # timing ablation only (output wrong): no attention block
            return xq
        NH, NKV, NG = self.NH, self.NKV, self.NG
        loc = Ld["local"]
        y = self.proj(xq, Ld, "wqm")                                                      # [1,1,M,6560] q | r | gate | sink
        self.P(v, "xq", xq); self.P(v, "xk", xk); self.P(v, "y", y)
        s0 = 2 * NH * W.HD + NH * W.DREL
        C = NKV * W.HD
        E = self.E[v]
        bargs = (y, self.PT[self._l], self.idxr[loc], T.LL if loc else T.L, NKV, NG, s0, (Ld["rscale"], W.REL_CLIP, (NH * W.HD) // 32), M)
        bkw = dict(pos=self.pos_last, nrt=W.WIN // 32 if (loc and T.RING) else None, out=self.bias_out[loc])
        if CS and loc and self.hp is not None and self.kvc is not None and self.dbg is None:
            q, bias = self.local_cs(v, Ld, xq, xk, xv, y, E, bargs, bkw)
        else:
            if self.hp is not None:   # S70: the decode's packed q norm (HN_PACK + HN_SPACK defaults), M rows
                q = self.hp.attdm_q(y, W.QK_CLIP, Ld["qscale"], M, NKV, NG, key=v)
            else:
                q = self.hm.attdm_q("l2", y, W.QK_CLIP, Ld["qscale"], M, NKV, NG)
            bias = self.bbm(*bargs, **bkw)
        self.P(v, "q", q, "g")
        if loc and CS and self.hp is not None and self.kvc is not None and self.dbg is None:
            pass   # k / v done in local_cs
        elif loc:
            if "wkv" in Ld and xk is xq and xv is xq:
                kx = vx = self.proj(xq, Ld, "wkv")
                kp, vp = 0, C // 32
                self._vrow = 0
            else:
                self._vrow = 0
                kx, vx, kp, vp = self.kv_sep(Ld, xk, xv)
            win = 0 if self.kvc is not None else (W.WIN if T.RING else 0)
            kvpos = self.pos_pad if self.kvc is not None else self.pos_t[True]
            self.kvm([dict(x=kx, xp0=kp, E=E["k"], taps=Ld["kconv"], cache=m.K[v], pos=kvpos, mode="l2", p=W.QK_CLIP, nh=NKV, win=win),
                      dict(x=vx, xp0=vp, E=E["v"], taps=Ld["vconv"], cache=m.V[v], pos=kvpos, mode="rms", p=W.EPS, nh=NKV, win=win,
                           xrow=getattr(self, "_vrow", 0))],
                     self.cidx, M)
        else:
            if "wkg_dsk" in Ld and hasattr(m, "_dskgk") and T.KVPAIR:   # the decode's FUSE_GCS: [wk|kw], [wv|vw] as a dsk2 pair
                from ink_dsk import dsk_pair
                Ng, Ck = Ld["wkg_dsk"].shape[-1], Ld["wk"].shape[-1]
                kvg = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, 2 * Ng]), BF16, TILE, self.dev, DRAM)
                dsk_pair(self.dev, [(self.dskm("gk", m._dskgk), xk, Ld["wkg_dsk"], 0), (self.dskm("gv", m._dskgv), xv, Ld["wvg_dsk"], Ng // 32)], kvg)
                sl = lambda a, b: ttnn.slice(kvg, (0, 0, 0, a), (1, 1, M, b))  # noqa: E731
                kb = self.cm.step(kvg, E["k"], self.cidx, None, M, out_dtype=BF16, dsmall=sl(Ck, Ng), sw=Ld["kstatic"])
                vb = self.cm.step(kvg, E["v"], self.cidx, None, M, out_dtype=BF16, x_page0=Ng // 32, dsmall=sl(Ng + Ck, 2 * Ng),
                                  sw=Ld["vstatic"])
            else:
                kb = self.cm.step(self.proj(xk, Ld, "wk"), E["k"], self.cidx, None, M, out_dtype=BF16,
                                  dsmall=self.proj(xk, Ld, "kwproj"), sw=Ld["kstatic"])
                vb = self.cm.step(self.proj(xv, Ld, "wv"), E["v"], self.cidx, None, M, out_dtype=BF16,
                                  dsmall=self.proj(xv, Ld, "vwproj"), sw=Ld["vstatic"])
            rows = HNormM.rows_by_token(M, NKV)
            self.hm("l2", kb, W.QK_CLIP, None, W.HD, rows, cache=(m.K[v], self.pos_t[False], 0))
            self.hm("rms", vb, W.EPS, None, W.HD, rows, cache=(m.V[v], self.pos_t[False], 0))
        self.P(v, "bias", bias, "g")
        if self.dbg is not None and v == self.dbgv:
            self.dbg["K"] = ttnn.to_torch(m.K[v]).float().clone()
            self.dbg["V"] = ttnn.to_torch(m.V[v]).float().clone()
        if VX and hasattr(self.attd, "verify_m"):
            o = self.attd.verify_m(q, m.K[v], m.V[v], bias, W.HD ** -0.5, bool(loc), self.pos_last, self.p0_dev, M, NG,
                                   nrt=W.WIN // 32 if (loc and T.RING) else None, exact_ring=bool(loc) and self.kvc is not None)
        else:
            o = self.attd(q, m.K[v], m.V[v], bias, W.HD ** -0.5, loc=bool(loc), pos=self.pos_last,
                          nrt=W.WIN // 32 if (loc and T.RING) else None, rows=M * NG)
        self.P(v, "o", o, "g")
        og = self.sgm(o, y, M, NKV, NG, g_page0=(NH * W.HD + NH * W.DREL) // 32)
        self.P(v, "og", og)
        r = self.d.bf(self.proj(og, Ld, "wo", dtype=m.red_dt))
        self.P(v, "ao", r)
        return r

    def local_cs(self, v, Ld, xq, xk, xv, y, E, bargs, bkw):
        """S75: a local visit's q norm, k / v convs, k / v norms + cache rows and the bias as TWO launches on disjoint cores
        ([q norm || k conv || v conv], [k norm || v norm || bias]) instead of five programs; the same programs, bitwise."""
        from ink_hnorm import launch
        m, M, NKV, NG = self.m, self.M, self.NKV, self.NG
        C = NKV * W.HD
        pool = self._pool
        if "wkv" in Ld and xk is xq and xv is xq:
            kx = vx = self.proj(xq, Ld, "wkv")
            kp, vp, vrow = 0, C // 32, 0
        else:
            self._vrow = 0
            kx, vx, kp, vp = self.kv_sep(Ld, xk, xv)
            vrow = getattr(self, "_vrow", 0)
        nq = self.hp.ncores(M, NKV, NG)
        qk, qc, qio, q = self.hp.build(y, W.QK_CLIP, Ld["qscale"], M, NKV, NG, key=v, cores=pool[:nq])
        jobs = [dict(x=kx, xp0=kp, E=E["k"], taps=Ld["kconv"], cache=m.K[v], pos=self.pos_pad, mode="l2", p=W.QK_CLIP, nh=NKV, win=0),
                dict(x=vx, xp0=vp, E=E["v"], taps=Ld["vconv"], cache=m.V[v], pos=self.pos_pad, mode="rms", p=W.EPS, nh=NKV, win=0,
                     xrow=vrow)]
        if os.environ.get("INK_VER_KVF", "0") == "1":   # bsfp4 S92: fused k / v conv + norm + cache rows + E (one program each)
            if not hasattr(self, "kvf"):
                from ink_kvncmf import KVNCMF
                self.kvf = KVNCMF(self.dev)
            fj = [dict(x=j["x"], xp0=j["xp0"], xrow=j.get("xrow", 0), taps=j["taps"], mode=j["mode"], p=j["p"], nh=j["nh"],
                       win=j.get("win", 0), streams=[(j["E"], self.cidx, j["cache"], j["pos"])]) for j in jobs]
            launch([(qk, qc, qio)] + self.kvf.build(fj, M, pool[nq:]))
            bp = self.bbm.pool
            self.bbm.pool = pool
            try:
                bparts, bias = self.bbm.build(*bargs, **bkw)
            finally:
                self.bbm.pool = bp
            launch(bparts)
            return q, bias
        parts, rs, pi = [(qk, qc, qio)], [], nq
        ncv = int(os.environ.get("INK_VER_CS_CONV", "24"))
        for j in jobs:
            k, c, ios, r = self.kvm.cm.build(j["x"], j["E"], self.cidx, j["taps"], M, out_dtype=BF16, x_page0=j["xp0"],
                                             cores=pool[pi:pi + ncv], x_row0=j.get("xrow", 0))
            pi += self.kvm.cm.ncores
            parts.append((k, c, ios))
            rs.append(r)
        early = os.environ.get("INK_VER_CSB1", "1") == "1"   # ink2 mk: the bias (depends on y only) in the first launch
        if early:
            bp = self.bbm.pool
            self.bbm.pool = pool[pi:]
            try:
                bparts, bias = self.bbm.build(*bargs, **bkw)
            finally:
                self.bbm.pool = bp
            launch(parts + bparts)
        else:
            launch(parts)
        parts, pi = [], 0
        for j, r in zip(jobs, rs):
            k, c, ios, n = self.kvm.norm_build(j["mode"], r, j["p"], M, j["nh"], j["cache"], j["pos"], j.get("win", 0), pool[pi:])
            pi += n
            parts.append((k, c, ios, self.kvm.sems8))
        if early:
            launch(parts)
            return q, bias
        bp = self.bbm.pool
        self.bbm.pool = pool[pi:]
        try:
            bparts, bias = self.bbm.build(*bargs, **bkw)
        finally:
            self.bbm.pool = bp
        launch(parts + bparts)
        return q, bias

    def _local_cs1(self, qk, qc, qio, q, jobs, nq, pool, bargs, bkw, M):
        """ink2 mk: q norm || k conv || v conv || k norm (waits for the k conv) || v norm (waits) || bias, ONE launch."""
        from ink_hnorm import launch
        ncv = int(os.environ.get("INK_VER_CS1_CONV", "16"))
        pi = nq
        convs = []
        for j in jobs:
            convs.append((j, pool[pi:pi + ncv]))
            pi += ncv
        # norm cores first (their count is known), then the convs signal them
        ents = M * j["nh"]
        ng = -(-ents // 4)
        ncores = [pool[pi:pi + ng], pool[pi + ng:pi + 2 * ng]]
        pi += 2 * ng
        parts = [(qk, qc, qio)]
        nparts, sems = [], []
        for ji, (j, cc_) in enumerate(convs):
            sid = 9 + ji
            k, c, ios, r = self.kvm.cm.build(j["x"], j["E"], self.cidx, j["taps"], M, out_dtype=BF16, x_page0=j["xp0"],
                                             cores=cc_, x_row0=j.get("xrow", 0), signal=(sid, ncores[ji]))
            nconv = self.kvm.cm.ncores
            parts.append((k, c, ios))
            kn, cn, ion, n = self.kvm.norm_build(j["mode"], r, j["p"], M, j["nh"], j["cache"], j["pos"], j.get("win", 0),
                                                ncores[ji], wait=(sid, nconv))
            nparts.append((kn, cn, ion, self.kvm._last_sems + self.kvm.sems8))
        bp = self.bbm.pool
        self.bbm.pool = pool[pi:]
        try:
            bparts, bias = self.bbm.build(*bargs, **bkw)
        finally:
            self.bbm.pool = bp
        launch(parts + nparts + bparts)
        return q, bias

    def kv_sep(self, Ld, xk, xv):
        """loop visits with separate xk / xv, as the decode's _kv_jobs: the prefetched [wk | wv] M=2 matmul (KV2PF:
        rows xk / xv -> here rows 0..M-1 / M..2M-1), else the dsk2 pair (KVPAIR), else lin."""
        m, M = self.m, self.M
        ks = getattr(self, "_kvshare", None)
        if ks is not None and ks[0] == id(xk) and ks[1] == id(xv) and m._pf.has(self._l, "kv2"):
            shared, bv = ks[2], ks[3]
            x2 = ttnn.reshape(shared, ttnn.Shape([1, 1, bv + M, W.H]), ttnn.Shape([1, 1, 32, W.H]))
            kv2 = m._pf.mm(x2, self._l, "kv2", BF16, exact_n=False)
            self._vrow = bv
            return kv2, kv2, 0, Ld["wk"].shape[-1] // 32
        if hasattr(m, "_pf") and m._pf.started and m._pf.has(self._l, "kv2"):
            # S73: the v rows must start at an even row (KVNCM reads M rows of a face from a 64-byte aligned offset): odd M
            # gets one filler row (a copy of xk row 0; its output is unused)
            parts = [xk, xv] if M % 2 == 0 else [xk, ttnn.slice(xk, (0, 0, 0, 0), (1, 1, 1, xk.shape[-1])), xv]
            kv2 = m._pf.mm(ttnn.concat(parts, dim=2), self._l, "kv2", BF16, exact_n=False)
            self._vrow = M + (M % 2)   # S72: KVNCM reads the v rows in place (no slices)
            return kv2, kv2, 0, Ld["wk"].shape[-1] // 32
        if T.KVPAIR and "wk_dsk" in Ld and hasattr(m, "_dskk"):
            from ink_dsk import dsk_pair
            N = Ld["wk_dsk"].shape[-1]
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, 2 * N]), BF16, TILE, self.dev, DRAM)
            dsk_pair(self.dev, [(self.dskm("k", m._dskk), xk, Ld["wk_dsk"], 0), (self.dskm("v", m._dskv), xv, Ld["wv_dsk"], N // 32)], out)
            return out, out, 0, N // 32
        return self.proj(xk, Ld, "wk"), self.proj(xv, Ld, "wv"), 0, 0

    def moe(self, v, l, xm, resid):
        m, d, M = self.m, self.d, self.M
        if os.environ.get("INK_VER_ABL", "") == "moe":   # timing ablation only (output wrong): no MoE, conv tail only
            return self.cm.step(xm, self.E[v]["mlp"], self.cidx, m.L[l]["mlpconv"], M, res=d.f32(resid), rnd=True, out_dtype=BF16, out_mc=DRAM)
        if os.environ.get("INK_VER_ABL", "") == "bf8" and not isinstance(m.EXP[l][0], BsW):   # ablation: no BF8 experts
            return self.cm.step(xm, self.E[v]["mlp"], self.cidx, m.L[l]["mlpconv"], M, res=d.f32(resid), rnd=True, out_dtype=BF16, out_mc=DRAM)
        Ld = m.L[l]
        E = self.E[v]
        xl = ttnn.to_memory_config(xm, L1)
        gu, dn = m.EXP[l]
        if isinstance(gu, BsW):
            ids, w = self.rx(xl, Ld["router"], Ld["rbias_d"], M)
            if os.environ.get("INK_VER_UDBG", "0") == "1" and self.trace is None and not getattr(self, "_capturing", False):
                u_ = len(set(ttnn.to_torch(ids).reshape(-1)[:8 * M].tolist()))
                self._ustat = getattr(self, "_ustat", []) + [u_]
            _, _, y = self.emv(xl, gu, dn, ids, M, w=w, y=ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, W.H]), BF16, TILE, self.dev, DRAM))
        elif self.e8m is not None and getattr(m, "_emm8n", None) is not None and id(gu) in m._emm8n.map:
            # S82: ink2's ExpertMM8XM (S68): the BF8 experts of M rows over the expert union + the per-token Comb8P
            ids, w = self.rx(xl, Ld["router"], Ld["rbias_d"], M)
            emm = m._emm8n
            y = self.e8m(xl, emm.map[id(gu)][1], emm.map[id(dn)][1], ids, w, M, gu.shape[-2], gu.shape[-1], dn.shape[-2], dn.shape[-1],
                         y=ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, W.H]), BF16, TILE, self.dev, DRAM))
        else:   # BF8 layers: the decode's one-token expert path per token
            rows = []
            for t in range(M):
                xt = ttnn.slice(xm, (0, 0, t, 0), (1, 1, t + 1, W.H))
                ids16, w1 = m._rtx(xt, Ld["router"], Ld["rbias_d"])
                m._want_tail = False
                rows.append(m._experts(l, xt, ids16, w1))
            y = ttnn.concat(rows, dim=2)
        return self.cm.step(y, E["mlp"], self.cidx, Ld["mlpconv"], M, res=d.f32(resid), rnd=True, out_dtype=BF16, out_mc=DRAM)

    def _share_a4_bf(self):
        """S71: ONE L1 shard tensor over the cores of all M ARes4M parts for the bf16 constants [ones, Pm, Sel] (the same
        data on every core; each part reads its own core's copy at the buffer address). L1 shard allocations take the same
        address range on every core, so M per-part shards cost M x 12 KB of the ~14 KB the decode leaves free below its
        prefetcher ring (S71 L1 report: they pushed the decode AttD's CBs into a clash at settle())."""
        from ink_crs import rect_crs
        parts = self.am.parts
        cores = [c for p in parts for c in p.cores]
        p0 = parts[0]
        sel = torch.zeros(4, 32, 32)
        for j in range(4):
            sel[j, 0, j] = 1.0
        b = torch.cat([torch.ones(32, 32), p0._pm_host, sel.reshape(128, 32)], 0)
        if hasattr(p0, "_bf"):   # ink2 S103: the part class's own bf16 constants (ARes4W: block-diagonal Pm / Sel for the pair layout)
            b = p0._bf()
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                               ttnn.ShardSpec(rect_crs(cores), [b.shape[0], 32], ttnn.ShardOrientation.ROW_MAJOR))
        t = ttnn.from_torch(b.reshape(1, 1, -1, 32).repeat(1, 1, len(cores), 1), dtype=BF16, layout=TILE, device=self.dev, memory_config=mc)
        for p in parts:
            p._bf_one = t
        self._a4_bf = t

    def settle(self):
        """once, after the first eager pass (all lazily allocated persistent buffers of the verify step exist): capture
        the decode trace again so its intermediates (L1 and DRAM) sit in memory that is free now (else every m.step
        replay overwrites the verify step's persistent buffers: inf rows in the S69 diagnosis); its DRAM intermediates
        are kept for good."""
        if self._settled:
            return
        self._settled = True
        m = self.m
        if getattr(m, "trace", None) is not None and os.environ.get("INK_VER_KEEPM", "1") == "1":
            try:
                with keep_allocs(self._trace_keep):
                    m.recapture()
            except RuntimeError:
                if os.environ.get("INK_VER_L1DBG", "0") == "1":
                    try:
                        self.l1_report()
                    except Exception as e_:  # noqa: BLE001
                        print(f"L1DBG report failed: {e_!r}", flush=True)
                raise

    def l1_report(self):
        """debug: the live L1 tensors (address, bytes per bank, the attribute path that holds them)."""
        import gc
        names = {}

        def walk(obj, path, depth):
            if depth > 4:
                return
            items = obj.items() if isinstance(obj, dict) else (enumerate(obj) if isinstance(obj, (list, tuple)) else
                                                                 (vars(obj).items() if hasattr(obj, "__dict__") else []))
            for k, x in items:
                if isinstance(x, ttnn.Tensor):
                    names.setdefault(id(x), (f"{path}.{k}", x))
                elif isinstance(x, (dict, list, tuple)) or (hasattr(x, "__dict__") and type(x).__module__.startswith("ink")):
                    walk(x, f"{path}.{k}", depth + 1)
        walk(self, "vt", 0)
        walk(self.m, "m", 0)
        rows, nt, nerr = [], 0, 0
        print(f"L1DBG named tensors {len(names)}", flush=True)
        for nm_, o in names.values():
            nt += 1
            try:
                if isinstance(o, ttnn.Tensor) and o.storage_type() == ttnn.StorageType.DEVICE and                         o.memory_config().buffer_type == ttnn.BufferType.L1 and o.is_allocated():
                    rows.append((o.buffer_address(), o.volume() * o.element_size(), str(o.memory_config().memory_layout),
                                 nm_, tuple(o.shape)))
            except Exception as e_:  # noqa: BLE001
                nerr += 1
                if nerr < 3:
                    print(f"L1DBG err {e_!r}", flush=True)
        print(f"L1DBG tensors seen {nt}, L1 {len(rows)}", flush=True)
        for r in sorted(rows)[:60]:
            print(f"L1DBG addr {r[0]} bytes {r[1]} {r[2]} {r[3]} shape {r[4]}", flush=True)

    # ---------------------------------------------------------------- trace
    def warm(self):
        """the first eager pass (compiles every program); on an L1 clash (ExpertMMV's buffers next to the decode's
        resident L1) retry with smaller ExpertMMV buffers. State: the caller reseeds after the warm-up."""
        while True:
            try:
                return self.forward()
            except RuntimeError as e:
                pf = getattr(self.m, "_pf", None)
                if "clash" not in str(e) or not self._emv_fallback or (pf is not None and pf.started):
                    raise   # with the prefetcher running a half-consumed request cannot be retried (set INK_VER_EMMV_RB / _PMAX)
                rb, pm = self._emv_fallback.pop(0)
                if (rb, pm) >= (self.emv.RB, self.emv.PMAXB):
                    continue
                print(f"VerifyTT: L1 clash at M={self.M}, ExpertMMV RB {self.emv.RB} PMAX {self.emv.PMAXB} -> RB {rb} PMAX {pm}", flush=True)
                self.emv.RB, self.emv.PMAXB = rb, pm
                ttnn.synchronize_device(self.dev)
                self.seed()

    def capture(self):
        self.warm()
        ttnn.synchronize_device(self.dev)
        self.settle()
        self.trace = ttnn.begin_trace_capture(self.dev, cq_id=0)
        try:
            with keep_allocs(self._trace_keep):
                self._capturing = True
                self.trace_out = self.forward()
                self._capturing = False
            self.trace_taps = list(self.taps_dev)
        finally:
            ttnn.end_trace_capture(self.dev, self.trace, cq_id=0)
        ttnn.synchronize_device(self.dev)

    def run(self, tokens, pos, c, record=None, pprev=None):
        """one verify pass -> argmax token per row (host list of M)."""
        self.set_inputs(tokens, pos, c, pprev)
        if record is not None:
            lg = self.forward(record)
            self.settle()
        elif self.trace is not None:
            ttnn.execute_trace(self.dev, self.trace, cq_id=0, blocking=True)
            lg = self.trace_out
        else:
            lg = self.forward()
            self.settle()
        toks = self.tokens(lg)
        return toks, self.logits_host(lg)

    def tokens(self, lg):
        """greedy token per row: the LMHead's fused argmax page (the decode's tie rule), else the host argmax."""
        if hasattr(self.m, "_lmh") and os.environ.get("INK_VER_LMH", "1") == "1":
            return [int(x) for x in ttnn.to_torch(self.am_page).reshape(self.M, 16)[:, 1].tolist()]
        return self.logits_host(lg).argmax(-1).tolist()

    def logits_host(self, lg):
        t = ttnn.to_torch(lg).float()
        return t.reshape(-1, t.shape[-1])[:self.M, :W.VOCAB]

    # ---------------------------------------------------------------- spec_gate protocol (ink2 S54)
    def reset(self):
        """after a new prefill: the conv row buffers from the decode histories again, no pending commit."""
        self.seed()
        self.c_prev = self.p_prev = None

    def verify(self, toks):
        """the M rows at positions m.pos .. m.pos+M-1 -> (greedy token per row, taps [4, M, H] torch bf16)."""
        m, M = self.m, self.M
        assert len(toks) == M
        if self.E is None:
            self.seed()
        p0, c = m.pos, self.c_prev or 0
        self.set_inputs(toks, p0, c, self.p_prev)
        if self.trace is None and os.environ.get("INK_VER_TRACE", "1") == "1":
            assert c == 0, "capture right after reset()"
            self.warm()             # warm-up (programs compiled); writes the same rows the real pass writes
            ttnn.synchronize_device(self.dev)
            self.settle()
            self.seed()
            ttnn.synchronize_device(self.dev)
            self.trace = ttnn.begin_trace_capture(self.dev, cq_id=0)
            try:
                with keep_allocs(self._trace_keep):
                    self._capturing = True
                    self.trace_out = self.forward()
                    self._capturing = False
                self.trace_taps = list(self.taps_dev)
            finally:
                ttnn.end_trace_capture(self.dev, self.trace, cq_id=0)
            self.seed()
        if self.trace is not None:
            ttnn.execute_trace(self.dev, self.trace, cq_id=0, blocking=True)
            lg, taps = self.trace_out, self.trace_taps
        else:
            lg = self.forward()
            taps = self.taps_dev
            self.settle()
        self.last_lg = lg
        out = self.tokens(lg)
        tt = torch.stack([ttnn.to_torch(t).reshape(-1, W.H)[:M] for t in taps], 0).bfloat16()
        self.p_prev = p0
        return out, tt

    def commit(self, c):
        """c of the M rows accepted (1 <= c <= M): the decode position advances by c; applied by the next verify."""
        assert 1 <= c <= self.M
        self.c_prev = c
        self.m.pos = self.p_prev + c
