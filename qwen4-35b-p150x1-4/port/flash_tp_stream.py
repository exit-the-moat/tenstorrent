# flash1: fixed-order expert streaming for TP/EP prefill (chunks >= 2k), after Strata's prefill streaming.
# Per layer and card, every expert that is not resident on its owner card is streamed in a fixed order into a
# ring (one per card, R slots = 256 - S), independent of the routing, so the upload for layer L+1 runs on command
# queue 1 while layer L's experts compute on queue 0. No swaps, the decode cache is untouched.
#   CQ1: wait(copy L done) -> write staging (L+1) -> record W(L+1)
#   CQ0: ... wait(W(L)) -> page copy staging -> ring -> record copy(L) -> expert rounds of layer L (pool + ring)
# Host bytes per layer are prebuilt (int32 rows of 576 B = one bfp4 page) and cached until the layer's non-resident
# set changes (decode swaps).
import os, time, threading
from types import SimpleNamespace
import numpy as np
import torch
import ttnn
from flash_cfg import NL, PLE_LAYERS

from flash_card import E, H, I, K, ckc
from flash_stage import GU_PAGES, DN_PAGES, PageCopy
from flash_tp import ND
import flash_tp_prefill as tpp
import mmcfg

PB = 576
ZC = os.environ.get("FLASH_RING_ZC", "1") == "1"
_NCQ = os.environ.get("FLASH_NCQ", "2" if os.environ.get("FLASH_SWAP_CQ1", "1") == "1" else "1")   # as MeshCtx
RING_CQ = int(os.environ.get("FLASH_RING_CQ", "1" if _NCQ == "2" else "0"))   # ring stream on CQ1 when the mesh has 2 CQs


class StreamRing:
    def __init__(self, model, ncores=64):
        self.m = mdl = model
        self.mc = mc = model.mc
        S = max(p.S for p in mdl.pools if p is not None)
        # 256 - S non-resident experts per card, plus a margin: decode's slot swaps can leave a layer with an expert in
        # two slots (seen in the GSM 60 gate: 100 non-resident with S = 156)
        self.R = R = E // ND - S + int(os.environ.get("FLASH_RING_MARGIN", "16"))
        assert R > 0
        m = mc.mesh
        self.gu = ttnn.empty([1, R, H, 2 * I], dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.dn = ttnn.empty([1, R, I, H], dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        # staging = the usual non-resident count (256 - S); the margin is ring capacity only (written in a 2nd part if a
        # layer ever has more non-resident experts), so a normal layer streams 256 - S experts, not R
        self.Rb = Rb = (E // ND - S) if (RING_CQ == 0 and os.environ.get("FLASH_RING_EXACT", "1") == "1") else R
        z = lambda n: mc.dev_parts([torch.zeros(1, 1, n, 144, dtype=torch.int32)] * ND, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        self.sg, self.sd = z(Rb * GU_PAGES), z(Rb * DN_PAGES)
        self.sparsity = mc.rep(torch.ones(1, 1, 1, R, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT)
        self.pc = PageCopy(m, n_cores=ncores)
        self.host = {}           # L -> (key, host gu, host dn, lists per card, pos)
        self.pos_of = {}
        self.fut = {}
        self.recent = []
        self.keep_all = os.environ.get("FLASH_RING_KEEP", "ahead") == "all"   # "all": prebuilt for every layer
        self.lock = threading.Lock()
        self.ev_w = None; self.ev_c = None
        self.cur = None           # layer whose bytes are in the staging (written or being written)
        self.ring_layer = None
        self.gb = 0.0; self.t_write = 0.0; self.t_build = 0.0; self.t_wait = 0.0
        self.pool_ns = SimpleNamespace(gu=self.gu, dn=self.dn, sparsity=self.sparsity, S=R)

    def lists(self, L):
        p = self.m.pools[L]
        out = []
        for c in range(ND):
            own = np.arange(c, E, ND)
            out.append(own[p.slot_of[c, own] < 0])
        return out

    def build(self, L):
        """Host tensors (int32 [1,1,R*pages,144] per card, zero padded) for layer L's non-resident experts."""
        ls = self.lists(L)
        key = tuple(tuple(x.tolist()) for x in ls)
        with self.lock:
            h = self.host.get(L)
            if h is not None and h[0] == key:
                return h
        t0 = time.time()
        gu, dn = self.m.experts.maps[L]
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gt, dt = torch.from_numpy(gu), torch.from_numpy(dn)                      # mmap views, no copy
        Rb = self.Rb
        n = max(len(x) for x in ls)
        assert n <= self.R, (n, self.R)
        parts = []
        GB, DB = GU_PAGES * PB, DN_PAGES * PB
        for p0 in range(0, max(n, 1), Rb):
            if ZC and gt.shape[1] == GB and dt.shape[1] == DB:
                # index_select straight into one two-card buffer (the host_parts layout); from_torch borrows it, so
                # ag/ad stay in the entry until it is evicted
                ag = torch.empty((ND, Rb, GB), dtype=torch.uint8); ad = torch.empty((ND, Rb, DB), dtype=torch.uint8)
                for c, x in enumerate(ls):
                    xs = x[p0:p0 + Rb]
                    if len(xs):
                        ix = torch.from_numpy(np.asarray(xs, np.int64))
                        torch.index_select(gt, 0, ix, out=ag[c, :len(xs)]); torch.index_select(dt, 0, ix, out=ad[c, :len(xs)])
                    ag[c, len(xs):] = 0; ad[c, len(xs):] = 0
                mm = ttnn.ShardTensorToMesh(self.mc.mesh, dim=0)
                hgp = ttnn.from_torch(ag.view(torch.int32).view(ND, 1, Rb * GU_PAGES, 144), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mm)
                hdp = ttnn.from_torch(ad.view(torch.int32).view(ND, 1, Rb * DN_PAGES, 144), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mm)
                parts.append((p0, min(Rb, n - p0) if n else 0, hgp, hdp, ag, ad))
                continue
            pg, pd = [], []
            for x in ls:
                # torch index_select (releases the GIL, so the background build overlaps the card work)
                xs = x[p0:p0 + Rb]
                a = torch.zeros((Rb, GU_PAGES * PB), dtype=torch.uint8); b = torch.zeros((Rb, DN_PAGES * PB), dtype=torch.uint8)
                if len(xs):
                    ix = torch.from_numpy(np.asarray(xs, np.int64))
                    a[: len(xs)] = gt.index_select(0, ix)[:, : GU_PAGES * PB]; b[: len(xs)] = dt.index_select(0, ix)[:, : DN_PAGES * PB]
                pg.append(a.view(torch.int32).view(1, 1, Rb * GU_PAGES, 144))
                pd.append(b.view(torch.int32).view(1, 1, Rb * DN_PAGES, 144))
            parts.append((p0, min(Rb, n - p0) if n else 0, self.mc.host_parts(pg, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
                          self.mc.host_parts(pd, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)))
        hg, hd = parts[0][2], parts[0][3]
        pos = np.full((ND, E), -1, np.int64)
        for c, x in enumerate(ls):
            pos[c, x] = np.arange(len(x))
        h = (key, hg, hd, ls, pos, parts)
        with self.lock:
            self.host[L] = h
            self.pos_of[L] = pos
        self.t_build += time.time() - t0
        return h

    def prefetch(self, L):
        """Build layer L's host bytes in the background (only a few layers are kept in RAM: FLASH_RING_KEEP)."""
        if L is None or self.keep_all:
            return
        from concurrent.futures import ThreadPoolExecutor
        if not hasattr(self, "_ex"):
            self._ex = ThreadPoolExecutor(int(os.environ.get("FLASH_RING_THREADS", "3")))
        # look AHEAD pool layers ahead (wrapping to the next chunk's first layers)
        lays = [j for j in range(NL) if self.m.pools[j] is not None]
        i = lays.index(L)
        for j in [lays[(i + d) % len(lays)] for d in range(int(os.environ.get("FLASH_RING_AHEAD", "6")))]:
            if j not in self.fut and j not in self.host:
                self.fut[j] = self._ex.submit(self.build, j)

    def _evict(self, keep):
        if self.keep_all:
            return
        with self.lock:
            gone = [self.host.pop(k) for k in [k for k in self.host if k not in keep]]
        if gone and hasattr(self, "_ex"):
            self._ex.submit(gone.clear)        # free the 0.5 GB host buffers off the launching thread

    def prebuild(self, threads=4):
        """Build all layers' host tensors in background threads (numpy fancy indexing releases the GIL)."""
        from concurrent.futures import ThreadPoolExecutor
        if not self.keep_all:
            return []
        ex = ThreadPoolExecutor(threads)
        return [ex.submit(self.build, L) for L in range(NL) if self.m.pools[L] is not None]

    def write(self, L):
        """CQ1: staging <- layer L's bytes (after the previous page copy has consumed the staging)."""
        mesh = self.mc.mesh
        f = self.fut.pop(L, None)
        tw = time.time()
        h = f.result() if f is not None else self.build(L)
        ls = self.lists(L)
        if h[0] != tuple(tuple(x.tolist()) for x in ls):
            # built before decode moved experts between pool and ring (prefetch from the previous prefill call):
            # the bytes and positions are for an old resident set, rebuild for the current one
            self.n_stale = getattr(self, "n_stale", 0) + 1
            h = self.build(L)
        self.t_wait += time.time() - tw
        t0 = time.time()
        if RING_CQ == 1:
            ev_c = self.ev_c

            def push():
                if ev_c is not None:
                    ttnn.wait_for_event(1, ev_c)
                ttnn.copy_host_to_device_tensor(h[1], self.sg, cq_id=1)
                ttnn.copy_host_to_device_tensor(h[2], self.sd, cq_id=1)
                self.ev_w = ttnn.record_event(mesh, 1)
            if os.environ.get("FLASH_RING_THREAD", "1") == "1":
                # issue the CQ1 transfer from a helper thread so the launching thread keeps dispatching CQ0 work
                from concurrent.futures import ThreadPoolExecutor
                if not hasattr(self, "_wex"):
                    self._wex = ThreadPoolExecutor(1)
                self._wf = self._wex.submit(push)
            else:
                push()
        else:   # one command queue: in order with the compute (after layer L-1's expert ops), so stage + copy now
            for p0, cnt, hg, hd, *_keep in h[5]:
                ttnn.copy_host_to_device_tensor(hg, self.sg)
                ttnn.copy_host_to_device_tensor(hd, self.sd)
                if cnt:
                    self.pc(self.sg, self.gu, cnt * GU_PAGES, p0 * GU_PAGES)
                    self.pc(self.sd, self.dn, cnt * DN_PAGES, p0 * DN_PAGES)
            self.gb_parts = len(h[5])
        self.recent = (self.recent + [L])[-2:]        # the last two written stay alive until their copies are done
        self._evict(set(self.recent) | set(self.fut))
        self.cur = L
        self.cur_pos = h[4]                            # positions of the bytes just written (not a later rebuild)
        self.t_write += time.time() - t0
        self.gb += 2 * self.Rb * getattr(self, "gb_parts", 1) * (GU_PAGES + DN_PAGES) * PB / 1e9

    def to_ring(self, L):
        """CQ0: wait for layer L's staging, copy it into the ring. Returns the expert -> ring slot maps."""
        assert self.cur == L, (self.cur, L)
        mesh = self.mc.mesh
        if RING_CQ == 1:
            if getattr(self, "_wf", None) is not None:
                tw = time.time(); self._wf.result(); self._wf = None; self.t_wait += time.time() - tw
            ttnn.wait_for_event(0, self.ev_w)
            self.pc(self.sg, self.gu, self.R * GU_PAGES, 0)
            self.pc(self.sd, self.dn, self.R * DN_PAGES, 0)
        if RING_CQ == 1:
            self.ev_c = ttnn.record_event(mesh, 0)
        self.ring_layer = L
        return self.cur_pos


class TPPrefillS(tpp.TPPrefill):
    """TPPrefill with streamed experts for chunks >= FLASH_STREAM_MIN (default 2048)."""

    def __init__(self, model):
        super().__init__(model)
        self.ring = StreamRing(model)
        self.stream_min = int(os.environ.get("FLASH_STREAM_MIN", "2048"))
        self.stats.update(streamed_gb=0.0)

    def _next_layer(self, L):
        for j in range(L + 1, NL):
            if self.m.pools[j] is not None:
                return j
        return None

    def prefill(self, s, start, ids, valid):
        C = len(ids)
        self._streaming = C >= self.stream_min
        if self._streaming:
            first = self._next_layer(-1)
            if first is not None and self.ring.cur != first:
                self.ring.write(first)
            self.ring.prefetch(self._next_layer(first) if first is not None else None)
        out = super().prefill(s, start, ids, valid)
        self.stats["streamed_gb"] = round(self.ring.gb, 2)
        return out

    def _experts(self, L, xm, valid, C):
        if not getattr(self, "_streaming", False) or self.m.pools[L] is None:
            return super()._experts(L, xm, valid, C)
        mdl, mc = self.m, self.mc
        t0 = time.time()
        lg = mc.host0(ttnn.to_layout(mmcfg.mm(xm, mdl.layers[L]["router"], compute_kernel_config=ckc(), dtype=ttnn.float32),
                                     ttnn.ROW_MAJOR_LAYOUT)).float().reshape(C, E)[:valid]
        w, idx = torch.topk(torch.softmax(lg, -1), K, dim=-1)
        w = (w / w.sum(-1, keepdim=True)).numpy(); idx = idx.numpy()
        np.add.at(mdl.experts.stats[L], idx.reshape(-1), 1)
        self._t("route", t0)
        t0 = time.time()
        pool = mdl.pools[L]
        rpos = self.ring.to_ring(L)
        nxt = self._next_layer(L)
        t_all = np.repeat(np.arange(valid), K); e_all = idx.reshape(-1).astype(np.int64); w_all = w.reshape(-1).astype(np.float32)
        own = e_all % ND
        res = pool.slot_of[own, e_all] >= 0
        mdl.hits[L] += (int(res.sum()), int((~res).sum()))
        x_rm = ttnn.to_layout(ttnn.reshape(xm, (C, H)), ttnn.ROW_MAJOR_LAYOUT)
        out = None
        empty = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32))
        def run(sel, slot_fn, P):
            A = min(tpp.A_GROUP, P.S)
            nonlocal out
            per_card = []
            for c in range(ND):
                m_ = sel & (own == c)
                t_, e_, w_ = t_all[m_], e_all[m_], w_all[m_]
                s_ = slot_fn(c, e_)
                us = np.unique(s_)
                per_card.append([(t_[np.isin(s_, us[g0:g0 + A])], s_[np.isin(s_, us[g0:g0 + A])], w_[np.isin(s_, us[g0:g0 + A])])
                                 for g0 in range(0, len(us), A)])
            for r in range(max([len(g) for g in per_card] + [0])):
                part = self._round(x_rm, P, [g[r] if r < len(g) else empty for g in per_card], C)
                out = part if out is None else ttnn.add(out, part)

        run(res, lambda c, e_: pool.slot_of[c, e_], pool)
        run(~res, lambda c, e_: rpos[c, e_], self.ring.pool_ns)
        self._t("experts", t0)
        # upload the next layer's non-resident experts on CQ1 while these rounds run on the cards
        t0 = time.time()
        if nxt is not None:
            self.ring.write(nxt)
        self._t("stream_write", t0)
        return out
