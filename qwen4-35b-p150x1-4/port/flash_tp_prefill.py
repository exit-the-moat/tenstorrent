# flash1: chunked prefill for the TP/EP model (eager). Same layer structure as decode, with C rows:
# GDN chunk kernel per card (head shard, in-place state), QSA prefill per card (its KV head; indexer and selection
# replicated), grouped routed experts per card in lockstep (both cards run each group round with common shapes;
# a card without work in a round runs a zero-weight dummy), experts missing on their owner swapped into slots first.
import time
import numpy as np
import torch
import ttnn
from flash_cfg import PLE_LAYERS, kblock

import mmcfg
from flash_card import E, H, HC, I, K, ckc
from flash_long import gr_rows, inject_rows
from flash_tp import ND

TILE = 32
import os
OVERLAP_ON = os.environ.get("PFL_OVERLAP", "0") == "1"   # see flash_tp_moe2.BlockMoE
M_BUCKETS = tuple(m for m in (32, 64, 96, 128, 192, 256, 384, 512) if m <= int(os.environ.get("FLASH_MMAX", "256")))
A_GROUP = int(os.environ.get("FLASH_AGROUP", "64"))


def _cfg(m, n, bw):
    from models.demos.blackhole.qwen36.tt.moe.decode import _build_sparse_matmul_config
    return _build_sparse_matmul_config(m, n, in0_block_w=bw)


class TPPrefill:
    def __init__(self, model):
        self.m = model
        self.mc = model.mc
        self.zero_row = self.mc.rep(torch.zeros(1, 1, TILE, H, dtype=torch.bfloat16))
        self.tm = {}
        self.stats = dict(rounds=0, swaps=0)
        # shared QSA constants for this chunk size, before any decode trace exists (see QSAAttention._shared)
        from flash_qsa import QSAAttention
        qsa = [lay["mix"] for lay in model.layers if lay["type"] != "linear_attention"]
        if qsa:
            qsa[0].prewarm(model.chunk_rows)
            if os.environ.get("PFL_QSA_SPLIT", "0") == "1" and model.chunk_rows > 2048:
                qsa[0].prewarm(2048)
            QSAAttention._frozen = True

    def start_prefetch(self, s, toks, C):
        """Fetch the n-gram rows of a whole prompt in a background thread (random 320-byte rows of the 102 GB table
        on the NVMe), chunk by chunk, so the PLE reads overlap the card work. prefill() takes them in order."""
        import queue, threading
        q = queue.Queue(maxsize=8)
        ple = self.m.ples[s]

        def work():
            for st in range(0, len(toks), C):
                ch = toks[st:st + C]
                q.put(ple.embed_rows_batch(ch))
            q.put(None)
        self.pref = (s, q)
        threading.Thread(target=work, daemon=True).start()

    def arm_tail_taps(self, n_tail=384):
        """Arm tail-row target hidden tap capture at DFlash2 tap layers (20,24,28,32,36) on the next prefill() call."""
        self.release_prefill_taps()
        self._capture_taps_n = int(n_tail)

    def release_prefill_taps(self):
        taps = getattr(self, "_prefill_taps", None)
        if taps:
            for t in taps.values():
                if t is not None:
                    ttnn.deallocate(t)
            taps.clear()
        self._capture_taps_n = 0
        self._prefill_taps_meta = None

    def take_prefill_taps(self):
        taps = getattr(self, "_prefill_taps", {})
        meta = getattr(self, "_prefill_taps_meta", None)
        self._capture_taps_n = 0
        if meta is None or len(taps) != 5:
            return None, 0, None
        r0, r1, valid, k = meta
        out = [taps.pop(L) for L in (20, 24, 28, 32, 36)]
        self._prefill_taps_meta = None
        return out, (r1 - r0 if (valid % 32 == 0 and k % 32 == 0) else k), meta

    def _t(self, k, t0):
        self.tm[k] = self.tm.get(k, 0.0) + time.time() - t0

    # ---------- grouped experts, both cards in lockstep ----------
    def _round(self, x_rm, pool, groups, C):
        """groups[c] = (t, slot, w) arrays for card c (may be empty) -> per-card partial [1,1,C,H]."""
        mc = self.mc
        A = min(A_GROUP if any(len(np.unique(g[1])) > 32 for g in groups) else 32, getattr(pool, "S", A_GROUP))
        plans = []
        need = 1
        for t_, s_, w_ in groups:
            slots = np.unique(s_) if len(s_) else np.array([0])
            c = np.searchsorted(slots, s_).astype(np.int64) if len(s_) else np.zeros(0, np.int64)
            counts = np.bincount(c, minlength=A) if len(c) else np.zeros(A, np.int64)
            need = max(need, int(counts.max()) if len(c) else 1)
            plans.append((t_, s_, w_, slots, c, counts))
        M = next((m for m in M_BUCKETS if m >= need), None)
        if M is None:                                              # split every card's pairs in halves
            halves = [[(g[0][:len(g[0]) // 2], g[1][:len(g[1]) // 2], g[2][:len(g[2]) // 2]),
                       (g[0][len(g[0]) // 2:], g[1][len(g[1]) // 2:], g[2][len(g[2]) // 2:])] for g in groups]
            a = self._round(x_rm, pool, [h[0] for h in halves], C)
            b = self._round(x_rm, pool, [h[1] for h in halves], C)
            return ttnn.add(a, b)
        gathers, idss, wslots, backs, kmax = [], [], [], [], 1
        dests = []
        for t_, s_, w_, slots, c, counts in plans:
            if len(c):
                order = np.argsort(c, kind="stable")
                starts = np.cumsum(counts) - counts
                within = np.empty_like(c); within[order] = np.arange(len(c)) - starts[c[order]]
                dest = c * M + within
                kmax = max(kmax, int(np.bincount(t_, minlength=C).max()))
            else:
                dest = np.zeros(0, np.int64)
            dests.append(dest)
            g = np.zeros(A * M, np.int64); g[dest] = t_
            ids = np.full(A, int(slots[0]), np.int64); ids[: len(slots)] = slots
            ws = np.zeros(A * M, np.float32); ws[dest] = w_
            gathers.append(g); idss.append(ids); wslots.append(ws)
        for (t_, s_, w_, slots, c, counts), dest in zip(plans, dests):
            back = np.full((C, kmax), A * M, np.int64)
            if len(t_):
                o = np.argsort(t_, kind="stable"); ts = t_[o]
                first = np.searchsorted(ts, ts, side="left")
                back[ts, np.arange(len(ts)) - first] = dest[o]
            backs.append(back)
        gi = mc.dev_parts([torch.from_numpy(g.astype(np.int32)).view(1, -1) for g in gathers], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        xg = ttnn.reshape(ttnn.embedding(gi, x_rm, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16), (1, A, M, H))
        ex = mc.dev_parts([torch.from_numpy(i.astype(np.int32)).view(1, A) for i in idss], ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
        sp = pool.sparsity
        ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False)
        ug = ttnn.sparse_matmul(xg, pool.gu, sparsity=sp, indices=ex, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                output_tile=ttnn.Tile([32, 32]), program_config=_cfg(M, 2 * I, kblock(H, 16)), compute_kernel_config=ck,
                                is_input_a_sparse=True, dtype=ttnn.bfloat16)
        ug = ttnn.reshape(ug, (1, A, M, 2 * I))
        act = ttnn.multiply(ttnn.silu(ttnn.slice(ug, [0, 0, 0, 0], [1, A, M, I])), ttnn.slice(ug, [0, 0, 0, I], [1, A, M, 2 * I]))
        sw = mc.dev_parts([torch.from_numpy(w).view(1, A, M, 1).to(torch.bfloat16) for w in wslots], ttnn.bfloat16, ttnn.TILE_LAYOUT)
        act = ttnn.multiply(act, sw)
        dn = ttnn.sparse_matmul(act, pool.dn, sparsity=sp, indices=ex, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                output_tile=ttnn.Tile([32, 32]), program_config=_cfg(M, H, kblock(I, 10)), compute_kernel_config=ck,
                                is_input_a_sparse=True, dtype=ttnn.bfloat16)
        table = ttnn.to_layout(ttnn.reshape(ttnn.concat([ttnn.reshape(dn, (1, 1, A * M, H)), self.zero_row], dim=2), (A * M + TILE, H)),
                               ttnn.ROW_MAJOR_LAYOUT)
        self.stats["rounds"] += 1
        if C < 2048:
            bi = mc.dev_parts([torch.from_numpy(b.astype(np.int32)).view(1, -1) for b in backs], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            per = ttnn.embedding(bi, table, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
            return ttnn.reshape(ttnn.sum(ttnn.reshape(per, (1, C, kmax, H)), dim=2), (1, 1, C, H))
        # big chunks: ttnn.sum over the kmax dim pads it to a tile (32/kmax x the gathered size in scratch, 671 MB at
        # 4k rows); gather rank by rank ([kmax, C] order) and add
        bi = mc.dev_parts([torch.from_numpy(np.ascontiguousarray(b.T).astype(np.int32)).view(1, -1) for b in backs],
                          ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        out = None
        for r in range(kmax):
            per = ttnn.embedding(ttnn.slice(bi, [0, r * C], [1, (r + 1) * C]), table, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
            per = ttnn.reshape(per, (1, 1, C, H))
            out = per if out is None else ttnn.add(out, per)
        return out

    def _experts(self, L, xm, valid, C):
        mdl, mc = self.m, self.mc
        if mdl.experts is None:                           # dense model: the MLP is the "shared" part
            return None
        t0 = time.time()
        fr = getattr(self, "_frozen", {}).get(L) if getattr(self, "_frozen", None) else None
        lg = None
        if fr is not None:                             # PF_FROZEN diagnostic: routing supplied by another path
            idx = np.asarray(fr["idx"], np.int64).reshape(valid, K)
            w = np.asarray(fr["w"], np.float32).reshape(valid, K)
        else:
            lg = mc.host0(ttnn.to_layout(mmcfg.mm(xm, mdl.layers[L]["router"], compute_kernel_config=ckc(), dtype=ttnn.float32),
                                         ttnn.ROW_MAJOR_LAYOUT)).float().reshape(C, E)[:valid]
            w, idx = torch.topk(torch.softmax(lg, -1), K, dim=-1)
            w = (w / w.sum(-1, keepdim=True)).numpy(); idx = idx.numpy()
        if getattr(self, "route_dump", None) is not None:   # PF_ROUTE_DUMP diagnostic
            self.route_dump[L] = dict(lg=None if lg is None else lg.cpu().numpy(), idx=idx.copy(), w=w.copy())
        if lg is not None and getattr(self, "rt_audit_layers", None) and L in self.rt_audit_layers:
            # PF route audit: same xm rows, router logits with the decode shape ([1,1,1,H], same mmcfg.mm dtype)
            rows = []
            for i in range(valid):
                xi = ttnn.slice(xm, [0, 0, i, 0], [1, 1, i + 1, H])
                rows.append(mc.host0(ttnn.to_layout(mmcfg.mm(xi, mdl.layers[L]["router"], compute_kernel_config=ckc(),
                                                            dtype=ttnn.float32), ttnn.ROW_MAJOR_LAYOUT)).float().reshape(-1))
            if not hasattr(self, "rt_audit"):
                self.rt_audit = {}
            self.rt_audit[L] = dict(big=lg.cpu().numpy(), per_row=torch.stack(rows).numpy())
        np.add.at(mdl.experts.stats[L], idx.reshape(-1), 1)
        self._t("route", t0)
        pool = mdl.pools[L]
        t0 = time.time()
        t_all = np.repeat(np.arange(valid), K); e_all = idx.reshape(-1).astype(np.int64); w_all = w.reshape(-1).astype(np.float32)
        own = e_all % ND
        res = pool.slot_of[own, e_all] >= 0
        mdl.hits[L] += (int(res.sum()), int((~res).sum()))
        x_rm = ttnn.to_layout(ttnn.reshape(xm, (C, H)), ttnn.ROW_MAJOR_LAYOUT)
        out = None

        def run(sel):
            nonlocal out
            per_card = []
            for c in range(ND):
                m_ = sel & (own == c)
                t_, e_, w_ = t_all[m_], e_all[m_], w_all[m_]
                s_ = pool.slot_of[c, e_]
                us = np.unique(s_)
                gl = []
                for g0 in range(0, len(us), A_GROUP):
                    mm = np.isin(s_, us[g0:g0 + A_GROUP])
                    gl.append((t_[mm], s_[mm], w_[mm]))
                per_card.append(gl)
            empty = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32))
            for r in range(max(len(g) for g in per_card)):
                part = self._round(x_rm, pool, [g[r] if r < len(g) else empty for g in per_card], C)
                out = part if out is None else ttnn.add(out, part)

        run(res)
        # experts missing on their owner: swap them into slots (in batches over slots of experts this chunk does not
        # need or has finished), card by card, then compute them
        used = set(np.unique(e_all).tolist())
        for c in range(ND):
            miss = np.unique(e_all[(~res) & (own == c)])
            if not len(miss):
                continue
            sc = mdl.score[L]
            victims = sorted(range(pool.S), key=lambda s: (int(pool.expert_at[c, s]) in used, sc[pool.expert_at[c, s]]))
            B = min(len(victims), 128)
            for b0 in range(0, len(miss), B):
                batch = miss[b0:b0 + B]
                for e, s in zip(batch, victims[:len(batch)]):
                    pool.promote(c, int(s), int(e)); self.stats["swaps"] += 1
                run(np.isin(e_all, batch) & (own == c))
        self._t("experts", t0)
        return out

    def _gdn(self, mix, x, C, valid):
        """GDN chunk kernel in sub-chunks of FLASH_GDN_SUB rows (the kernel's triangular solve runs out of L1 at 8k
        rows); the recurrent + conv state carries over in place, as between prompt chunks."""
        G = int(os.environ.get("FLASH_GDN_SUB", "2048"))   # 2048: leaves L1 room for decode traces kept alive
        ip = next((lay["gq"].ipds for lay in self.m.layers if lay.get("mix") is mix and "gq" in lay
                   and getattr(lay["gq"], "ipds", None) is not None), None)
        if ip is not None and ip.freed:                     # FLASH_INPROJ_DS: separate qkv / z weights for this call
            ip.materialize()
            try:
                return self._gdn_body(mix, x, C, valid, G)
            finally:
                ip.release()
        return self._gdn_body(mix, x, C, valid, G)

    def _gdn_body(self, mix, x, C, valid, G):
        gp = getattr(mix, "_gdn_pf", None)
        gmax = max(G, int(os.environ.get("PFL_GDN_MAXC", "4096"))) if gp is not None else G
        if C <= gmax:
            if gp is not None and C >= 128 and C % 32 == 0:
                return gp(x, valid_len=valid)
            return ttnn.reshape(mix.forward(ttnn.reshape(x, (1, C, H)), mode="chunk", valid_len=valid), (1, 1, C, H))
        outs = []
        for st in range(0, C, gmax):
            g_len = min(gmax, C - st)
            v = min(max(valid - st, 0), g_len)
            if v == 0:      # all padding: zeros in the dtype of the computed sub-blocks (the first one always is)
                outs.append(ttnn.zeros([1, 1, g_len, H], dtype=outs[0].dtype, layout=ttnn.TILE_LAYOUT, device=self.mc.mesh))
                continue
            xs = ttnn.slice(x, [0, 0, st, 0], [1, 1, st + g_len, H])
            if gp is not None and g_len >= 128 and g_len % 32 == 0:
                outs.append(gp(xs, valid_len=v))
            else:
                outs.append(ttnn.reshape(mix.forward(ttnn.reshape(xs, (1, g_len, H)), mode="chunk", valid_len=v), (1, 1, g_len, H)))
        return ttnn.concat(outs, dim=2)

    def _rope_bufs(self, start, C):
        mdl, mc = self.m, self.mc
        if os.environ.get("PFL_EMB_FAST", "0") == "1" and (ND == 1 or os.environ.get("PFL_TP2_FAST", "0") == "1"):
            if start == 0:
                rc = getattr(self, "_rope_cache", None)
                if rc is None:
                    rc = self._rope_cache = {}
                key = (start, C)
                if key not in rc:
                    c_ = mdl.cos_all[start:start + C].view(1, 1, C, 64).to(torch.bfloat16)
                    s_ = mdl.sin_all[start:start + C].view(1, 1, C, 64).to(torch.bfloat16)
                    _cr = mc.rep(c_, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
                    _sr = mc.rep(s_, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
                    rc[key] = (ttnn.tilize(_cr), ttnn.tilize(_sr))
                    ttnn.deallocate(_cr); ttnn.deallocate(_sr)
                return rc[key]
            c_ = mdl.cos_all[start:start + C].view(1, 1, C, 64).to(torch.bfloat16)
            s_ = mdl.sin_all[start:start + C].view(1, 1, C, 64).to(torch.bfloat16)
            _cr = mc.rep(c_, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
            _sr = mc.rep(s_, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
            cos = ttnn.tilize(_cr); sin = ttnn.tilize(_sr)
            ttnn.deallocate(_cr); ttnn.deallocate(_sr)
            return cos, sin
        c_ = mdl.cos_all[start:start + C].view(1, 1, C, 64).to(torch.bfloat16)
        s_ = mdl.sin_all[start:start + C].view(1, 1, C, 64).to(torch.bfloat16)
        return mc.rep(c_), mc.rep(s_)

    def _dense(self, L, lay, h, s, start, valid, C, cos, sin, pend_inj=None, sp_active=False):
        """The dense part of layer L (eager): mixer + all-reduce/RS + inject + MLP Gated Residual + shared expert."""
        mc = self.mc
        sp = getattr(getattr(self, "dm", None), "split", False)
        def st(k, t):
            if sp: ttnn.synchronize_device(mc.mesh)
            self._t(k, t)
        hc_fast = ((os.environ.get("PFL_HC_FAST", "0") == "1" or os.environ.get("PFL_HC_1PASS", "0") == "1")
                   and C >= 2048 and C % 32 == 0 and H == 2048 and HC == 4)
        t = time.time()
        if hc_fast:
            import hc_prefill_fast as HP
            x_bf8 = (os.environ.get("PFL_HC_X_BF8", "0") == "1" and os.environ.get("PFL_HC_1PASS", "0") == "1"
                     and (lay["type"] == "linear_attention" and os.environ.get("PFL_GDN_TURBO", "0") == "1"
                          or lay["type"] != "linear_attention" and os.environ.get("PFL_QSA_TURBO", "0") == "1"))
            if pend_inj is not None:
                if len(pend_inj) == 4:
                    hp, ivp, op, shf = pend_inj
                    x, injb, h = HP.gr_rows_fast(lay["gra"], hp, o_prev=op, iv_prev=ivp, write_h=True, sh_fuse=shf, out_bf8=x_bf8)
                else:
                    hp, ivp, op = pend_inj
                    x, injb, h = HP.gr_rows_fast(lay["gra"], hp, o_prev=op, iv_prev=ivp, write_h=True, out_bf8=x_bf8)
            else:
                x, injb = HP.gr_rows_fast(lay["gra"], h, out_bf8=x_bf8)
        else:
            x, injb = gr_rows(lay["gra"], h)
        if sp_active:
            x = mc.allgather_seq(x)
        _ct_n = getattr(self, "_capture_taps_n", 0)
        if _ct_n > 0 and L in (20, 24, 28, 32, 36):
            _k = min(int(valid), int(_ct_n))
            _r0 = max(0, ((int(valid) - _k) // 32) * 32)
            _r1 = min(int(C), ((int(valid) + 31) // 32) * 32)
            if _r1 > _r0:
                _xt = ttnn.slice(x, [0, 0, _r0, 0], [1, 1, _r1, H], memory_config=ttnn.DRAM_MEMORY_CONFIG)
                if _xt.dtype != ttnn.bfloat16:
                    _xtb = ttnn.typecast(_xt, ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    ttnn.deallocate(_xt)
                    _xt = _xtb
                if not hasattr(self, "_prefill_taps"):
                    self._prefill_taps = {}
                _old = self._prefill_taps.get(L)
                if _old is not None:
                    ttnn.deallocate(_old)
                self._prefill_taps[L] = _xt
                self._prefill_taps_meta = (_r0, _r1, int(valid), _k)
        st("hc_a", t); t = time.time()
        if lay["type"] == "linear_attention":
            o = self._gdn(lay["mix"], x, C, valid); st("mix_gdn", t)
        else:
            o = lay["mix"].prefill(x, s, start, valid, cos, sin); st("mix_qsa", t)
        t = time.time()
        o_red = mc.reduce_scatter_seq(o) if sp_active else mc.allreduce(o)
        if hc_fast and o_red.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b):
            o_red = ttnn.typecast(o_red, ttnn.bfloat16)
        if hc_fast:
            import hc_prefill_fast as HP
            xm_bf8 = (os.environ.get("PFL_HC_XM_BF8", "0") == "1" and os.environ.get("PFL_HC_1PASS", "0") == "1"
                      and os.environ.get("PFL_MOE_V5", "0") == "1" and os.environ.get("PFL_SH_V2", "0") == "1")
            xm, injm, h = HP.gr_rows_fast(lay["grm"], h, o_prev=o_red, iv_prev=injb, write_h=True, out_bf8=xm_bf8)
        else:
            h = inject_rows(h, injb, o_red)
            xm, injm = gr_rows(lay["grm"], h)
        self._last_xm_sp = xm if sp_active else None
        if sp_active:
            xm = mc.allgather_seq(xm)
        st("hc_b", t); t = time.time()
        if OVERLAP_ON and getattr(self, "dm", None) is not None and self.m.pools[L] is not None:
            return h, xm, injm, None           # computed inside BlockMoE, behind the router readback
        if os.environ.get("PFL_SH_FAST", "0") == "1" and (ND == 1 or os.environ.get("PFL_TP2_FAST", "0") == "1") and C >= 128 and C % 32 == 0:
            import fl_sh_pf
            sh = fl_sh_pf.sh_pre_gate(lay["shared"], xm)
        else:
            sh = lay["shared"](xm)
        st("shared", t)
        return h, xm, injm, sh

    def prefill(self, s, start, ids, valid):
        """One chunk (C = len(ids) rows, rows >= valid padding) for session s at positions start.. -> last-row logits."""
        mdl, mc = self.m, self.mc
        C = len(ids)
        import flash_card as _fc
        _fc.PFL_ON[0] = bool(os.environ.get("PFL_FID"))
        mdl.use_session(s, "fused")
        # device-side index caches live only within one prefill call: buffers allocated while decode traces exist can
        # sit in memory those traces' freed intermediates use, so a later replay may overwrite them (seen as a needle
        # miss after decode in the same process)
        from flash_qsa import QSAAttention
        QSAAttention._short_idx_shared.clear()
        for lay in mdl.layers:
            if lay["type"] != "linear_attention":
                lay["mix"]._tp_key = None
        for lay in mdl.layers:
            if lay["type"] == "linear_attention":
                lay["mix"]._chunk_inplace_state = True
        hc_fast = ((os.environ.get("PFL_HC_FAST", "0") == "1" or os.environ.get("PFL_HC_1PASS", "0") == "1")
                   and C >= 2048 and C % 32 == 0 and H == 2048 and HC == 4)
        hc_1pass = os.environ.get("PFL_HC_1PASS", "0") == "1"
        tail_fast = os.environ.get("PFL_TAIL_FAST", "0") == "1"
        final_fast = os.environ.get("PFL_FINAL_FAST", "0") == "1"
        last_L = len(mdl.layers) - 1
        ple_prev = (PLE_LAYERS[0] - 1) if PLE_LAYERS else -1
        sp_hc = (os.environ.get("PFL_SP_HC", "0") == "1" and ND == 2 and hc_fast
                 and C >= 4096 and (C // ND) % 32 == 0 and getattr(self, "mtp", None) is None)
        sp_l0 = (sp_hc and os.environ.get("PFL_SP_HC_L0", "0") == "1"
                 and valid == C and getattr(mdl, "embed_dev", None) is not None
                 and os.environ.get("PFL_PLE_FAST", "0") == "1" and os.environ.get("PFL_PLE_CQ1", "0") == "1")
        sp_active = False
        if getattr(mdl, "embed_dev", None) is not None and valid == C and C % 32 == 0:
            emb_fuse = (os.environ.get("PFL_EMB_FUSE", "0") == "1" and H == 2048 and HC == 4)
            ids_t = torch.tensor(ids[:C], dtype=torch.int32)
            if sp_l0:
                if emb_fuse:
                    import fl_emb_pf
                    ids_d = ttnn.from_torch(
                        ids_t.view(C // 32, 32).contiguous(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=mc.mesh, mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=0),
                    )
                    h = fl_emb_pf.embed_hc4_tile(mdl.embed_dev, ids_d, C // ND, HC, H)
                    ttnn.deallocate(ids_d)
                else:
                    ids_d = ttnn.from_torch(
                        ids_t.view(1, C), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=mc.mesh, mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=1),
                    )
                    e_rm = ttnn.reshape(ttnn.embedding(ids_d, mdl.embed_dev), (1, 1, C // ND, H))
                    h = ttnn.repeat(ttnn.tilize(e_rm), ttnn.Shape([1, HC, 1, 1]))
                sp_active = True
            else:
                if emb_fuse:
                    import fl_emb_pf
                    ids_d = mc.rep(ids_t.view(C // 32, 32).contiguous(), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                    h = fl_emb_pf.embed_hc4_tile(mdl.embed_dev, ids_d, C, HC, H)
                    ttnn.deallocate(ids_d)
                else:
                    ids_d = mc.rep(ids_t.view(1, C), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                    e_rm = ttnn.reshape(ttnn.embedding(ids_d, mdl.embed_dev), (1, 1, C, H))
                    h = ttnn.repeat(ttnn.tilize(e_rm), ttnn.Shape([1, HC, 1, 1]))
        elif os.environ.get("PFL_EMB_FAST", "0") == "1" and (ND == 1 or os.environ.get("PFL_TP2_FAST", "0") == "1") and C % 32 == 0:
            if valid == C:
                hh = mdl.embed[torch.tensor(ids[:valid])].to(torch.bfloat16).view(1, 1, C, H)
            else:
                hh = torch.zeros(1, 1, C, H, dtype=torch.bfloat16)
                hh[0, 0, :valid] = mdl.embed[torch.tensor(ids[:valid])].to(torch.bfloat16)
            h = ttnn.repeat(ttnn.tilize(mc.rep(hh, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)), ttnn.Shape([1, HC, 1, 1]))
        else:
            hh = torch.zeros(C, HC * H, dtype=torch.bfloat16)
            hh[:valid] = mdl.embed[torch.tensor(ids[:valid])].repeat(1, HC).to(torch.bfloat16)
            h = mc.rep(hh.view(1, C, HC, H).permute(0, 2, 1, 3).contiguous())
        cos, sin = self._rope_bufs(start, C)
        pend_inj = None
        pend_last32 = None
        ple_cq1_ev = None
        ple_cq1_buf = None
        ple_cq1_emb = None
        ple_cq1_is_u8 = False
        ple_cq1_ht = None
        use_ple_cq1 = (os.environ.get("PFL_PLE_CQ1", "0") == "1"
                       and os.environ.get("PFL_PLE_FAST", "0") == "1"
                       and (ND == 1 or os.environ.get("PFL_TP2_FAST", "0") == "1")
                       and C >= 128 and C % 32 == 0 and PLE_LAYERS and PLE_LAYERS[0] > 0)
        defer_l0_mode = int(os.environ.get("PFL_PLE_DEFER_L0", "0")) if (use_ple_cq1 and PLE_LAYERS[0] >= 1) else 0
        defer_ple_cq1 = (defer_l0_mode == 0) and use_ple_cq1 and (sp_l0 or os.environ.get("PFL_PLE_DEFER_CQ1", "0") == "1") and PLE_LAYERS[0] >= 2

        def _start_ple_cq1():
            nonlocal ple_cq1_ev, ple_cq1_buf, ple_cq1_emb, ple_cq1_is_u8, ple_cq1_ht
            t0_p = time.time()
            ple = mdl.ples[s]
            _raw_emb = self.pref[1].get() if (getattr(self, "pref", None) is not None and self.pref[0] == s) else ple.embed_rows_batch(ids[:valid])
            if _raw_emb.dtype == torch.uint8:
                ple_cq1_is_u8 = True
                if valid == C:
                    ple_cq1_emb = _raw_emb.contiguous()
                else:
                    ple_cq1_emb = torch.zeros(C, H, dtype=torch.uint8)
                    ple_cq1_emb[:valid] = _raw_emb
                w_dev = H // 2
                ht_t = ple_cq1_emb.view(torch.bfloat16).view(1, 1, C, w_dev)
            else:
                if valid == C and _raw_emb.dtype == torch.bfloat16:
                    ple_cq1_emb = _raw_emb
                else:
                    ple_cq1_emb = torch.zeros(C, H, dtype=torch.bfloat16)
                    ple_cq1_emb[:valid] = _raw_emb.to(torch.bfloat16)
                w_dev = H
                ht_t = ple_cq1_emb.view(1, 1, C, w_dev).contiguous()
            self._t("ple_get", t0_p)
            pbufs = getattr(self, "_ple_cq1_bufs", None)
            if pbufs is None:
                pbufs = self._ple_cq1_bufs = {}
            c_dev = (C // ND) if sp_l0 else C
            pkey = (c_dev, w_dev, sp_l0)
            if pkey not in pbufs:
                pbufs[pkey] = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, c_dev, w_dev]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mc.mesh, ttnn.DRAM_MEMORY_CONFIG
                )
            ple_cq1_buf = pbufs[pkey]
            if getattr(self, "_ple_cq1_ev_c", None) is not None:
                ttnn.wait_for_event(1, self._ple_cq1_ev_c)
            mapper = ttnn.ShardTensorToMesh(mc.mesh, dim=2) if sp_l0 else ttnn.ReplicateTensorToMesh(mc.mesh)
            ple_cq1_ht = ttnn.from_torch(
                ht_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=mapper,
            )
            ttnn.copy_host_to_device_tensor(ple_cq1_ht, ple_cq1_buf, cq_id=1)
            ple_cq1_ev = ttnn.record_event(mc.mesh, 1)

        if use_ple_cq1 and not defer_ple_cq1 and defer_l0_mode == 0:
            _start_ple_cq1()
        for L, lay in enumerate(mdl.layers):
            if L == PLE_LAYERS[0]:
                if ple_cq1_ev is not None:
                    t0 = time.time()
                    ttnn.wait_for_event(0, ple_cq1_ev)
                    if not hasattr(self, "dple_fast"):
                        from fl_ple_pf import DevPLEFast
                        self.dple_fast = DevPLEFast(mdl)
                    h = self.dple_fast(s, ple_cq1_emb, h, C, valid, et_rm=ple_cq1_buf, is_u8=ple_cq1_is_u8, sp_shard=sp_l0)
                    self._ple_cq1_ev_c = ttnn.record_event(mc.mesh, 0)
                    ple_cq1_ev = None
                    self._t("ple", t0)
                else:
                    t0 = time.time()
                    ple = mdl.ples[s]
                    _raw_emb = self.pref[1].get() if (getattr(self, "pref", None) is not None and self.pref[0] == s) else ple.embed_rows_batch(ids[:valid])
                    if valid == C and os.environ.get("PFL_PLE_FAST", "0") == "1":
                        emb = _raw_emb
                    else:
                        emb = torch.zeros(C, H, dtype=_raw_emb.dtype)
                        emb[:valid] = _raw_emb
                    self._t("ple_get", t0); t0 = time.time()
                    if os.environ.get("PFL_PLE_FAST", "0") == "1" and (ND == 1 or os.environ.get("PFL_TP2_FAST", "0") == "1") and C >= 128 and C % 32 == 0:
                        if not hasattr(self, "dple_fast"):
                            from fl_ple_pf import DevPLEFast
                            self.dple_fast = DevPLEFast(mdl)
                        h = self.dple_fast(s, emb, h, C, valid)
                    elif os.environ.get("FLASH_DEVPLE", "1") == "1":      # PLE finish on the cards (flash_tp_ple)
                        if not hasattr(self, "dple"):
                            from flash_tp_ple import DevPLE
                            self.dple = DevPLE(mdl)
                        h = self.dple(s, emb, h, C, valid)
                    else:
                        et = mc.rep(emb.view(1, 1, C, H).to(torch.bfloat16))
                        pk = mc.host0(ttnn.matmul(et, mdl.ple_kp, compute_kernel_config=ckc())).float().reshape(C, -1)[:valid]
                        pv = mc.host0(ttnn.matmul(et, mdl.ple_vp, compute_kernel_config=ckc())).float().reshape(C, -1)[:valid]
                        hy = mc.host0(ttnn.permute(h, (0, 2, 1, 3))).float().reshape(C, HC * H)[:valid]
                        self._t("ple_read", t0); t0 = time.time()
                        d = ple.finish_rows(pk, pv, hy)
                        hn = torch.zeros(C, HC * H, dtype=torch.bfloat16); hn[:valid] = (hy.to(torch.bfloat16).float() + d).to(torch.bfloat16)
                        h = mc.rep(hn.view(1, C, HC, H).permute(0, 2, 1, 3).contiguous())
                    self._t("ple", t0)
                if sp_hc and not sp_active:
                    h = mc.shard_h_seq(h)
                    sp_active = True
            t0 = time.time()
            h, xm, injm, sh = self._dense(L, lay, h, s, start, valid, C, cos, sin, pend_inj=pend_inj, sp_active=sp_active)
            pend_inj = None
            if getattr(getattr(self, "dm", None), "split", False): ttnn.synchronize_device(mc.mesh)
            self._t("dense", t0)
            if defer_l0_mode == 1 and L == 0:
                _start_ple_cq1()
            ex = self._experts(L, xm, valid, C)
            t0 = time.time()
            if sh is None:
                sh = self.dm.sh_out
            need_h = (not hc_fast) or (L == ple_prev) or bool(os.environ.get("PF_DBG")) or (
                getattr(self, "mtp", None) is not None and L == last_L)
            if (tail_fast and L == last_L and valid >= 1
                    and not os.environ.get("PF_DBG") and getattr(self, "mtp", None) is None):
                t0_r = ((valid - 1) // 32) * 32
                ex_s = None if ex is None else ttnn.slice(ex, [0, 0, t0_r, 0], [1, 1, t0_r + 32, H])
                if isinstance(sh, str) and sh == "FUSED":
                    part_s = ex_s
                elif isinstance(sh, tuple):
                    import fl_sh_pf
                    sho_s = ttnn.slice(sh[0], [0, 0, t0_r, 0], [1, 1, t0_r + 32, H])
                    shy_s = ttnn.slice(sh[1], [0, 0, t0_r, 0], [1, 1, t0_r + 32, int(sh[1].shape[-1])])
                    part_s = fl_sh_pf.sh_gate_pf(sho_s, shy_s, ex=ex_s, h=lay["shared"].h)
                else:
                    sh_s = ttnn.slice(sh, [0, 0, t0_r, 0], [1, 1, t0_r + 32, H])
                    part_s = sh_s if ex_s is None else ttnn.add(sh_s, ex_s)
                pend_last32 = (h, injm, mc.allreduce(part_s), t0_r)
            elif (tail_fast and hc_fast and hc_1pass and ND == 1 and not need_h
                  and isinstance(sh, tuple) and L < last_L):
                pend_inj = (h, injm, None, (sh[0], sh[1], ex, lay["shared"].h))
            else:
                if isinstance(sh, str) and sh == "FUSED":
                    part = ex
                elif isinstance(sh, tuple):
                    import fl_sh_pf
                    part = fl_sh_pf.sh_gate_pf(sh[0], sh[1], ex=ex, h=lay["shared"].h)
                else:
                    part = sh if ex is None else ttnn.add(sh, ex)
                part_ar = mc.reduce_scatter_seq(part) if sp_active else mc.allreduce(part)
                if need_h:
                    if part_ar.dtype != ttnn.bfloat16:
                        part_ar = ttnn.typecast(part_ar, ttnn.bfloat16)
                    if hc_fast and final_fast and injm.shape[1] == 1 and injm.shape[-1] == 32:
                        import hc_prefill_fast as HP
                        h = HP.inj_fast(h, injm, part_ar)
                    else:
                        h = inject_rows(h, injm, part_ar)
                else:
                    pend_inj = (h, injm, part_ar)
            if getattr(getattr(self, "dm", None), "split", False): ttnn.synchronize_device(mc.mesh)
            self._t("tail", t0)
            if (defer_ple_cq1 or defer_l0_mode == 2) and L == 0:
                _start_ple_cq1()
            if os.environ.get("PF_DBG"):
                if not hasattr(self, "dbg_h"):
                    self.dbg_h = []
                self.dbg_h.append(mc.host0(h).float()[0, :, valid - 1, :].reshape(-1).clone())
        for lay in mdl.layers:
            if lay["type"] == "linear_attention":
                lay["mix"]._chunk_inplace_state = False
        mdl.pos[s] = start + valid
        if getattr(self, "mtp", None) is not None:             # MTP speculative decode: its layer caches over these rows
            self.mtp.prefill_rows(h, s, start, valid, C, cos, sin)
        _rope_cached = (
            start == 0
            and os.environ.get("PFL_EMB_FAST", "0") == "1"
            and (ND == 1 or os.environ.get("PFL_TP2_FAST", "0") == "1")
        )
        if not _rope_cached:
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)
        if sp_active and valid >= 1:
            c_sp = C // ND
            tgt_c = (valid - 1) // c_sp
            loc_p = (valid - 1) % c_sp
            loc_t0 = (loc_p // 32) * 32
            r_in = loc_p - loc_t0
            fx_sp = None
            if pend_last32 is not None:
                hp, ivp, op_s, _ = pend_last32
                if op_s.dtype != ttnn.bfloat16:
                    op_s = ttnn.typecast(op_s, ttnn.bfloat16)
                hp_s = ttnn.slice(hp, [0, 0, loc_t0, 0], [1, HC, loc_t0 + 32, H])
                iv_s = (ttnn.slice(ivp, [0, 0, loc_t0, 0], [1, 1, loc_t0 + 32, 32])
                        if (ivp.shape[1] == 1 and ivp.shape[-1] == 32)
                        else ttnn.slice(ivp, [0, 0, loc_t0, 0], [1, HC, loc_t0 + 32, H]))
                if hc_fast and final_fast and iv_s.shape[1] == 1 and iv_s.shape[-1] == 32:
                    import hc_prefill_fast as HP
                    fx_sp, _, _ = HP.gr_rows_fast(mdl.final, hp_s, o_prev=op_s, iv_prev=iv_s, write_h=False)
                else:
                    h_last = inject_rows(hp_s, iv_s, op_s)
            elif hc_fast and pend_inj is not None:
                hp, ivp, op = pend_inj[:3]
                hp_s = ttnn.slice(hp, [0, 0, loc_t0, 0], [1, HC, loc_t0 + 32, H])
                iv_s = (ttnn.slice(ivp, [0, 0, loc_t0, 0], [1, 1, loc_t0 + 32, 32])
                        if (ivp.shape[1] == 1 and ivp.shape[-1] == 32)
                        else ttnn.slice(ivp, [0, 0, loc_t0, 0], [1, HC, loc_t0 + 32, H]))
                op_s = ttnn.slice(op, [0, 0, loc_t0, 0], [1, 1, loc_t0 + 32, H])
                if final_fast and iv_s.shape[1] == 1 and iv_s.shape[-1] == 32:
                    import hc_prefill_fast as HP
                    if op_s.dtype != ttnn.bfloat16:
                        op_s = ttnn.typecast(op_s, ttnn.bfloat16)
                    fx_sp, _, _ = HP.gr_rows_fast(mdl.final, hp_s, o_prev=op_s, iv_prev=iv_s, write_h=False)
                else:
                    h_last = inject_rows(hp_s, iv_s, op_s)
            else:
                h_last = ttnn.slice(h, [0, 0, loc_t0, 0], [1, HC, loc_t0 + 32, H])
            if fx_sp is None:
                if hc_fast and final_fast:
                    import hc_prefill_fast as HP
                    fx_sp, _ = HP.gr_rows_fast(mdl.final, h_last)
                else:
                    fx_sp, _ = gr_rows(mdl.final, h_last)
            fx_ag = mc.allgather_seq(fx_sp)
            g_row = tgt_c * 32 + r_in
            last = ttnn.slice(fx_ag, [0, 0, g_row, 0], [1, 1, g_row + 1, H])
            Np = int(mdl.head.shape[-1])
            if tail_fast and Np % (110 * 32) == 0:
                pcn = Np // 32 // 110
                lmh_fast = os.environ.get("PFL_LMH_FAST", "0") == "1"
                bw = 8 if lmh_fast else 1
                pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(11, 10), in0_block_w=bw, out_subblock_h=1, out_subblock_w=1,
                    out_block_h=1, out_block_w=pcn, per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=True)
                lmh_dt = ttnn.float32 if os.environ.get("PFL_TAIL_FP32", "0") == "1" else ttnn.bfloat16
                lmh_ck = (ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True)
                          if lmh_fast else ckc())
                lg = ttnn.to_layout(ttnn.matmul(last, mdl.head, program_config=pc, compute_kernel_config=lmh_ck, dtype=lmh_dt), ttnn.ROW_MAJOR_LAYOUT)
            else:
                lg = ttnn.to_layout(ttnn.matmul(last, mdl.head, compute_kernel_config=ckc(), dtype=ttnn.float32), ttnn.ROW_MAJOR_LAYOUT)
        elif tail_fast and valid >= 1:
            t0_r = ((valid - 1) // 32) * 32
            r_in = (valid - 1) - t0_r
            if pend_last32 is not None:
                hp, ivp, op_s, t0_r = pend_last32
                if op_s.dtype != ttnn.bfloat16:
                    op_s = ttnn.typecast(op_s, ttnn.bfloat16)
                hp_s = ttnn.slice(hp, [0, 0, t0_r, 0], [1, HC, t0_r + 32, H])
                iv_s = (ttnn.slice(ivp, [0, 0, t0_r, 0], [1, 1, t0_r + 32, 32])
                        if (ivp.shape[1] == 1 and ivp.shape[-1] == 32)
                        else ttnn.slice(ivp, [0, 0, t0_r, 0], [1, HC, t0_r + 32, H]))
                h_last = inject_rows(hp_s, iv_s, op_s)
            elif hc_fast and pend_inj is not None:
                hp, ivp, op = pend_inj[:3]
                hp_s = ttnn.slice(hp, [0, 0, t0_r, 0], [1, HC, t0_r + 32, H])
                iv_s = ttnn.slice(ivp, [0, 0, t0_r, 0], [1, 1, t0_r + 32, 32])
                op_s = ttnn.slice(op, [0, 0, t0_r, 0], [1, 1, t0_r + 32, H])
                if op_s.dtype != ttnn.bfloat16:
                    op_s = ttnn.typecast(op_s, ttnn.bfloat16)
                h_last = inject_rows(hp_s, iv_s, op_s)
            else:
                h_last = ttnn.slice(h, [0, 0, t0_r, 0], [1, HC, t0_r + 32, H])
            h_1 = ttnn.slice(h_last, [0, 0, r_in, 0], [1, HC, r_in + 1, H])
            last, _ = gr_rows(mdl.final, h_1)
            Np = int(mdl.head.shape[-1])
            if Np % (110 * 32) == 0:
                pcn = Np // 32 // 110
                lmh_fast = os.environ.get("PFL_LMH_FAST", "0") == "1"
                bw = 8 if lmh_fast else 1
                pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(11, 10), in0_block_w=bw, out_subblock_h=1, out_subblock_w=1,
                    out_block_h=1, out_block_w=pcn, per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=True)
                lmh_dt = ttnn.float32 if os.environ.get("PFL_TAIL_FP32", "0") == "1" else ttnn.bfloat16
                lmh_ck = (ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True)
                          if lmh_fast else ckc())
                lg = ttnn.to_layout(ttnn.matmul(last, mdl.head, program_config=pc, compute_kernel_config=lmh_ck, dtype=lmh_dt), ttnn.ROW_MAJOR_LAYOUT)
            else:
                lg = ttnn.to_layout(ttnn.matmul(last, mdl.head, compute_kernel_config=ckc(), dtype=ttnn.float32), ttnn.ROW_MAJOR_LAYOUT)
        elif os.environ.get("PFL_EMB_FAST", "0") == "1" and (ND == 1 or os.environ.get("PFL_TP2_FAST", "0") == "1") and C >= 64 and valid >= 1:
            t0_r = ((valid - 1) // 32) * 32
            r_in = (valid - 1) - t0_r
            if hc_fast and pend_inj is not None:
                hp, ivp, op = pend_inj[:3]
                hp_s = ttnn.slice(hp, [0, 0, t0_r, 0], [1, HC, t0_r + 32, H])
                iv_s = ttnn.slice(ivp, [0, 0, t0_r, 0], [1, 1, t0_r + 32, 32])
                op_s = ttnn.slice(op, [0, 0, t0_r, 0], [1, 1, t0_r + 32, H])
                if op_s.dtype != ttnn.bfloat16:
                    op_s = ttnn.typecast(op_s, ttnn.bfloat16)
                h_last = inject_rows(hp_s, iv_s, op_s)
            else:
                h_last = ttnn.slice(h, [0, 0, t0_r, 0], [1, HC, t0_r + 32, H])
            fx, _ = gr_rows(mdl.final, h_last)
            last = ttnn.slice(fx, [0, 0, r_in, 0], [1, 1, r_in + 1, H])
            lg = ttnn.to_layout(ttnn.matmul(last, mdl.head, compute_kernel_config=ckc(), dtype=ttnn.float32), ttnn.ROW_MAJOR_LAYOUT)
        else:
            if hc_fast and pend_inj is not None:
                import hc_prefill_fast as HP
                hp, ivp, op = pend_inj[:3]
                fx, _, _ = HP.gr_rows_fast(mdl.final, hp, o_prev=op, iv_prev=ivp, write_h=False)
            else:
                fx, _ = gr_rows(mdl.final, h)
            last = ttnn.slice(fx, [0, 0, valid - 1, 0], [1, 1, valid, H])
            lg = ttnn.to_layout(ttnn.matmul(last, mdl.head, compute_kernel_config=ckc(), dtype=ttnn.float32), ttnn.ROW_MAJOR_LAYOUT)
        hv = getattr(mdl, "head_hv", None)
        out_lg = torch.cat([x.float().reshape(-1)[:hv] for x in mc.hosts(lg)])
        if hasattr(self, "dple_fast"):
            self.dple_fast.flush_cb()
        _fc.PFL_ON[0] = False
        return out_lg
