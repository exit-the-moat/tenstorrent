# flash1: long-context path for a pipeline stage (sessions, chunked prefill, QSA decode). Eager first version.
# Works on a flash_stage.Stage built with qsa=dict(...). Per session: GDN states (swapped into the GDN modules),
# QSA KV slots, PLE state (first stage), position.
import os
import time
import numpy as np
import torch
import ttnn

import bfp
import mmcfg
from flash_card import E, EPS, H, HC, I, K, HostPLE, ckc
from flash_cfg import HC_LOWRANK, HC_ZW
from flash_moe_prefill import PoolPrefill


def _zl(gr, x, mmf, M, c):
    """z = silu(down / 4) and the inject logits l (None without combine) from the flat normed streams x."""
    if gr.wdi is None:                                   # fused HC built (fl_hc): wd4 = wd / 4 exactly, wi separate
        import fl_hc
        hcf = fl_hc._INST[id(gr)]
        z = ttnn.silu(mmf(x, hcf.wd4, compute_kernel_config=c))
        return z, (mmf(x, hcf.wi, compute_kernel_config=c) if gr.combine else None)
    zl = mmf(x, gr.wdi, compute_kernel_config=c)
    z = zl if not gr.combine else ttnn.slice(zl, [0, 0, 0, 0], [1, 1, M, HC_LOWRANK])
    z = ttnn.silu(ttnn.multiply(z, 1.0 / HC))
    return z, (ttnn.slice(zl, [0, 0, 0, HC_LOWRANK], [1, 1, M, HC_ZW]) if gr.combine else None)


_HCK_LOG = []


def _rowpcc(a, b):
    a = a.reshape(a.shape[-2], -1).double()
    b = b.reshape(b.shape[-2], -1).double()
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    return ((a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-30))


def _hck_cmp(kk, mixed, injb):
    """PFL_HC_KERNEL=check: per-row PCC of the device post against the chain (the chain's result is what goes on)."""
    import ttnn as _t
    km, ki = kk
    pm = _rowpcc(_t.to_torch(km).float()[0, 0], _t.to_torch(mixed).float()[0, 0])
    rec = dict(mixed_min=float(pm.min()), mixed_mean=float(pm.mean()),
               mixed_maxabs=float((_t.to_torch(km).float() - _t.to_torch(mixed).float()).abs().max()))
    if injb is not None and ki is not None:
        pi = _rowpcc(_t.to_torch(ki).float()[0].permute(1, 0, 2), _t.to_torch(injb).float()[0].permute(1, 0, 2))
        rec.update(injb_min=float(pi.min()), injb_mean=float(pi.mean()),
                   injb_maxabs=float((_t.to_torch(ki).float() - _t.to_torch(injb).float()).abs().max()))
    _HCK_LOG.append(rec)
    print("[hck]", {k: round(v, 6) for k, v in rec.items()}, flush=True)


def _hcp_cmp(hp, hcat):
    """PFL_HC_PRE=check: per-row PCC of the device pre against the chain's hcat (the chain's result is what goes on)."""
    import ttnn as _t
    a = _t.to_torch(hp).float()[0, 0]
    b = _t.to_torch(hcat).float()[0, 0]
    p = _rowpcc(a, b)
    rec = dict(hcat_min=float(p.min()), hcat_mean=float(p.mean()), hcat_maxabs=float((a - b).abs().max()))
    _HCK_LOG.append(rec)
    print("[hcp]", {k: round(v, 6) for k, v in rec.items()}, flush=True)


def gr_rows(gr, h):
    """Gated Residual for M rows: h [1,4,M,2560] -> mixed [1,1,M,2560], injb [1,4,M,2560] (or None)."""
    c = ckc()
    M = h.shape[-2]
    _kk = None
    if M <= 16 and os.environ.get("FLASH_HC_FUSED", "1") == "1":       # fused HC mix (fl_hc, flash2)
        import fl_hc
        return fl_hc.get(gr, h.device())(h)
    if M >= 2048:
        if ((os.environ.get("PFL_HC_FAST", "0") == "1" or os.environ.get("PFL_HC_1PASS", "0") == "1")
                and H == 2048 and HC == 4 and HC_LOWRANK == 256 and M % 32 == 0):
            import hc_prefill_fast
            return hc_prefill_fast.gr_rows_fast(gr, h)
        # big chunks: no 4-D permutes / reductions over the 4-wide hyper dim (they pad it to a tile: 8x scratch)
        # worker pfl: one rms_norm + one multiply over the whole hyper tensor (rms_norm is per row over H, so the
        # rows are the same as the per-stream form); PFL_HC_FULL=0 restores the per-stream ops
        _hp = os.environ.get("PFL_HC_PRE", "0")                # 1: device pre (hcpre_rows); check: both, PCC
        _HP = None
        if _hp == "1":
            import hcpre_rows
            hcat = hcpre_rows.pre(h, gr)
        elif _hp == "check":
            import hcpre_rows
            _HP = hcpre_rows.pre(h, gr)
        if _hp == "1":
            pass
        elif os.environ.get("PFL_HC_FULL", "1") == "1":
            hfull = ttnn.multiply(ttnn.rms_norm(h, epsilon=EPS), gr.nw)
            hs = [ttnn.slice(hfull, [0, j, 0, 0], [1, j + 1, M, H]) for j in range(HC)]
        else:
            hs = [ttnn.multiply(ttnn.rms_norm(ttnn.slice(h, [0, j, 0, 0], [1, j + 1, M, H]), epsilon=EPS),
                                ttnn.slice(gr.nw, [0, j, 0, 0], [1, j + 1, 1, H])) for j in range(HC)]
        if _hp != "1":
            hcat = ttnn.concat(hs, dim=3)
        if _HP is not None:
            _hcp_cmp(_HP, hcat)
        z, l = _zl(gr, hcat, ttnn.matmul, M, c)
        g = ttnn.sigmoid(ttnn.matmul(z, gr.wu, compute_kernel_config=c))
        _hck = os.environ.get("PFL_HC_KERNEL", "0")         # 1: row-parallel device post (hcpost_rows); check: both, PCC
        if _hck == "1":
            import hcpost_rows
            return hcpost_rows.post(g, hcat, l, gr.combine)
        if _hck == "check":
            import hcpost_rows
            _kk = hcpost_rows.post(g, hcat, l, gr.combine)
        if os.environ.get("PFL_HC_FUSE", "1") == "1":
            # worker pfl: one multiply over the concatenated streams, then the same slices and sequential adds
            prod = ttnn.multiply(g, hcat)
            acc = None
            for j in range(HC):
                t = ttnn.slice(prod, [0, 0, 0, j * H], [1, 1, M, (j + 1) * H])
                acc = t if acc is None else ttnn.add(acc, t)
        else:
            acc = None
            for j in range(HC):
                t = ttnn.multiply(ttnn.slice(g, [0, 0, 0, j * H], [1, 1, M, (j + 1) * H]), hs[j])
                acc = t if acc is None else ttnn.add(acc, t)
        mixed = ttnn.multiply(acc, 1.0 / HC)
    else:
        hn = ttnn.multiply(ttnn.rms_norm(h, epsilon=EPS), gr.nw)
        flat = ttnn.reshape(ttnn.permute(hn, (0, 2, 1, 3)), (1, 1, M, HC * H))
        mmf = mmcfg.mm if M <= mmcfg.ROWS else ttnn.matmul      # few rows (speculative verify): the one-tile configs
        z, l = _zl(gr, flat, mmf, M, c)
        g = ttnn.sigmoid(mmf(z, gr.wu, compute_kernel_config=c))
        g = ttnn.permute(ttnn.reshape(g, (1, M, HC, H)), (0, 2, 1, 3))
        mixed = ttnn.multiply(ttnn.sum(ttnn.multiply(g, hn), dim=1, keepdim=True), 1.0 / HC)
    if _kk is not None:
        _hck_cmp(_kk, mixed, None)
    if not gr.combine:
        return mixed, None
    inj = ttnn.multiply(ttnn.sigmoid(ttnn.multiply(l, 1.0 / HC)), 2.0)
    injb = ttnn.matmul(ttnn.repeat(inj, ttnn.Shape([1, HC, 1, 1])), gr.E4, compute_kernel_config=c)
    if _kk is not None:
        _hck_cmp(_kk, mixed, injb)
    return mixed, injb


def inject_rows(h, injb, out):
    if injb.shape[1] == 1 and injb.shape[-1] == 32:
        import hc_prefill_fast
        return hc_prefill_fast.inj_fast(h, injb, out)
    return ttnn.add(h, ttnn.multiply(injb, ttnn.repeat(out, ttnn.Shape([1, HC, 1, 1]))))


class LongRunner:
    """Prefill / decode for one stage with QSA attention and several sessions."""

    def __init__(self, st, log=print):
        self.st, self.log = st, log
        self.dev = st.dev
        self.pp = PoolPrefill(st.dev)
        self.pos = [0] * st.sessions
        if st.first:
            self.ples = [HostPLE(1) for _ in range(st.sessions)]
        self.tm = {}

    def _t(self, k, t0):
        self.tm[k] = self.tm.get(k, 0.0) + time.time() - t0

    def use_session(self, s):
        for L, lay in self.st.layers.items():
            if lay["type"] == "linear_attention":
                rec, conv = lay["states"][s]
                g = lay["mix"]
                g.recurrent_state, g.fused_conv_state, g.split_conv_state = rec, conv, None

    def reset(self, s):
        zr = None
        for L, lay in self.st.layers.items():
            if lay["type"] == "linear_attention":
                rec, conv = lay["states"][s]
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.zeros(tuple(rec.shape)), dtype=rec.dtype, layout=ttnn.TILE_LAYOUT), rec)
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.zeros(tuple(conv.shape)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), conv)
            else:
                lay["mix"].reset(s)
        self.pos[s] = 0
        if self.st.first:
            self.ples[s].reset()

    def _rope_rows(self, start, n):
        c = self.st.cos_all[start:start + n].view(1, 1, n, 64).to(torch.bfloat16)
        s_ = self.st.sin_all[start:start + n].view(1, 1, n, 64).to(torch.bfloat16)
        return (ttnn.from_torch(c, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev),
                ttnn.from_torch(s_, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev))

    def _moe(self, L, xm, valid, M):
        """Routed experts for M rows: router logits from the card, top-10 on the host, grouped pool compute."""
        st = self.st
        t0 = time.time()
        lg = ttnn.to_torch(ttnn.to_layout(mmcfg.mm(xm, st.layers[L]["router"], compute_kernel_config=ckc(), dtype=ttnn.float32),
                                          ttnn.ROW_MAJOR_LAYOUT)).float().reshape(M, E)[:valid]
        p = torch.softmax(lg, -1)
        w, idx = torch.topk(p, K, dim=-1)
        w = w / w.sum(-1, keepdim=True)
        idx_n, w_n = idx.numpy(), w.numpy()
        for r in idx_n:
            st.experts.stats[L, r] += 1
        self._t("route", t0)
        pool = st.pools.get(L)
        t0 = time.time()
        if pool is None:                                           # no card tier: CPU lane for every expert
            ys = []
            gu, dn = st.experts.maps[L]
            xh = ttnn.to_torch(xm).float().reshape(M, H)[:valid].numpy()
            for r in range(valid):
                ys.append(bfp.experts([gu[e] for e in idx_n[r]], 4, [dn[e] for e in idx_n[r]], 4, w_n[r], H, I,
                                      np.ascontiguousarray(xh[r])))
            y = np.zeros((M, H), np.float32); y[:valid] = np.stack(ys)
            out = ttnn.from_torch(torch.from_numpy(y).view(1, 1, M, H).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                  layout=ttnn.TILE_LAYOUT, device=self.dev)
        elif M == 1:                                               # decode: card slots + CPU lane for the misses
            r, ww = idx_n[0], w_n[0]
            slots = pool.slot_of[r]
            res = slots >= 0
            st.hits[L] += (int(res.sum()), int((~res).sum()))
            pool.set_routing(np.where(res, slots, 0).tolist(), np.where(res, ww, 0.0).tolist())
            out = pool(xm)
            if (~res).any():
                gu, dn = st.experts.maps[L]
                xh = np.ascontiguousarray(ttnn.to_torch(ttnn.to_layout(xm, ttnn.ROW_MAJOR_LAYOUT)).float().reshape(-1)[:H].numpy())
                y = bfp.experts([gu[e] for e in r[~res]], 4, [dn[e] for e in r[~res]], 4, ww[~res], H, I, xh)
                out = ttnn.add(out, ttnn.from_torch(torch.from_numpy(y).view(1, 1, 1, H).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                                    layout=ttnn.TILE_LAYOUT, device=self.dev))
        else:
            hits = int((pool.slot_of[idx_n.reshape(-1)] >= 0).sum())
            st.hits[L] += (hits, idx_n.size - hits)
            out = self.pp(xm, idx_n, w_n, pool, valid, score=st.score[L])
        self._t("experts", t0)
        return out

    def prefill(self, s, start, rows, valid):
        """One chunk for session s: rows = token ids (first stage) or hyper states [n, 10240] bf16; start % chunk == 0.
        Returns the output hyper states [valid, 10240] (bf16) or, on the last stage, the logits of the last row."""
        st, dev = self.st, self.dev
        C = st.qsa["chunk"]
        self.use_session(s)
        if st.first:
            e = st.embed[torch.tensor(rows[:valid])]
            hh = torch.zeros(C, HC * H, dtype=torch.bfloat16)
            hh[:valid] = e.repeat(1, HC).to(torch.bfloat16)
        else:
            hh = torch.zeros(C, HC * H, dtype=torch.bfloat16); hh[:valid] = rows[:valid]
        h = ttnn.from_torch(hh.view(1, C, HC, H).permute(0, 2, 1, 3).contiguous(), dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT, device=dev)                                   # [1,4,C,2560]
        cos, sin = self._rope_rows(start, C)
        for L in range(st.l0, st.l1):
            lay = st.layers[L]
            if st.first and L == 1:
                t0 = time.time()
                ple = self.ples[s]
                emb = torch.zeros(C, H)
                emb[:valid] = ple.embed_rows_batch(rows[:valid])
                et = ttnn.from_torch(emb.view(1, 1, C, H).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                pk = ttnn.to_torch(ttnn.matmul(et, st.ple_kp, compute_kernel_config=ckc())).float().reshape(C, -1)[:valid]
                pv = ttnn.to_torch(ttnn.matmul(et, st.ple_vp, compute_kernel_config=ckc())).float().reshape(C, -1)[:valid]
                hy = ttnn.to_torch(ttnn.permute(h, (0, 2, 1, 3))).float().reshape(C, HC * H)[:valid]
                d = ple.finish_rows(pk, pv, hy)
                hn = torch.zeros(C, HC * H, dtype=torch.bfloat16)
                hn[:valid] = (hy.to(torch.bfloat16).float() + d).to(torch.bfloat16)
                h = ttnn.from_torch(hn.view(1, C, HC, H).permute(0, 2, 1, 3).contiguous(), dtype=ttnn.bfloat16,
                                    layout=ttnn.TILE_LAYOUT, device=dev)
                self._t("ple", t0)
            t0 = time.time()
            x, injb = gr_rows(lay["gra"], h)
            if lay["type"] == "linear_attention":
                g = lay["mix"]
                g._chunk_inplace_state = True
                o = g.forward(ttnn.reshape(x, (1, C, H)), mode="chunk", valid_len=valid)
                o = ttnn.reshape(o, (1, 1, C, H))
            else:
                o = lay["mix"].prefill(x, s, start, valid, cos, sin)
            h = inject_rows(h, injb, o)
            xm, injm = gr_rows(lay["grm"], h)
            sh = lay["shared"](xm)
            self._t("dense", t0)
            moe = ttnn.add(sh, self._moe(L, xm, valid, C))
            h = inject_rows(h, injm, moe)
            if getattr(self, "collect", None) is not None:
                self.collect.append(ttnn.to_torch(ttnn.permute(h, (0, 2, 1, 3))).float().reshape(C, HC * H)[:valid])
                if getattr(self, "collect_parts", False):
                    self.parts.append({k: ttnn.to_torch(v).float() for k, v in (("x", x), ("o", o), ("xm", xm), ("sh", sh), ("moe", moe), ("h", h))})
        self.pos[s] = start + valid
        if st.last:
            fx, _ = gr_rows(st.final, h)
            last = ttnn.slice(fx, [0, 0, valid - 1, 0], [1, 1, valid, H])
            lg = ttnn.matmul(last, st.head, compute_kernel_config=ckc(), dtype=ttnn.float32)
            return ttnn.to_torch(ttnn.to_layout(lg, ttnn.ROW_MAJOR_LAYOUT)).float().reshape(-1)
        out = ttnn.to_torch(ttnn.permute(h, (0, 2, 1, 3))).reshape(C, HC * H)[:valid]
        return out.to(torch.bfloat16)

    def decode(self, s, x_in):
        """One token for session s (token id on the first stage, hyper state [10240] otherwise). Eager."""
        st, dev = self.st, self.dev
        p = self.pos[s]
        self.use_session(s)
        if st.first:
            e = st.embed[x_in].view(1, 1, 1, H).expand(1, HC, 1, H).contiguous()
        else:
            e = x_in.view(1, HC, 1, H)
        h = ttnn.from_torch(e.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        cos, sin = self._rope_rows(p, 1)
        for L in range(st.l0, st.l1):
            lay = st.layers[L]
            if st.first and L == 1:
                t0 = time.time()
                ple = self.ples[s]
                emb = ple.embed_rows(x_in)
                et = ttnn.from_torch(emb.view(1, 1, 1, H).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                pk = ttnn.to_torch(ttnn.matmul(et, st.ple_kp, compute_kernel_config=ckc())).float().reshape(-1)
                pv = ttnn.to_torch(ttnn.matmul(et, st.ple_vp, compute_kernel_config=ckc())).float().reshape(-1)
                hy = ttnn.to_torch(h).float().reshape(-1)
                d = ple.finish(pk, pv, hy)
                h = ttnn.from_torch((hy.to(torch.bfloat16).float() + d).to(torch.bfloat16).view(1, HC, 1, H),
                                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                self._t("ple", t0)
            t0 = time.time()
            x, injb = lay["gra"](h)
            if lay["type"] == "linear_attention":
                o = lay["mix"].forward(ttnn.reshape(x, (1, 1, H)), mode="recurrent")
                o = ttnn.reshape(o, (1, 1, 1, H))
            else:
                o = lay["mix"].decode(x, s, p, cos, sin)
            h = lay["gra"].inject(h, injb, ttnn.to_memory_config(o, ttnn.DRAM_MEMORY_CONFIG))
            xm, injm = lay["grm"](h)
            sh = lay["shared"](xm)
            self._t("dense", t0)
            moe = ttnn.add(sh, self._moe(L, xm, 1, 1))
            h = lay["grm"].inject(h, injm, moe)
            if getattr(self, "dparts", None) is not None:
                self.dparts.append({k: ttnn.to_torch(v).float() for k, v in (("x", x), ("o", o), ("xm", xm), ("sh", sh), ("moe", moe), ("h", h))})
        self.pos[s] = p + 1
        if st.last:
            fx, _ = st.final(h)
            lg = ttnn.matmul(fx, st.head, compute_kernel_config=ckc(), dtype=ttnn.float32)
            return ttnn.to_torch(ttnn.to_layout(lg, ttnn.ROW_MAJOR_LAYOUT)).float().reshape(-1)
        return ttnn.to_torch(ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT)).float().reshape(-1).to(torch.bfloat16)
