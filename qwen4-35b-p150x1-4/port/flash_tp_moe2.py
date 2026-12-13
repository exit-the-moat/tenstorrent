# flash1: routed experts of a prefill chunk without fabric ops (any mesh, default (1,2)).
# Host routing (fp32, as the reference) and a vectorised 64-row block layout per card (resident experts first,
# ring experts from a common boundary); card: one gather of x into blocks, block-wise sparse_matmul on the pool and
# on the streamed ring (pieces <= S indices), per-rank back-gather x router weight, sum -> per-card partial.
import os, time
import numpy as np
import torch
import ttnn

from flash_card import E, H, I, K, ckc
from flash_tp import ND
from flash_tp_stream import TPPrefillS
import mmcfg
from flash_cfg import kblock

BLK = int(os.environ.get("FLASH_MOE_BLK", "64"))
NORING = os.environ.get("PFL_NORING", "1") == "1" and ND == 1   # 1 card: skip ring work when all experts are resident (default on; PFL_NORING=0 off)
DEVTOPK = os.environ.get("FLASH_DEVTOPK", "1") == "1"
OVERLAP_ON = os.environ.get("PFL_OVERLAP", "1") == "1"   # shared expert enqueued behind the router readback
PIECE = int(os.environ.get("FLASH_MOE_PIECE", "32"))     # blocks per sparse_matmul call (<= ring R and S)


def _cfg(m, n, bw):
    from models.demos.blackhole.qwen36.tt.moe.decode import _build_sparse_matmul_config
    return _build_sparse_matmul_config(m, n, in0_block_w=bw)


class BlockMoE:
    def __init__(self, model, ring):
        self.m = model; self.mc = model.mc; self.ring = ring
        self.S = max(p.S for p in model.pools if p is not None)
        self.ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False)
        self.zpad = self.mc.rep(torch.zeros(1, 1, 32, H, dtype=torch.bfloat16))
        self.tm = {}
        self.stats = dict(blocks=0, ring_blocks=0)
        self.sync = os.environ.get("FLASH_MOE_SYNC", "0") == "1"
        self.split = os.environ.get("FLASH_MOE_SPLIT", "0") == "1"     # sync between phases (measurement only)
        self.ring_hits = []

    def _t(self, k, t0):
        if getattr(self, "split", False):
            ttnn.synchronize_device(self.mc.mesh)
        self.tm[k] = self.tm.get(k, 0.0) + time.time() - t0

    def plan(self, L, idx, w, C):
        """Host block layout. idx/w [C, K] (global expert ids, weights). Returns per-card upload tensors + sizes."""
        mdl = self.m
        pool = mdl.pools[L]
        rl = self.ring.lists(L)
        rpos = np.full((ND, E), -1, np.int64)
        for c in range(ND):
            rpos[c, rl[c]] = np.arange(len(rl[c]))
        t_all = np.repeat(np.arange(C), K); e_all = idx.reshape(-1); r_all = np.tile(np.arange(K), C); w_all = w.reshape(-1)
        own = e_all % ND
        lay = []
        for c in range(ND):
            m_ = own == c
            t_, e_, r_, w_ = t_all[m_], e_all[m_], r_all[m_], w_all[m_]
            sl = pool.slot_of[c, e_]
            res = sl >= 0
            key = np.where(res, sl, self.S + rpos[c, e_])                       # 0..S-1 resident, S.. ring
            o = np.argsort(key, kind="stable")
            t_, key, r_, w_, res = t_[o], key[o], r_[o], w_[o], res[o]
            uk, first, cnt = np.unique(key, return_index=True, return_counts=True)
            nb = (cnt + BLK - 1) // BLK
            lay.append((t_, key, r_, w_, res, uk, first, cnt, nb))
        # fixed shapes: both parts padded to whole pieces of PIECE blocks (one program per op, no recompiles per layer)
        rup = lambda v: -(-v // PIECE) * PIECE
        B0 = rup(max(int(l[8][l[5] < self.S].sum()) for l in lay))
        B1 = rup(max(int(l[8][l[5] >= self.S].sum()) for l in lay))
        NB = B0 + B1
        out = dict(B0=B0, B1=B1, NB=NB, gi=[], ids_r=[], ids_g=[], back=[], w=[], res=0, tot=0)
        for c, (t_, key, r_, w_, res, uk, first, cnt, nb) in enumerate(lay):
            gi = np.full(NB * BLK, C, np.int64)                                 # row C = zero row of x
            isr = uk < self.S
            bstart = np.zeros(len(uk), np.int64)
            if isr.any():
                bstart[isr] = np.concatenate([[0], np.cumsum(nb[isr])[:-1]])
            if (~isr).any():
                bstart[~isr] = B0 + np.concatenate([[0], np.cumsum(nb[~isr])[:-1]])
            ge = np.repeat(np.arange(len(uk)), cnt)
            row = bstart[ge] * BLK + (np.arange(len(t_)) - first[ge])
            gi[row] = t_
            a = np.zeros(max(B0, 1), np.int64); g = np.zeros(max(B1, 1), np.int64)
            if isr.any():
                a[: int(nb[isr].sum())] = np.repeat(uk[isr], nb[isr])
            if (~isr).any():
                g[: int(nb[~isr].sum())] = np.repeat(uk[~isr] - self.S, nb[~isr])
            back = np.full((K, C), NB * BLK, np.int64)                          # NB*BLK = zero row of the table
            back[r_, t_] = row
            wk = np.zeros((C, K), np.float32); wk[t_, r_] = w_
            out["gi"].append(torch.from_numpy(gi.astype(np.int32)).view(1, -1))
            out["ids_r"].append(torch.from_numpy(a.astype(np.int32)).view(1, -1))
            out["ids_g"].append(torch.from_numpy(g.astype(np.int32)).view(1, -1))
            out["back"].append(torch.from_numpy(back.astype(np.int32)).view(1, -1))
            out["w"].append(torch.from_numpy(wk).view(1, 1, C, K).to(torch.bfloat16))
            out["res"] += int(res.sum()); out["tot"] += len(t_)
        return out

    def __call__(self, L, xm, valid, C, overlap=None):
        mdl, mc = self.m, self.mc
        if self.sync or self.split:
            ttnn.synchronize_device(mc.mesh)
        t0 = time.time()
        lgd = mmcfg.mm(xm, mdl.layers[L]["router"], compute_kernel_config=ckc(), dtype=ttnn.float32)
        if DEVTOPK:
            # softmax + top-10 on the card; the host reads 10 ids + 10 probabilities per row (320 KB at 8k, not 16 MB)
            vals, ix = ttnn.topk(ttnn.typecast(ttnn.softmax(lgd, dim=-1), ttnn.bfloat16), k=K, dim=-1)
            if OVERLAP_ON and overlap is not None:
                # PFL_OVERLAP: enqueue both copies non-blocking, then the shared expert (independent of the routing),
                # then wait on the event; only the order of enqueues changes, the kernels and inputs do not
                ixr = ttnn.to_layout(ix, ttnn.ROW_MAJOR_LAYOUT)
                vr = ttnn.to_layout(vals, ttnn.ROW_MAJOR_LAYOUT)
                hi = ttnn.from_device(ttnn.get_device_tensors(ixr)[0], blocking=False)
                hv = ttnn.from_device(ttnn.get_device_tensors(vr)[0], blocking=False)
                ev = ttnn.record_event(mc.mesh)
                self.sh_out = overlap()
                ttnn.event_synchronize(ev)
                idx = ttnn.to_torch(hi).reshape(C, K).numpy().astype(np.int64) & 0xFFFF
                w = ttnn.to_torch(hv).float().reshape(C, K).numpy()
            else:
                idx = mc.host0(ttnn.to_layout(ix, ttnn.ROW_MAJOR_LAYOUT)).reshape(C, K).numpy().astype(np.int64) & 0xFFFF
                w = mc.host0(ttnn.to_layout(vals, ttnn.ROW_MAJOR_LAYOUT)).float().reshape(C, K).numpy()
            w = (w / w.sum(-1, keepdims=True)).astype(np.float32)
        else:
            lg = mc.host0(ttnn.to_layout(lgd, ttnn.ROW_MAJOR_LAYOUT)).float().reshape(C, E)
            w, idx = torch.topk(torch.softmax(lg, -1), K, dim=-1)
            w = (w / w.sum(-1, keepdim=True)).numpy().astype(np.float32); idx = idx.numpy().astype(np.int64)
        np.add.at(mdl.experts.stats[L], idx[:valid].reshape(-1), 1)
        self._t("route", t0)
        t0 = time.time()
        p = self.plan(L, idx, w, C)
        if os.environ.get("FLASH_RING_HITS", "0") == "1":
            # distinct non-resident experts the chunk's real rows route to, per card (host counter only)
            iv = idx[:valid].reshape(-1)
            pool = mdl.pools[L]
            own = iv % ND
            nh = [int(len(np.unique(iv[(own == c) & (pool.slot_of[c, iv] < 0)]))) for c in range(ND)]
            self.ring_hits.append(dict(L=L, C=C, valid=valid, hits=nh))
        B0, B1, NB = p["B0"], p["B1"], p["NB"]
        mdl.hits[L] += (p["res"], p["tot"] - p["res"])
        self.stats["blocks"] += NB; self.stats["ring_blocks"] += B1
        self._t("plan", t0)
        t0 = time.time()
        x_rm = ttnn.to_layout(ttnn.concat([ttnn.reshape(xm, (1, 1, C, H)), self.zpad], dim=2), ttnn.ROW_MAJOR_LAYOUT)
        x_rm = ttnn.reshape(x_rm, (C + 32, H))
        tgi = mc.dev_parts(p["gi"], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        xb = ttnn.reshape(ttnn.embedding(tgi, x_rm, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16), (1, 1, NB * BLK, H))
        if not (NORING and B1 == 0):
            self.ring.to_ring(L)
        if self.split:
            self._t("gather", t0); t0 = time.time()

        def ffn(b0, nbk, ids, P):
            if nbk > PIECE:
                return ttnn.concat([ffn(b0 + j, PIECE, [i[:, j:j + PIECE] for i in ids], P)
                                    for j in range(0, nbk, PIECE)], dim=2)
            x = ttnn.reshape(ttnn.slice(xb, [0, 0, b0 * BLK, 0], [1, 1, (b0 + nbk) * BLK, H]), (1, nbk, BLK, H))
            ti = mc.dev_parts(ids, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
            ug = ttnn.sparse_matmul(x, P.gu, sparsity=P.sparsity, indices=ti, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                    output_tile=ttnn.Tile([32, 32]), program_config=_cfg(BLK, 2 * I, kblock(H, 16)), compute_kernel_config=ckc(),
                                    is_input_a_sparse=True, dtype=ttnn.bfloat16)
            ttnn.deallocate(x)
            ug = ttnn.reshape(ug, (1, nbk, BLK, 2 * I))
            a = ttnn.multiply(ttnn.silu(ttnn.slice(ug, [0, 0, 0, 0], [1, nbk, BLK, I])), ttnn.slice(ug, [0, 0, 0, I], [1, nbk, BLK, 2 * I]))
            ttnn.deallocate(ug)
            dn = ttnn.sparse_matmul(a, P.dn, sparsity=P.sparsity, indices=ti, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                    output_tile=ttnn.Tile([32, 32]), program_config=_cfg(BLK, H, kblock(I, 10)), compute_kernel_config=ckc(),
                                    is_input_a_sparse=True, dtype=ttnn.bfloat16)
            ttnn.deallocate(a)
            return ttnn.reshape(dn, (1, 1, nbk * BLK, H))
        parts = []
        if B0:
            parts.append(ffn(0, B0, p["ids_r"], mdl.pools[L]))
        if B1:
            parts.append(ffn(B0, B1, p["ids_g"], self.ring.pool_ns))
        ttnn.deallocate(xb); ttnn.deallocate(x_rm)
        if self.split:
            self._t("ffn", t0); t0 = time.time()
        parts.append(self.zpad)
        cat = ttnn.concat(parts, dim=2)
        for t in parts[:-1]:
            ttnn.deallocate(t)
        table = ttnn.reshape(ttnn.to_layout(cat, ttnn.ROW_MAJOR_LAYOUT), (NB * BLK + 32, H))
        ttnn.deallocate(cat)
        tb = mc.dev_parts(p["back"], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        tw = mc.dev_parts(p["w"], ttnn.bfloat16, ttnn.TILE_LAYOUT)
        out = None
        for r in range(K):
            per = ttnn.reshape(ttnn.embedding(ttnn.slice(tb, [0, r * C], [1, (r + 1) * C]), table, layout=ttnn.TILE_LAYOUT,
                                              dtype=ttnn.bfloat16), (1, 1, C, H))
            per = ttnn.multiply(per, ttnn.slice(tw, [0, 0, 0, r], [1, 1, C, r + 1]))
            out = per if out is None else ttnn.add(out, per)
        ttnn.deallocate(table)
        if self.sync:
            ttnn.synchronize_device(mc.mesh)
        self._t("back" if self.split else "experts", t0)
        return out


class TPPrefillB(TPPrefillS):
    """TPPrefill with BlockMoE (no fabric ops) and the ring uploaded per layer (or PfgMoE when PFL_MOE_FAST=1)."""

    def __init__(self, model):
        self._fast_moe = (
            os.environ.get("PFL_MOE_FAST", "0") == "1"
            and (ND == 1 or (ND in (2, 4) and (os.environ.get("PFL_EP2", "0") == "1" or any(getattr(p, "tp_moe", 1) == 4 for p in model.pools if p is not None))))
            and any(p is not None and ((hasattr(p, "gu") and hasattr(p.gu, "codes")) or hasattr(p, "native_w")) for p in model.pools)
        )
        if self._fast_moe:
            from flash_tp_prefill import TPPrefill
            from flash_tp_moe_fast import PfgMoE
            TPPrefill.__init__(self, model)
            self.dm = PfgMoE(model)
            self.stream_min = 0
        else:
            super().__init__(model)
            self.dm = BlockMoE(model, self.ring)
            self.stream_min = 0

    def prefill(self, s, start, ids, valid):
        if getattr(self, "_fast_moe", False):
            from flash_tp_prefill import TPPrefill
            return TPPrefill.prefill(self, s, start, ids, valid)
        return super().prefill(s, start, ids, valid)

    def _experts(self, L, xm, valid, C):
        if self.m.pools[L] is None:
            return super()._experts(L, xm, valid, C)
        t0 = time.time()
        if OVERLAP_ON:
            if os.environ.get("PFL_SH_FAST", "0") == "1" and ND in (1, 2) and (ND == 1 or os.environ.get("PFL_TP2_FAST", "0") == "1") and C >= 128 and C % 32 == 0:
                import fl_sh_pf as _fsh
                ov = lambda: _fsh.sh_pre_gate(self.m.layers[L]["shared"], xm)
            else:
                ov = lambda: self.m.layers[L]["shared"](xm)
        else:
            ov = None
        out = self.dm(L, xm, valid, C, overlap=ov, xm_sp=getattr(self, '_last_xm_sp', None))
        self._t("experts", t0)
        if getattr(self, "_fast_moe", False):
            return out
        t0 = time.time()
        if NORING and self.m.pools[L].S >= E // ND:
            self._t("stream_write", t0)
            return out
        nxt = self._next_layer(L)
        if nxt is not None:
            self.ring.write(nxt)
            nn = self._next_layer(nxt)
            self.ring.prefetch(nn if nn is not None else self._next_layer(-1))
        else:
            self.ring.prefetch(self._next_layer(-1))           # the next chunk starts at the first pool layer
        if self.dm.split:
            ttnn.synchronize_device(self.mc.mesh)
            self.dm.tm["ring_write"] = self.dm.tm.get("ring_write", 0.0) + time.time() - t0
        self._t("stream_write", t0)
        return out
