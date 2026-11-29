"""ink2: VerifyEPMS = the multi-stream batched verify pass (VerifyMS) on the EP mesh (VerifyEP), mesh step 2 (16.11e).
MRO VerifyEPMS -> VerifyMS -> VerifyEP -> VerifyTT:
- VerifyEP's mesh setup (per-card tables, ExpertMMVEP with the decode's slot split, AGX + SumN) is inherited;
- VerifyMS's per-stream layer (slots, row bases, LMERGE / CMERGE, the page) runs on every card with this card's heads
  (attention by heads: self.NH / self.NKV = heads per card);
- the two cross-card sums per visit are VerifyEP's: the wo partial and the expert partial of all S x R rows, each one
  M-row AGX + SumN (card order, the EP decode's sum);
- the BF8 layers (20-23) run the EP decode's one-token path per row (as VerifyEP), summed per row.
Tokens: per-card masked argmax + max inside the trace, the host merges (first max wins, the EP decode rule)."""
import os
import torch
import ttnn
import ink_w as W
import ink_verify as IV
from ink_verify_ms import VerifyMS
from ink_verify_ep import VerifyEP

BF16, F32, DRAM = ttnn.bfloat16, ttnn.float32, ttnn.DRAM_MEMORY_CONFIG


class VerifyEPMS(VerifyMS, VerifyEP):
    def __init__(self, m, R, S, slot_state):
        os.environ.setdefault("MS_GROWB", "0")   # the global row-base path needs the fused dsk2 pair (wkg_dsk), absent on the TP heads
        VerifyMS.__init__(self, m, R, S, slot_state)   # -> VerifyEP.__init__ -> VerifyTT.__init__ (MRO)
        self._am_mask = None
        self.e8mep = None
        if os.environ.get("EPMS_E8MEP", "1") == "1" and getattr(m, "_emm8n", None) is not None:
            from ink_emm8xm import ExpertMM8XMEP
            self.e8mep = ExpertMM8XMEP(self.dev, gcap=W.GCAP, ucap=W.UCAP)
        if os.environ.get("EPMS_TTEMV", "0") == "1":   # debug (EP=1 only): VerifyTT's union expert kernel
            from ink_emmv import ExpertMMV
            self.emv = ExpertMMV(self.dev, RB=int(os.environ.get("INK_VER_EMMV_RB", "16")))
            self.emv.PMAXB = int(os.environ.get("INK_VER_EMMV_PMAX", "2"))
            if hasattr(self.emv, "RMAX"):
                r_ = self.emv.PMAXB * self.emv.PK
                if r_ < self.emv.RMAX:
                    self.emv.RMAX = r_
                    self.emv.defs = [d_ for d_ in self.emv.defs if d_[0] != "EMMV_RMAX"] + [("EMMV_RMAX", str(r_))]

    def _sum(self, part):
        if os.environ.get("EPMS_NOSUM", "0") == "1":   # debug (EP=1 only): no AGX + SumN
            return part if part.dtype == F32 else ttnn.typecast(part, F32)
        return VerifyEP._sum(self, part)

    def attention(self, v, Ld, xq, xk, xv):
        """VerifyMS's attention on this card's heads (its wo partial), summed over the cards."""
        return self._sum(VerifyMS.attention(self, v, Ld, xq, xk, xv))

    def moe(self, v, l, xm, resid):
        m, d, M = self.m, self.d, self.M
        Ld = m.L[l]
        self._v = v
        xl = ttnn.to_memory_config(xm, IV.L1)
        gu, dn = m.EXP[l]
        if isinstance(gu, IV.BsW):
            ids, w = self.rx(xl, Ld["router"], Ld["rbias_d"], M)
            _, _, y = self.emv(xl, gu, dn, ids, M, w=w,
                               y=ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, W.H]), BF16, ttnn.TILE_LAYOUT, self.dev, DRAM))
            ys = self._sum(y)
        elif self.e8mep is not None:   # bsfp4 9d1252c: each card's union of its own slots over all M rows (bitwise = the EP decode per token)
            emm = m._emm8n
            ids, w = self.rx(xl, Ld["router"], Ld["rbias_d"], M)
            y = self.e8mep(xl, emm.map[id(gu)][1], emm.map[id(dn)][1], ids, w, M, gu.shape[-2], gu.shape[-1], dn.shape[-2], dn.shape[-1],
                           y=ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, W.H]), BF16, ttnn.TILE_LAYOUT, self.dev, DRAM))
            ys = self._sum(y)
        elif os.environ.get("EPMS_BF8SKIP", "0") == "1":   # timing only: no BF8 experts (wrong tokens)
            ys = ttnn.typecast(xm, F32)
        else:   # BF8 layers: the EP decode's one-token expert path per row, its gathered rows summed (as VerifyEP)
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
        return self._conv_ms(ys, "mlp", Ld["mlpconv"], res=d.f32(resid), rnd=True, out_dtype=BF16, out_mc=DRAM)

    def forward(self, record=None):
        lg = VerifyMS.forward(self, record)
        if os.environ.get("EPMS_HOSTAM", "0") == "1":
            self._lg = lg
            return lg
        self.argmax_dev(lg)
        return lg

    # ---- tokens on the mesh: per-card masked argmax + max (in the trace), merged on the host
    def argmax_dev(self, lg):
        """lg: [1,1,M,V/n] per card (the vocab shard) -> (argmax, max) per card, recorded inside the trace."""
        n = self.N
        if self._am_mask is None:
            V = lg.shape[-1] * n
            mk = torch.zeros(1, 1, 1, V)
            mk[..., W.VOCAB:] = -1e30
            self._am_mask = ttnn.from_torch(mk, dtype=F32, layout=ttnn.TILE_LAYOUT, device=self.dev,
                                            mesh_mapper=ttnn.ShardTensorToMesh(self.dev, dim=3))
        x = ttnn.add(lg if lg.dtype == F32 else ttnn.typecast(lg, F32), self._am_mask)
        self._am = (ttnn.argmax(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), dim=-1), ttnn.max(x, dim=-1))
        self._w1 = lg.shape[-1]
        return self._am

    def tokens_ms(self):
        n, M = self.N, self.S * self.R
        # the per-card reads below go through the card's own queue, not ordered after a non-blocking mesh trace replay:
        # wait for the mesh first (ms_run2 replays with blocking=False; without this the rows are a pass stale)
        ttnn.synchronize_device(self.dev)
        if os.environ.get("EPMS_HOSTAM", "0") == "1":   # debug: the whole logits to the host (VerifyEP.run's rule)
            lg = torch.cat([ttnn.to_torch(t).float().reshape(-1, t.shape[-1])[:M] for t in ttnn.get_device_tensors(self._lg)], -1)[:, :W.VOCAB]
            out = lg.argmax(-1).tolist()
            return [out[s * self.R:(s + 1) * self.R] for s in range(self.S)]
        ams = [ttnn.to_torch(t).reshape(-1)[:M].long() for t in ttnn.get_device_tensors(self._am[0])]
        mxs = [ttnn.to_torch(t).float().reshape(-1)[:M] for t in ttnn.get_device_tensors(self._am[1])]
        out = []
        for r in range(M):
            best, bi = None, None
            for c in range(n):
                vv = float(mxs[c][r])
                if best is None or vv > best:
                    best, bi = vv, c * self._w1 + int(ams[c][r])
            out.append(bi)
        return [out[s * self.R:(s + 1) * self.R] for s in range(self.S)]
