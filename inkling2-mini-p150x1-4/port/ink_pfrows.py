"""ink2 prefill goal (revised targets): PrefillRows = the batched prefill on the EP mesh with the chunk's rows split
over the cards for every row-local op (one model, no copies).
- The hidden state between the ops lives row-sharded: card c holds rows [c R, (c + 1) R) of the chunk (R = M / N,
  M rounded to 32 N). The row-local ops (attention-residual reads, controllers, norms, residual adds, the layer
  prologue) run on R rows per card: the replicated part of a chunk shrinks by N.
- Attention stays by heads on the full chunk (today's EP path): its input rows are gathered (all_gather, rows), its
  wo partials summed as today (_allred) and the sum partitioned back to rows (mesh_partition) after the attention
  conv (the 4-tap token conv runs on the full rows: its history stays consistent on every card).
- MoE stays EP by expert owner on the full chunk: the normed rows are gathered, the partials summed (_allred), the
  MLP conv runs on the full rows, then the rows are partitioned.
- The chunk's last-token logits / records / drafter taps gather the rows first.
Values: the same ops on the same rows as Prefill (the gathers / partitions only move rows), so the result should
equal today's EP path (gate: pf_gate / NIAH / 16 greedy tokens vs INK_PF_ROWS=0)."""
import os
import torch
import ttnn
import ink_w as W
from ink_prefill import Prefill, BF16, F32, TILE, RM


class PrefillRows(Prefill):
    def __init__(self, m):
        super().__init__(m)
        self.N = self._nmesh()
        assert self.N > 1, "PrefillRows is the mesh path"
        import ink_tp as TP
        self._topo = TP.TOPO

    # ---- row moves
    def _gat(self, x):
        """[1,1,R,H] per card (row shards) -> [1,1,M,H] on every card (card order = row order)."""
        return ttnn.all_gather(x, 2, topology=self._topo)

    def _part(self, x):
        """[1,1,M,H] replicated (the same on every card) -> card c's rows [c R, (c + 1) R)."""
        return ttnn.mesh_partition(x, 2)

    def _host_rows(self, x):
        return self.m.host(self._gat(x))

    def _full(self, fn, *a, **k):
        """run fn with self.M = the full chunk (attention, MoE, convs see all rows); self.M = R otherwise."""
        self.M = self.Mf
        try:
            return fn(*a, **k)
        finally:
            self.M = self.Rr

    # ---- one visit
    def layer(self, v, l, h, blocks, mlist):
        d = self.d
        Ld = self.m.L[l]
        cv = self.m.conv[v]
        boundary = l % W.NBLK == 0
        self._block_in = h
        self._tick("l_pre")
        if Ld["local"]:
            a = h if Ld["aq"] is None else self.attn_res(Ld["aq"], blocks + [h])[0]
            self._tick("l_ares_att")
            if mlist is None:
                xq = xk = xv = self.wnorm(a, Ld["norm_in"])
            else:
                cq, ck, cv_ = (self.controller(Ld["ctl_q"], a, mlist[0]), self.controller(Ld["ctl_k"], a, mlist[1]),
                               self.controller(Ld["ctl_v"], a, mlist[2]))
                self._tick("l_ctl_att")
                xq, xk, xv = self.wnorm(cq, Ld["norm_in"]), self.wnorm(ck, Ld["norm_in"]), self.wnorm(cv_, Ld["norm_in"])
            self._tick("l_norm_att")
        else:
            if Ld["aq"] is None:
                aq = ak = av = h
            else:
                aq, ak, av = self.attn_res(Ld["aq"], blocks + [h])
            self._tick("l_ares_att")
            if mlist is not None:
                aq = self.controller(Ld["ctl_q"], aq, mlist[0])
                ak = self.controller(Ld["ctl_k"], ak, mlist[1])
                av = self.controller(Ld["ctl_v"], av, mlist[2])
                self._tick("l_ctl_att")
            xq, xk, xv = self.wnorm(aq, Ld["norm_q"]), self.wnorm(ak, Ld["norm_k"]), self.wnorm(av, Ld["norm_v"])
            self._tick("l_norm_att")
        # rows -> the full chunk for the attention by heads (one gather per distinct input)
        gq = self._gat(xq)
        gk = gq if xk is xq else self._gat(xk)
        gv = gq if xv is xq else (gk if xv is xk else self._gat(xv))
        self._tick("r_gather_att")
        ao = self._full(self.attention, v, Ld, gq, gk, gv, cv)        # [1,1,M,H] summed over the cards (replicated)
        self._tick("l_att_rest")
        ao = d.bf(self._full(self.conv, cv["attn"], ao, Ld["attnconv"]))
        self._tick("l_conv_att")
        ao = self._part(ao)
        self._tick("r_part_att")
        hs = d.f32(ao)
        lblocks = blocks + [h] if boundary else blocks
        if not boundary:
            hs = ttnn.add(d.f32(h), hs)
        resid = hs
        self._tick("l_resid1")
        mi = self.attn_res(Ld["mq"], lblocks + [hs])[0]
        self._tick("l_ares_mlp")
        if mlist is not None:
            mi = self.controller(Ld["ctl_mlp"], mi, mlist[3])
            self._tick("l_ctl_mlp")
        xm = self.wnorm(mi, Ld["norm_mlp"])
        self._tick("l_norm_mlp")
        xg = self._gat(xm)
        self._tick("r_gather_mlp")
        mo = self._full(self.moe, l, xg)                               # full rows, summed over the cards
        self._tick("l_moe_rest")
        mo = d.bf(self._full(self.conv, cv["mlp"], mo, Ld["mlpconv"]))
        self._tick("l_conv_mlp")
        mo = self._part(mo)
        self._tick("r_part_mlp")
        out = d.bf(ttnn.add(resid, d.f32(mo)))
        self._tick("l_resid2")
        return out

    def chunk(self, toks, record=None, all_logits=False):
        m, d = self.m, self.d
        self.n = len(toks)
        q = 32 * self.N
        self.M = M = max(q, -(-self.n // q) * q)
        self.Mf, self.Rr = M, M // self.N
        self.p0 = m.pos
        self._rc, self._keep, self._stk, self._rf = {}, [], {}, {}
        self._shm = None
        self._taps = []
        emb = torch.zeros(1, 1, M, W.H)
        emb[0, 0, :self.n] = torch.stack([m.emb_sl[int(t)] for t in toks]).float()
        x = self._part(d.up(emb, BF16))
        self.idx = __import__('ink_prefill').LazyIdx(self)   # full-chunk index tables, built only when read (ink2 S140)
        self.M = self.Rr                                               # row-local ops: R rows per card
        h = self.wnorm(x, m.embed_norm)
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
            mlist = self.attn_res(m.msg_q[l - W.LOOP0], prev_blocks + [prev_h]) if p > 0 else None
            h = self.layer(v, l, h, blocks, mlist)
            if l % W.NBLK == 0:
                blocks.append(self._block_in)
            if record is not None:
                record.append(self._host_rows(h).float().reshape(M, W.H)[:self.n])
            if getattr(self, "tap_out", None) is not None and v in (4, 22, 40):
                self._taps.append(self._host_rows(h).float().reshape(M, W.H)[:self.n].bfloat16())
        fin = self.attn_res(m.out_q, blocks + [h])[0]
        fin = self._gat(self.wnorm(fin, m.final_norm))
        self.M = M
        if getattr(self, "tap_out", None) is not None:
            self._taps.append(self.m.host(fin).float().reshape(M, W.H)[:self.n].bfloat16())
            self.tap_out.append(torch.stack(self._taps, 1))
            self._taps = []
        if record is not None:
            record.append(self.m.host(fin).float().reshape(M, W.H)[:self.n])
        if all_logits:
            lg = self.m.host(self.mmw(fin, m.head, F32)).float().reshape(M, -1)[:self.n, :W.VOCAB]
        else:
            last = ttnn.to_layout(ttnn.slice(ttnn.to_layout(fin, RM), (0, 0, self.n - 1, 0), (1, 1, self.n, W.H)), TILE)
            lg = self.m.host(self.mmw(last, m.head, F32)).float().reshape(-1)[:W.VOCAB]
        m.pos += self.n
        return torch.tanh(lg / W.SOFTCAP) * W.SOFTCAP
