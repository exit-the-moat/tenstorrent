# flash1: traced dense segments for the prefill (experiment, FLASH_TRACE_DENSE=1).
# For full chunks (valid == C) the dense part of every GDN layer (attention Gated Residual, GDN in sub-blocks,
# all-reduce, inject, MLP Gated Residual, shared expert) is captured once per (layer, session) and replayed from a
# persistent input buffer; the routed experts (BlockMoE, host-planned shapes) and the QSA layers stay eager.
# Buffers that live across replays are allocated before the first capture (rope tables, the hyper-state input).
import os, time
import torch
import ttnn

from flash_card import H, HC
from flash_long import gr_rows, inject_rows
from flash_tp_moe2 import TPPrefillB


class TPPrefillT(TPPrefillB):
    def __init__(self, model):
        super().__init__(model)
        self.traces = {}
        self.hbuf = {}
        self.rope = {}
        self.stats["traced"] = 0
        self.stats["captured"] = 0

    def _rope_bufs(self, start, C):
        mdl, mc = self.m, self.mc
        c_ = mdl.cos_all[start:start + C].view(1, 1, C, 64).to(torch.bfloat16)
        s_ = mdl.sin_all[start:start + C].view(1, 1, C, 64).to(torch.bfloat16)
        if C not in self.rope:
            self.rope[C] = (mc.rep(c_), mc.rep(s_))
        else:
            hr = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mc.mesh))
            ttnn.copy_host_to_device_tensor(hr(c_), self.rope[C][0]); ttnn.copy_host_to_device_tensor(hr(s_), self.rope[C][1])
        return self.rope[C]

    def _body(self, lay, hb, C):
        mc = self.mc
        x, injb = gr_rows(lay["gra"], hb)
        o = self._gdn(lay["mix"], x, C, C)
        h2 = inject_rows(hb, injb, mc.allreduce(o))
        xm, injm = gr_rows(lay["grm"], h2)
        return h2, xm, injm, lay["shared"](xm)

    def _dense(self, L, lay, h, s, start, valid, C, cos, sin):
        if lay["type"] != "linear_attention" or valid != C or C != self.m.chunk_rows:
            return super()._dense(L, lay, h, s, start, valid, C, cos, sin)
        mc = self.mc
        if C not in self.hbuf:
            self.hbuf[C] = ttnn.zeros([1, HC, C, H], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mc.mesh)
        hb = self.hbuf[C]
        key = (L, s, C)
        tr = self.traces.get(key)
        if tr is None:
            if key not in getattr(self, "_warm", set()):          # first time: eager (programs, caches), no capture
                self._warm = getattr(self, "_warm", set()) | {key}
                return super()._dense(L, lay, h, s, start, valid, C, cos, sin)
            ttnn.copy(h, hb)
            tid = ttnn.begin_trace_capture(mc.mesh, cq_id=0)
            outs = self._body(lay, hb, C)
            ttnn.end_trace_capture(mc.mesh, tid, cq_id=0)
            self.traces[key] = (tid, outs)
            self.stats["captured"] += 1
            ttnn.execute_trace(mc.mesh, tid, cq_id=0, blocking=False)   # capture only records: run it once now
            return outs
        ttnn.copy(h, hb)
        ttnn.execute_trace(mc.mesh, tr[0], cq_id=0, blocking=False)
        self.stats["traced"] += 1
        return tr[1]
