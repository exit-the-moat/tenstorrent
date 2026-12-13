# flash1: the PLE layer's finish for a prefill chunk on the cards (HostPLE.finish_rows moved onto the card).
# Input from the host: the chunk's n-gram rows (the table is on the NVMe; its rows count as input) and the 9-row conv
# history. Out: the new hyper state on the cards; the host gets back only the last 9 rows of the conv history.
# Per hyper row j (no 4-D permutes, they pad the 4-wide dim to a tile):
#   key = gnorm(emb @ kp)_j, q = gnorm(h_j), gate = signed sqrt of <key, q> / sqrt(H), gv = sigmoid(gate) * (emb @ vp)
#   gvn = gnorm(gv); conv = sum_k hist[3k : 3k + C] * w_k (dilation 3, kernel 4, 9 history rows); h_j += gv + silu(conv)
import math
import numpy as np
import torch
import ttnn

from flash_card import EPS, H, HC, ckc


class DevPLE:
    def __init__(self, model):
        self.m = model; self.mc = mc = model.mc
        ple = model.ples[0]
        b = lambda v: mc.rep(v.view(1, 1, 1, H).to(torch.bfloat16))
        self.wk = [b(1.0 + ple.nk[j * H:(j + 1) * H]) for j in range(HC)]
        self.wq = [b(1.0 + ple.nq[j * H:(j + 1) * H]) for j in range(HC)]
        self.wc = [b(1.0 + ple.nc[j * H:(j + 1) * H]) for j in range(HC)]
        self.cw = [[b(ple.conv[j * H:(j + 1) * H, k]) for k in range(4)] for j in range(HC)]

    def __call__(self, s, emb, h, C, valid):
        """emb [C, H] fp32 host (rows >= valid zero), h [1,4,C,H] on the cards -> new h [1,4,C,H]."""
        mdl, mc = self.m, self.mc
        ple = mdl.ples[s]
        c = ckc()
        et = mc.rep(emb.view(1, 1, C, H).to(torch.bfloat16))
        kr = ttnn.matmul(et, mdl.ple_kp, compute_kernel_config=c)                     # [1,1,C,4H]
        vr = ttnn.matmul(et, mdl.ple_vp, compute_kernel_config=c)                     # [1,1,C,H]
        cb = ple.cbuf.view(9, HC, H).permute(1, 0, 2).contiguous().view(1, HC, 9, H).to(torch.bfloat16)
        cbt = mc.rep(cb, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        outs, newcb = [], []
        for j in range(HC):
            hj = ttnn.slice(h, [0, j, 0, 0], [1, j + 1, C, H])
            key = ttnn.multiply(ttnn.rms_norm(ttnn.slice(kr, [0, 0, 0, j * H], [1, 1, C, (j + 1) * H]), epsilon=EPS), self.wk[j])
            q = ttnn.multiply(ttnn.rms_norm(hj, epsilon=EPS), self.wq[j])
            g = ttnn.multiply(ttnn.sum(ttnn.multiply(key, q), dim=-1, keepdim=True), 1.0 / math.sqrt(H))      # [1,1,C,1]
            g = ttnn.multiply(ttnn.sign(g), ttnn.sqrt(ttnn.clamp(ttnn.abs(g), min=1e-6)))
            gv = ttnn.multiply(ttnn.sigmoid(g), vr)
            gvn = ttnn.multiply(ttnn.rms_norm(gv, epsilon=EPS), self.wc[j])
            hist = ttnn.concat([ttnn.slice(cbt, [0, j, 0, 0], [1, j + 1, 9, H]), ttnn.to_layout(gvn, ttnn.ROW_MAJOR_LAYOUT)], dim=2)
            conv = None
            for k in range(4):
                t = ttnn.multiply(ttnn.to_layout(ttnn.slice(hist, [0, 0, 3 * k, 0], [1, 1, 3 * k + C, H]), ttnn.TILE_LAYOUT), self.cw[j][k])
                conv = t if conv is None else ttnn.add(conv, t)
            outs.append(ttnn.add(hj, ttnn.add(gv, ttnn.silu(conv))))
            newcb.append(ttnn.slice(hist, [0, 0, valid, 0], [1, 1, valid + 9, H]))
        hn = ttnn.concat(outs, dim=1)
        nc = torch.stack([mc.host0(t).float().reshape(9, H) for t in newcb], dim=1)                       # [9, 4, H]
        ple.cbuf = nc.reshape(9, HC * H)
        return hn
