"""pb35 lever Q4_DEV3: the PLE finish (flash_card.HostPLE.finish) as ttnn ops on the card, so one trace covers a token.

Shapes (one decode row): pk [1,1,1,HC*H] (key_raw, ROW_MAJOR), pv [1,1,1,H] (value), hrm [1,HC,1,H] (residual).
Output: [1,HC,1,H] = hrm + gv + silu(conv), written by the caller into ple_buf.
cbuf: 9 persistent [1,HC,1,H] device tensors, a static shift register. The taps sit at fixed rows 0, 3, 6 and the
current row, so the history needs no position index. Taps are read before the shift copies (program order).
"""
import math

import torch
import ttnn

from flash_card import H, HC, EPS

_printed = [False]


class DevPLEFinish:
    def __init__(self, mc, ple):
        self.mc, self.mesh = mc, mc.mesh
        rep = lambda t: mc.rep(t.to(torch.bfloat16).contiguous(), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.gk = rep((1.0 + ple.nk.float()).reshape(1, HC, 1, H))     # gnorm gamma = 1 + w
        self.gq = rep((1.0 + ple.nq.float()).reshape(1, HC, 1, H))
        self.gc = rep((1.0 + ple.nc.float()).reshape(1, HC, 1, H))
        self.w = [rep(ple.conv[:, k].float().reshape(1, HC, 1, H)) for k in range(4)]   # taps at rows 0,3,6,9
        self.cb = [rep(torch.zeros(1, HC, 1, H)) for _ in range(9)]

    def _host(self, t):
        return ttnn.from_torch(t.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))

    def load_cbuf(self, cbuf):
        """cbuf: host torch [9, HC*H]. Outside the trace only."""
        for i in range(9):
            ttnn.copy_host_to_device_tensor(self._host(cbuf[i].reshape(1, HC, 1, H)), self.cb[i])

    def read_cbuf(self):
        return torch.stack([self.mc.host0(t).float().reshape(-1) for t in self.cb])

    def finish(self, pk, pv, hrm):
        if not _printed[0]:
            _printed[0] = True
            print("[LEVER DEV3 active]", flush=True)
        key = ttnn.rms_norm(ttnn.to_layout(ttnn.reshape(pk, (1, HC, 1, H)), ttnn.TILE_LAYOUT), epsilon=EPS)
        key = ttnn.multiply(key, self.gk)
        hr = ttnn.to_layout(hrm, ttnn.TILE_LAYOUT)
        q = ttnn.multiply(ttnn.rms_norm(hr, epsilon=EPS), self.gq)
        g = ttnn.sum(ttnn.multiply(key, q), dim=3, keepdim=True)                       # [1,HC,1,1]
        g = ttnn.multiply(g, 1.0 / math.sqrt(H))
        g = ttnn.multiply(ttnn.sign(g), ttnn.sqrt(ttnn.clamp(ttnn.abs(g), min=1e-6)))
        vt = ttnn.to_layout(ttnn.reshape(pv, (1, 1, 1, H)), ttnn.TILE_LAYOUT)
        gv = ttnn.multiply(ttnn.sigmoid(g), vt)                                        # [1,HC,1,H]
        gvn = ttnn.multiply(ttnn.rms_norm(gv, epsilon=EPS), self.gc)
        cb, w = self.cb, self.w
        conv = ttnn.add(ttnn.add(ttnn.multiply(cb[0], w[0]), ttnn.multiply(cb[3], w[1])),
                        ttnn.add(ttnn.multiply(cb[6], w[2]), ttnn.multiply(gvn, w[3])))
        out = ttnn.add(hr, ttnn.add(gv, ttnn.silu(conv)))
        for i in range(8):                                                             # shift: cb[i] <- cb[i+1]
            ttnn.copy(cb[i + 1], cb[i])
        ttnn.copy(gvn, cb[8])
        return out

    def finish_tile(self, pk, pv, hr):
        """Q4_PLE_OVL: TILE-direct finish (pk [1,1,1,HC*H], pv [1,1,1,H], hr [1,HC,1,H] all TILE) -- bit-identical
        to finish() while dropping the 6 RM<->TILE layout conversions."""
        if not _printed[0]:
            _printed[0] = True
            print("[LEVER DEV3 active]", flush=True)
        key = ttnn.multiply(ttnn.rms_norm(ttnn.reshape(pk, (1, HC, 1, H)), epsilon=EPS), self.gk)
        q = ttnn.multiply(ttnn.rms_norm(hr, epsilon=EPS), self.gq)
        g = ttnn.multiply(ttnn.sum(ttnn.multiply(key, q), dim=3, keepdim=True), 1.0 / math.sqrt(H))
        g = ttnn.multiply(ttnn.sign(g), ttnn.sqrt(ttnn.clamp(ttnn.abs(g), min=1e-6)))
        gv = ttnn.multiply(ttnn.sigmoid(g), pv)
        gvn = ttnn.multiply(ttnn.rms_norm(gv, epsilon=EPS), self.gc)
        cb, w = self.cb, self.w
        conv = ttnn.add(ttnn.add(ttnn.multiply(cb[0], w[0]), ttnn.multiply(cb[3], w[1])),
                        ttnn.add(ttnn.multiply(cb[6], w[2]), ttnn.multiply(gvn, w[3])))
        out = ttnn.add(hr, ttnn.add(gv, ttnn.silu(conv)))
        for i in range(8):
            ttnn.copy(cb[i + 1], cb[i])
        ttnn.copy(gvn, cb[8])
        return out
