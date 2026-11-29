"""ink2: ExpertMMV (bsfp4's M-row verify experts) with expert parallelism over a 1 x N mesh (section 13.6 step 2).

Card c runs em = (N, c, 1): the balanced owner table (bsfp4 S53, the same deterministic greedy on every card), so every
touched expert is read on exactly one card; with the routing weights w the kernel's combine gives card c's partial
y_c [1, 1, M, H] (own slots only, other slots weight 0). The cross-card sum is the M-row exchange (AGX XAG_M / XC_RB,
88a8cc8) folded into the conv residual, as the decode path's XC. One ProgramDescriptor per card per program
(M <= FUSED: one fused program; M = 8: gate_up, then down + combine) in a MeshProgramDescriptor."""
import os
import ttnn

from ink_emmv import ExpertMMV
from ink_ep import card_ranges, slot_range


class ExpertMMVEP(ExpertMMV):
    def __call__(self, x, gu, dn, ids, M, mid=None, out=None, kr=(0, 8), em=None, w=None, y=None):
        rngs = card_ranges(self.mesh)
        n = len(rngs)
        mid = mid if mid is not None else self._alloc(M, gu.NT, True)
        out = out if out is not None else self._alloc(M, dn.NT, False)
        if w is not None and y is None:
            y = self._yalloc(M, dn)
        descs = []
        self._run = lambda io, pd: descs.append((io, pd))
        try:
            mode = os.environ.get("INK_EMMV_EP_MODE", "kr")   # em: balanced expert owners; kr: the decode's slot split
            for c in range(n):
                if mode == "kr":   # card c = slots c*8/n .. (c+1)*8/n - 1 of every token (= ExpertMM4EP's slot_range: partials
                    # equal the decode EP's per-card combine, so the M-row sum is bitwise the decode's)
                    ExpertMMV.__call__(self, x, gu, dn, ids, M, mid=mid, out=out, kr=slot_range(c, n), w=w, y=y)
                else:
                    ExpertMMV.__call__(self, x, gu, dn, ids, M, mid=mid, out=out, kr=kr,
                                       em=(n, c, 1) if os.environ.get("INK_EMMV_EP_BAL", "1") == "1" else (n, c), w=w, y=y)
        finally:
            del self._run
        S = len(descs) // n
        for s in range(S):
            mpd = ttnn.MeshProgramDescriptor()
            for c, r in enumerate(rngs):
                mpd[r] = descs[c * S + s][1]
            ttnn.generic_op(descs[s][0], mpd)
        return (mid, out) if w is None else (mid, out, y)
