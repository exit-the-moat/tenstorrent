"""D3b patch: richer DFlash tap capture in the 1-card target decode forward.

Replaces the D3a capture (mixed input of the tap layer itself, one layer early) with per-tap
candidates, all host-side values, device work gated by FLASH_TAPS (default off):

  a  = mixed attention input of layer tap+1  (state after layer tap, the du.py "+1" point)
  p  = mixed attention input of layer tap    (the D3a capture; off-by-one candidate)
  h4 = the 4-stream layer input of layer tap+1 [4,2048] (for host-side RMSNorm reductions)
  c  = attention output of layer tap          (post-mix output candidate)
  m  = mlp mixed input of layer tap

Run on the host:  python3 /opt/qwen4/df2/patch_d3b.py
"""
import sys

P = "/opt/qwen4/df2/flash_card.py"
s = open(P).read()

OLD1 = """        per = []
        self.last_taps = {}
        prev_x = None
        for L, lay in enumerate(self.layers):
"""
NEW1 = """        per = []
        self.last_taps = {}
        for L, lay in enumerate(self.layers):
"""

OLD2 = """            if prev_x is not None and (L - 1) in self.taps:
                self.last_taps[L - 1] = self._host_row(prev_x).numpy().copy()
            x, injb = lay["gra"](h)
            prev_x = x if self.taps else None
"""
NEW2 = """            h4 = None
            if self.taps and ((L - 1) in self.taps or L in self.taps):
                h4 = self._host_row(h).numpy().copy().reshape(HC, H)   # 4-stream layer input
            x, injb = lay["gra"](h)
            if self.taps:
                if (L - 1) in self.taps:     # mixed attn input of layer L = "a" for tap L-1
                    d = self.last_taps.setdefault(L - 1, {})
                    d["a"] = self._host_row(x).numpy().copy()
                    d["h4"] = h4
                if L in self.taps:           # mixed attn input of layer L itself = "p"
                    self.last_taps.setdefault(L, {})["p"] = self._host_row(x).numpy().copy()
"""

OLD3 = """            o = ttnn.reshape(o, (1, 1, 1, H))
            h = GatedResidual.inject(h, injb, o)
            xm, injm = lay["grm"](h)
"""
NEW3 = """            o = ttnn.reshape(o, (1, 1, 1, H))
            if self.taps and L in self.taps:   # attention output of the tap layer = "c"
                self.last_taps.setdefault(L, {})["c"] = self._host_row(o).numpy().copy()
            h = GatedResidual.inject(h, injb, o)
            xm, injm = lay["grm"](h)
            if self.taps and L in self.taps:   # mlp mixed input of the tap layer = "m"
                self.last_taps.setdefault(L, {})["m"] = self._host_row(xm).numpy().copy()
"""

for old, new in ((OLD1, NEW1), (OLD2, NEW2), (OLD3, NEW3)):
    if s.count(old) != 1:
        print("PATCH FAIL: anchor count %d for %r" % (s.count(old), old[:60]))
        sys.exit(1)
    s = s.replace(old, new)
open(P, "w").write(s)
print("PATCHED", P)
