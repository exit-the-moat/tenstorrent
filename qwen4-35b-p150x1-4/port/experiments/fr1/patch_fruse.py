"""fr1: apply the DF2_GDNFUSE wiring to fl_gdnq.py (decode) and flash_tp_spec.py (rollback restore)."""
import io
import sys

FR = "/opt/qwen4/fr"


def patch(path, old, new):
    s = io.open(path, encoding="utf-8").read()
    if new in s:
        print(f"[skip] {path}: already patched")
        return
    n = s.count(old)
    if n != 1:
        print(f"[FAIL] {path}: expected 1 occurrence, found {n}")
        sys.exit(1)
    io.open(path, "w", encoding="utf-8").write(s.replace(old, new))
    print(f"[ok] {path}")


# --- fl_gdnq.py: decode (R=1) goes through the same fused op as verify ------------------------------
patch(f"{FR}/fl_gdnq.py",
      '''def gdn_rows_q(g, q, x, snaps):
    """x [1, R, H] (consecutive rows of one session) -> [1, R, H]; state after row R-1 in place, after row r < R-1
    copied into snaps[r] (rec, conv). Same contract as fl_gdn2.gdn_rows."""
    w = g.weights''',
      '''def gdn_rows_q(g, q, x, snaps):
    """x [1, R, H] (consecutive rows of one session) -> [1, R, H]; state after row R-1 in place, after row r < R-1
    copied into snaps[r] (rec, conv). Same contract as fl_gdn2.gdn_rows."""
    if os.environ.get("DF2_GDNFUSE", "0") == "1" and x.shape[1] == 1:
        # DF2_GDNFUSE: the plain decode runs the SAME ttnn.transformer.fused_recurrent_gated_delta_rule as the
        # verify (one row), so decode and verify share the recurrence math (the qwen36 consistency rule).
        from fl_gdn2 import gdn_rows as _gdn_rows
        return _gdn_rows(g, x, [])
    w = g.weights''')

# --- flash_tp_spec.py: rollback rec state comes from the fused per-token tensor ----------------------
patch(f"{FR}/flash_tp_spec.py",
      '''        for L, snaps in self.snap.items():
            sr, sc = snaps[keep - 1]
            rec, conv = mdl.layers[L]["states"][0]
            if L in self.xwin:                           # conv state after row keep-1 = window rows keep .. keep+2
                xw = self.xwin[L]
                sc = ttnn.slice(xw, [0, keep, 0], [1, keep + 3, xw.shape[-1]])
            ttnn.copy(sr, rec); ttnn.copy(sc, conv)''',
      '''        fused = os.environ.get("DF2_GDNFUSE", "0") == "1"
        for L, snaps in self.snap.items():
            sr, sc = snaps[keep - 1]
            rec, conv = mdl.layers[L]["states"][0]
            if fused:
                fst = getattr(mdl.layers[L]["mix"], "_fused_states", None)
                if fst is not None:                      # rec state after row keep-1 = fused per-token row keep-1
                    shp = list(fst.shape)                # [1, R, nv, dk, dv]
                    sr = ttnn.reshape(ttnn.slice(fst, [0, keep - 1, 0, 0, 0], [1, keep] + shp[2:]),
                                      list(rec.shape))
                    if sr.dtype != rec.dtype:
                        sr = ttnn.typecast(sr, rec.dtype)
            if L in self.xwin:                           # conv state after row keep-1 = window rows keep .. keep+2
                xw = self.xwin[L]
                sc = ttnn.slice(xw, [0, keep, 0], [1, keep + 3, xw.shape[-1]])
            ttnn.copy(sr, rec); ttnn.copy(sc, conv)''')

print("PATCH_DONE")
