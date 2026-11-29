# SPDX-License-Identifier: Apache-2.0
"""ep5 tp4 QWEN36_OPPROF=1: per-op device time of the EAGER prefill chunks (dev profiling only).

Every outermost ttnn FastOperation call made while `active` is bracketed by ttnn.synchronize_device, so its wall time
is (close to) its device time incl. dispatch. Aggregated per (op name, nearest qwen36 caller file:function). The sync
per op removes the host/device overlap, so the sum is an upper bound of the device time; it shows the split, not the
throughput. Never active during a trace capture (the model only turns it on around eager full chunks)."""
import json
import os
import sys
import time

import ttnn

active = False
mesh = None
_depth = 0
stats = {}  # (op, caller) -> [count, seconds]
_wall = [0.0, 0]  # chunk wall seconds, chunks


def _caller():
    f = sys._getframe(2)
    while f is not None:
        fn = f.f_code.co_filename
        if "/qwen36/" in fn and not fn.endswith("opprof.py"):
            return fn.split("/qwen36/")[-1] + ":" + f.f_code.co_name
        f = f.f_back
    return "?"


def install():
    from ttnn.decorators import FastOperation

    if getattr(FastOperation, "_opprof", False):
        return
    orig = FastOperation.__call__

    def call(self, *a, **k):
        global _depth
        if not active or _depth > 0 or mesh is None:
            return orig(self, *a, **k)
        _depth += 1
        try:
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            r = orig(self, *a, **k)
            ttnn.synchronize_device(mesh)
            dt = time.perf_counter() - t0
        finally:
            _depth -= 1
        key = (self.python_fully_qualified_name, _caller())
        s = stats.setdefault(key, [0, 0.0])
        s[0] += 1
        s[1] += dt
        return r

    FastOperation.__call__ = call
    FastOperation._opprof = True


def chunk_done(wall):
    _wall[0] += wall
    _wall[1] += 1


def dump(tag):
    tot = sum(v[1] for v in stats.values())
    rows = sorted(((k[0], k[1], v[0], v[1]) for k, v in stats.items()), key=lambda r: -r[3])
    out = {"tag": tag, "chunks": _wall[1], "chunk_wall_s": round(_wall[0], 4), "op_sum_s": round(tot, 4),
           "rows": [{"op": r[0], "caller": r[1], "n": r[2], "s": round(r[3], 5)} for r in rows]}
    p = os.path.join(os.environ.get("QWEN36_OPPROF_DIR", "/stats"), f"opprof-{tag}.json")
    with open(p, "w") as fh:
        json.dump(out, fh, indent=1)
    stats.clear()
    _wall[0], _wall[1] = 0.0, 0
    return p
