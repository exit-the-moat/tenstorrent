"""ExpertMM4 cost model: fixed per call vs per slot. One layer's BsW only (no model load), traced.

For nslot in 1,2,4,8: capture one ExpertMM4 call (gu act=True, dn act=False) and replay it N times; per-call
ms = total/N. Fit per-slot marginal = (t8 - t1)/7. Prints EMMSCALE_DONE, writes /w/df2/df2_emm_scale.json.

D3c AROW (emm2): an 8-row section -- 8 per-row (gu, dn) calls vs one multi-row call each on the same weights and
the same A rows / ids. Bit-exact means every bf16 word equal (int16 bits, not just floats), then traced ms for both
forms per layer. EMM_MODE=multi runs only this section.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import ttnn

sys.path.insert(0, "/w")
sys.path.insert(0, "/w/model")

import flash_tp as ft               # noqa: E402
from fl_bsfp4 import load_bs, _emm  # noqa: E402
import flash_cfg as C               # noqa: E402

H, I = C.H, C.I
K = C.K
NREP = int(os.environ.get("NREP", "40"))
RD = int(os.environ.get("RD", "8"))


def bench(mc, emm, w, x_l1, ids, pw, act, nslot):
    t0 = time.time()
    emm(x_l1, w, ids, nslot, True, act=act) if act else emm(x_l1, w, ids, nslot, False)   # warm up the program cache
    ttnn.synchronize_device(mc.mesh)
    tid = ttnn.begin_trace_capture(mc.mesh, cq_id=0)
    o = emm(x_l1, w, ids, nslot, True, act=act) if act else emm(x_l1, w, ids, nslot, False)
    ttnn.end_trace_capture(mc.mesh, tid, cq_id=0)
    tcap = time.time() - t0
    ttnn.synchronize_device(mc.mesh)
    t0 = time.time()
    for _ in range(NREP):
        ttnn.execute_trace(mc.mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mc.mesh)
    dt = (time.time() - t0) / NREP * 1e3
    return dt, tcap, o


def bench_rows(mc, fn, nrep=NREP):
    """Trace one layer's expert work (fn) and replay it nrep times -> ms/call."""
    fn()
    ttnn.synchronize_device(mc.mesh)
    tid = ttnn.begin_trace_capture(mc.mesh, cq_id=0)
    fn()
    ttnn.end_trace_capture(mc.mesh, tid, cq_id=0)
    ttnn.synchronize_device(mc.mesh)
    t0 = time.time()
    for _ in range(nrep):
        ttnn.execute_trace(mc.mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mc.mesh)
    return (time.time() - t0) / nrep * 1e3


def multi_rows(mc, emm, gu, dn):
    """AROW: 8 per-row (gu, dn) calls vs one multi-row call each; bit-exact words, then traced ms."""
    rep = {}
    torch.manual_seed(0)
    x = torch.randn(1, 1, RD, H).to(torch.bfloat16)
    a = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mc.mesh, memory_config=ttnn.L1_MEMORY_CONFIG)
    idt = torch.randint(0, 256, (1, 1, 1, RD * K), dtype=torch.int32)
    ids = ttnn.from_torch(idt, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mc.mesh)

    refg, refd = [], []
    for r in range(RD):
        xr = ttnn.slice(a, [0, 0, r, 0], [1, 1, r + 1, H])
        sl = ttnn.slice(ids, [0, 0, 0, r * K], [1, 1, 1, (r + 1) * K])
        g = emm(xr, gu, sl, K, True, act=True)
        refg.append(ttnn.to_torch(g).reshape(K, -1))
        refd.append(ttnn.to_torch(emm(g, dn, sl, K, False)).reshape(K, -1))
    refg, refd = torch.cat(refg, 0), torch.cat(refd, 0)

    g = emm(a, gu, ids, K, True, act=True, nrow=RD)
    d = emm(g, dn, ids, K, False, nrow=RD)
    mg, md = ttnn.to_torch(g).reshape(RD * K, -1), ttnn.to_torch(d).reshape(RD * K, -1)
    gu_bits = int((refg.view(torch.int16) != mg.view(torch.int16)).sum())
    dn_bits = int((refd.view(torch.int16) != md.view(torch.int16)).sum())
    gu_fl = float((refg.float() - mg.float()).abs().max())
    dn_fl = float((refd.float() - md.float()).abs().max())
    bad_rows = [r for r in range(RD) if int((refg[r * K:(r + 1) * K].view(torch.int16)
                                            != mg[r * K:(r + 1) * K].view(torch.int16)).sum())]
    rep.update({"gu_int16_diffs": gu_bits, "dn_int16_diffs": dn_bits, "gu_max_float_diff": gu_fl, "dn_max_float_diff": dn_fl,
                "rows_with_gu_diffs": bad_rows, "bit_exact": bool(gu_bits == 0 and dn_bits == 0)})
    print("[em] bit-exact: gu %d int16 diffs (max|d| %.6g)  dn %d int16 diffs (max|d| %.6g)  -> %s"
          % (gu_bits, gu_fl, dn_bits, dn_fl, "BIT_EXACT" if rep["bit_exact"] else "DIFFERS"), flush=True)
    print("[em] rows with gate_up word diffs: %s" % bad_rows, flush=True)

    def per_row():
        for r in range(RD):
            xr = ttnn.slice(a, [0, 0, r, 0], [1, 1, r + 1, H])
            sl = ttnn.slice(ids, [0, 0, 0, r * K], [1, 1, 1, (r + 1) * K])
            gg = emm(xr, gu, sl, K, True, act=True)
            emm(gg, dn, sl, K, False)

    def multi():
        gg = emm(a, gu, ids, K, True, act=True, nrow=RD)
        emm(gg, dn, ids, K, False, nrow=RD)

    rep["per_row_ms"] = bench_rows(mc, per_row)
    rep["multi_ms"] = bench_rows(mc, multi)
    rep["saved_ms"] = rep["per_row_ms"] - rep["multi_ms"]
    print("[em] traced per layer: 8x(gu+dn) %.3f ms   multi-row (gu+dn) %.3f ms   saved %.3f ms  (x40 layers %.2f ms/step)"
          % (rep["per_row_ms"], rep["multi_ms"], rep["saved_ms"], rep["saved_ms"] * 40), flush=True)
    return rep


def main():
    mc = ft.MeshCtx()
    mode = os.environ.get("EMM_MODE", "all")
    rep = {}
    try:
        emm = _emm(mc.mesh)
        gu = load_bs(mc.mesh, 0, "gu")
        dn = load_bs(mc.mesh, 0, "dn")
        x = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mc.mesh, ttnn.L1_MEMORY_CONFIG)
        if mode in ("all", "scale"):
            for act, w, name in ((True, gu, "gu"), (False, dn, "dn")):
                rep[name] = {}
                for nslot in (1, 2, 4, 8):
                    ids = ttnn.from_torch(torch.zeros(1, 1, 1, nslot, dtype=torch.int32), dtype=ttnn.uint16,
                                          layout=ttnn.ROW_MAJOR_LAYOUT, device=mc.mesh)
                    dt, tcap, _ = bench(mc, emm, w, x, ids, None, act, nslot)
                    rep[name][nslot] = {"ms": dt, "capture_s": tcap}
                    print("[es] %s nslot=%d %.3f ms/call (capture %.2fs)" % (name, nslot, dt, tcap), flush=True)
                t1, t8 = rep[name][1]["ms"], rep[name][8]["ms"]
                rep[name]["fixed_ms"] = (8 * t1 - t8) / 7
                rep[name]["per_slot_ms"] = (t8 - t1) / 7
                print("[es] %s fixed %.3f ms + %.3f ms/slot" % (name, rep[name]["fixed_ms"], rep[name]["per_slot_ms"]), flush=True)
        if mode in ("all", "multi"):
            rep["multi"] = multi_rows(mc, emm, gu, dn)
        json.dump(rep, open("/w/df2/df2_emm_scale.json", "w"), indent=1)
        print("EMMSCALE_DONE", flush=True)
    finally:
        mc.close()


if __name__ == "__main__":
    main()
