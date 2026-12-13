"""AROW all-in-one gate 1 on layer-0 weights (no model load): stage A/B = one plain gate_up (act) + down call
(nrow 1); stage C/D = the single multi-row call pair (nrow RD); then 8 per-row calls vs one multi-row call for
int16 bit-exactness and traced ms for both forms. Prints at every step and syncs before each readback, so a hang
names its stage. Writes /w/df2/df2_emmrows_emm2.json, prints MINI_DONE."""
import json
import os
import sys
import time

import torch
import ttnn

sys.path.insert(0, "/w")
sys.path.insert(0, "/w/df2")      # last, so /w/model wins for fl_bsfp4/flash_tp (not df2's sandbox copy)
sys.path.insert(0, "/w/model")

import flash_tp as ft                # noqa: E402
from fl_bsfp4 import load_bs, _emm   # noqa: E402
import flash_cfg as C                # noqa: E402
import df2_emm_scale as S            # noqa: E402

H, I, K = C.H, C.I, C.K
RD = int(os.environ.get("RD", "8"))


def one(emm, gu, dn, x, ids, nrow, tag):
    t0 = time.time()
    g = emm(x, gu, ids, K, True, act=True, nrow=nrow)
    print("[mini] %s gu queued %.1fs" % (tag, time.time() - t0), flush=True)
    ttnn.synchronize_device(emm.mesh)
    print("[mini] %s gu synced %.1fs" % (tag, time.time() - t0), flush=True)
    t = ttnn.to_torch(g)
    print("[mini] %s gu read %s max %.4g %.1fs" % (tag, tuple(t.shape), float(t.float().abs().max()), time.time() - t0), flush=True)
    d = emm(g, dn, ids, K, False, nrow=nrow)
    ttnn.synchronize_device(emm.mesh)
    print("[mini] %s dn synced" % tag, flush=True)
    t = ttnn.to_torch(d)
    print("[mini] %s dn read %s max %.4g" % (tag, tuple(t.shape), float(t.float().abs().max())), flush=True)


def main():
    mc = ft.MeshCtx()
    rep = {}
    try:
        emm = _emm(mc.mesh)
        print("[mini] mesh up", flush=True)
        # card health: a trivial kernel + readback must complete before any ExpertMM4 run
        t0 = time.time()
        z = ttnn.add(ttnn.ones([1, 1, 32, 32], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mc.mesh),
                     ttnn.ones([1, 1, 32, 32], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mc.mesh))
        ttnn.synchronize_device(mc.mesh)
        print("[mini] ADD_OK %s %.2f" % (tuple(ttnn.to_torch(z).shape), time.time() - t0), flush=True)
        t0 = time.time()
        gu = load_bs(mc.mesh, 0, "gu")
        print("[mini] gu weights %.1fs" % (time.time() - t0), flush=True)
        dn = load_bs(mc.mesh, 0, "dn")
        print("[mini] dn weights %.1fs" % (time.time() - t0), flush=True)
        # stage A/B: plain call, A [1,1,1,H] L1
        x1 = ttnn.from_torch(torch.zeros(1, 1, 1, H).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             device=mc.mesh, memory_config=ttnn.L1_MEMORY_CONFIG)
        ids1 = ttnn.from_torch(torch.zeros(1, 1, 1, K, dtype=torch.int32), dtype=ttnn.uint16,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=mc.mesh)
        one(emm, gu, dn, x1, ids1, 1, "plain")
        if os.environ.get("PONLY", "0") != "0":
            print("PONLY_DONE", flush=True)
            return
        # stage C/D: multi-row, A [1,1,RD,H] L1, ids [1,1,1,RD*K]
        x8 = ttnn.from_torch(torch.zeros(1, 1, RD, H).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             device=mc.mesh, memory_config=ttnn.L1_MEMORY_CONFIG)
        ids8 = ttnn.from_torch(torch.zeros(1, 1, 1, RD * K, dtype=torch.int32), dtype=ttnn.uint16,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=mc.mesh)
        one(emm, gu, dn, x8, ids8, RD, "multi")
        # gate 1: bit-exactness + traced ms (8 per-row calls vs one multi-row call)
        rep["multi"] = S.multi_rows(mc, emm, gu, dn)
        json.dump(rep, open("/w/df2/df2_emmrows_emm2.json", "w"), indent=1)
        print("MINI_DONE", flush=True)
    finally:
        mc.close()


if __name__ == "__main__":
    main()
