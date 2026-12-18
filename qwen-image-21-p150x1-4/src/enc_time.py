#!/usr/bin/env python3
"""img21 edit: time the prompt encoder (+ host projections) for the 1 / 3 / 10-input jobs (refs from the cache)."""
import json, os, sys, time, torch
sys.path.insert(0, "/opt/ep3/qi21/edit")
import refs_tt
from refs_tt import RefPrep, HostProj, encode_refs, build_ids
import ttnn
from qi21_tt import open_dev
from enc_tt import EncTT
J = json.load(open("/mnt/nvme/qi21/edit/edit_jobs.json"))["jobs"]
prep = RefPrep(); hp = HostProj()
dev = open_dev()
try:
    enc = EncTT(dev, "/models/qwen-image-2.1")
    for j in J:
        refs = [prep.prep(p.strip(), 1024, need_vis=True) for p in j["images"].split(",")]
        for rep in range(2):
            t0 = time.time(); ids, ipm, pos = build_ids(enc.tok, j["prompt"], refs); t1 = time.time()
            e, ipm2 = encode_refs(enc, j["prompt"], refs); t2 = time.time()
            jt = hp.joint(e, ipm2, refs); t3 = time.time()
            print(f"{j['name']} rep{rep}: L {ids.shape[0]} build_ids {t1-t0:.2f}s encode {t2-t1:.2f}s hostproj {t3-t2:.2f}s S {jt['S']}", flush=True)
finally:
    ttnn.close_mesh_device(dev)
