#!/usr/bin/env python3
"""img21 edit: time the prefix pass for the 10-input job under QI21_PCHUNK / QI21_PSDPA variants (refs from the cache)."""
import json, os, sys, time, torch
sys.path.insert(0, "/opt/ep3/qi21/edit")
from refs_tt import RefPrep, HostProj, encode_refs
import ttnn
from qi21_tt import QI21, Cfg, open_dev
from enc_tt import EncTT
name = sys.argv[1]; variants = sys.argv[2].split("+")
F = dict(mm="minimal", swiglu_fused=True, act8=True, fuse_qk=True, qkv_split=True, att8=True, kv8=True, ln_fused=True, mm_tuned=True, mm_fid="LoFi", pfx_nomask=True)
J = {j["name"]: j for j in json.load(open("/mnt/nvme/qi21/edit/edit_jobs.json"))["jobs"]}[name]
prep = RefPrep(); hp = HostProj()
dev = open_dev()
try:
    enc = EncTT(dev, "/models/qwen-image-2.1")
    refs = [prep.prep(p.strip(), 1024, need_vis=True) for p in J["images"].split(",")]
    e, ipm = encode_refs(enc, J["prompt"], refs); jt = hp.joint(e, ipm, refs)
    enc.unload()
    m = QI21(dev, "/models/qwen-image-2.1", Cfg(**F))
    for v in variants:
        for kv_ in v.split(","):
            if "=" in kv_: k, val = kv_.split("="); os.environ[k] = val
        for rep in range(2):
            t0 = time.time(); m.prefix_joint(jt["xj"], jt["pos3"], jt["limit"]); ttnn.synchronize_device(dev); dt = time.time() - t0
            print(f"[{v}] rep{rep}: prefix {dt:.2f}s (upload {m.upload_s} masks {m.mask_s} compute {m.prefix_compute_s}) S {jt['S']}", flush=True)
            for k_, v_ in m.kv: ttnn.deallocate(k_); ttnn.deallocate(v_)
            m.kv = []
finally:
    ttnn.close_mesh_device(dev)
