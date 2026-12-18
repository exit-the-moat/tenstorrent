import json, sys, time
sys.path.insert(0, "/opt/ep3/qi21/edit")
from refs_tt import RefPrep
C = json.load(open("/opt/ep3/qi21/edit/cases.json")); p = RefPrep()
for c in sys.argv[1:]:
    for im in C[c]["images"]:
        t0 = time.time(); d = p.prep(im, C[c].get("ref_resolution", 1024)); print(c, im, d["size"], d["vis_s"], d["vae_s"], round(time.time()-t0, 1), flush=True)
