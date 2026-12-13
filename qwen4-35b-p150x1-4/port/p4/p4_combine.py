# P4 host combine (no card): loads the per-card partials, assembles every unique slot, checks gate/up and down vs the
# torch reference, then the routed combine sum_j w_j * down[pos(id_j)] (what the all_reduce computes) vs the reference.
import sys, json, torch
# usage: p4_combine.py <tag> <partial file> [<partial file> ...]
tag = sys.argv[1]
parts = [torch.load(f) for f in sys.argv[2:]]
def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 6)
U = parts[0]["gu"]["ref"].shape[0]
res = {}
for name in ("gu", "dn"):
    full = {}
    for p in parts:
        full.update(p[name]["y"])
    got = torch.stack([full[u] for u in range(U)])
    res[name] = dict(slots=sorted(full.keys()), pcc=pcc(got, parts[0][name]["ref"]))
    res[name + "_got"] = got
rng = torch.Generator().manual_seed(9)
wts = torch.softmax(torch.randn(8, generator=rng), 0)
# routed slots: distinct ids -> pos = u; duplicate route (U=1) -> every slot maps to u 0
ids_u = None
dn_got, dn_ref = res["dn_got"], parts[0]["dn"]["ref"]
ids_t = parts[0]["ids"].long()
ids_pos = torch.searchsorted(torch.unique(ids_t), ids_t)
comb_got = (wts[:, None] * dn_got[ids_pos]).sum(0)
comb_ref = (wts[:, None] * dn_ref[ids_pos]).sum(0)
out = dict(tag=tag, cards=len(parts), U=U, gu_pcc=res["gu"]["pcc"], dn_pcc=res["dn"]["pcc"], combine_pcc=pcc(comb_got, comb_ref),
           slots_gu=res["gu"]["slots"], slots_dn=res["dn"]["slots"])
print("[p4-combine]", json.dumps(out))
