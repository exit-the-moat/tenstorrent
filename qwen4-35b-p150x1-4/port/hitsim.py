# flash1: expert-hit statistics and offline cache simulation from CPU-reference routing traces.
# routing.pt: list per seq of dict(ids=int16 [T,L,K], w=fp16 [T,L,K]).
# Reports: routing skew per layer; traffic hit rate (share of the T*L*K expert selections served from the card)
# for static (frequency profile, cross-validated), LRU and decayed-LFU caches at several slot budgets.
import sys, json, math, collections
import torch

R = torch.load(sys.argv[1])

L = R[0]["ids"].shape[1]; K = R[0]["ids"].shape[2]; E = 512
out = {}

def counts(seqs):
    c = torch.zeros(L, E, dtype=torch.float64)
    for r in seqs:
        ids = r["ids"].long()
        for l in range(L):
            c[l] += torch.bincount(ids[:, l].reshape(-1), minlength=E).double()
    return c

allc = counts(R)
tot = allc.sum(1, keepdim=True)
p = allc / tot
ent = -(p.clamp_min(1e-12).log() * p).sum(1) / math.log(E)  # normalised entropy (1 = uniform)
srt = p.sort(1, descending=True).values.cumsum(1)
skew = {f"top{n}": [round(srt[l, n - 1].item(), 3) for l in range(L)] for n in (32, 64, 128, 256, 384)}
out["tokens"] = int(sum(r["ids"].shape[0] for r in R))
out["entropy_norm_mean"] = round(ent.mean().item(), 4)
out["share_of_traffic_by_top_n_experts_mean"] = {k: round(sum(v) / L, 3) for k, v in skew.items()}
out["share_top256_per_layer"] = skew["top256"]
out["never_used_experts_per_layer"] = [(allc[l] == 0).sum().item() for l in range(L)]

# static placement, 2-fold cross-validation over sequences (profile on one half, measure on the other)
idx = list(range(len(R)))
A = [R[i] for i in idx[0::2]]; B = [R[i] for i in idx[1::2]]
cA, cB = counts(A), counts(B)
def static_hit(profile, test_counts, slots):
    hit = 0.0
    for l in range(L):
        top = profile[l].argsort(descending=True)[:slots]
        hit += test_counts[l, top].sum().item()
    return hit / test_counts.sum().item()
fr = [0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
out["static_xval"] = {f: round((static_hit(cA, cB, int(E * f)) + static_hit(cB, cA, int(E * f))) / 2, 4) for f in fr}
out["static_oracle"] = {f: round(static_hit(allc, allc, int(E * f)), 4) for f in fr}

def stream(seqs):
    for r in seqs:
        for t in range(r["ids"].shape[0]):
            yield r["ids"][t].long()   # [L,K]

def sim_lru(slots):
    caches = [collections.OrderedDict() for _ in range(L)]
    hit = n = 0
    for tok in stream(R):
        for l in range(L):
            c = caches[l]
            for e in tok[l].tolist():
                n += 1
                if e in c:
                    hit += 1; c.move_to_end(e)
                else:
                    c[e] = 1
                    if len(c) > slots: c.popitem(last=False)
    return hit / n

def sim_lfu(slots, decay=0.999, swaps_per_token=4, warm=None):
    # Strata-style: decayed hit score per expert; misses are served by the CPU (not admitted immediately);
    # between tokens at most `swaps_per_token` promotions per layer where the best non-resident beats the
    # weakest resident by 10 %. Start from a warm profile (static) if given, else empty.
    score = torch.zeros(L, E, dtype=torch.float64)
    res = torch.zeros(L, E, dtype=torch.bool)
    if warm is not None:
        for l in range(L):
            res[l, warm[l].argsort(descending=True)[:slots]] = True
            score[l] = warm[l] / warm[l].sum() * 50
    hit = n = 0; swaps = 0
    for tok in stream(R):
        sel = torch.zeros(L, E, dtype=torch.bool); sel.scatter_(1, tok, True)
        hit += (sel & res).sum().item(); n += L * K
        score.mul_(decay); score += sel.double()
        for l in range(L):
            if res[l].sum() < slots:
                need = slots - int(res[l].sum())
                cand = (score[l] * (~res[l])).argsort(descending=True)[:min(need, swaps_per_token)]
                res[l, cand] = True; swaps += len(cand); continue
            for _ in range(swaps_per_token):
                nr = torch.where(res[l], torch.full_like(score[l], -1), score[l])
                rs = torch.where(res[l], score[l], torch.full_like(score[l], 1e30))
                b, w = nr.argmax(), rs.argmin()
                if nr[b] > rs[w] * 1.1 + 0.05:
                    res[l, b] = True; res[l, w] = False; swaps += 1
                else:
                    break
    return hit / n, swaps / out["tokens"]

out["lru"] = {}
out["lfu_cold"] = {}
out["lfu_warm_xval"] = {}
for f in (0.4, 0.6, 0.8):
    s = int(E * f)
    out["lru"][f] = round(sim_lru(s), 4)
    h, sw = sim_lfu(s)
    out["lfu_cold"][f] = dict(hit=round(h, 4), swaps_per_token_all_layers=round(sw, 2))
    h, sw = sim_lfu(s, warm=cA)   # warm from half A (partly in-sample)
    out["lfu_warm_xval"][f] = dict(hit=round(h, 4), swaps_per_token_all_layers=round(sw, 2))
    print(f, out["lru"][f], out["lfu_cold"][f], out["lfu_warm_xval"][f], flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("share_top256_per_layer", "never_used_experts_per_layer")}, indent=1))
print("HITSIM_DONE")
