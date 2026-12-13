# flash1: vectorised n-gram ids / batched reads == the row-by-row path (CPU only, no card).
import sys, time, random
import numpy as np, torch
sys.path.insert(0, "/w/model"); sys.path.insert(0, "/w")
import flash_card as fc
print("EOS", fc.EOS, flush=True)
p1, p2 = fc.HostPLE(1), fc.HostPLE(1)
r = random.Random(0)
toks = [r.randrange(0, 240000) for _ in range(5000)]
for i in r.sample(range(5000), 40):
    toks[i] = fc.EOS
toks[0] = fc.EOS; toks[1023] = fc.EOS; toks[1024] = fc.EOS
ok = True
st = 0
for C in (1, 2, 3, 1018, 1024, 1024, 928):
    ch = toks[st:st + C]; st += C
    a = []
    for t in ch:
        p1.hist.append(int(t)); a.extend(p1.ngram_ids())
    b = p2.ngram_ids_batch(ch)
    same = np.array_equal(np.array(a, np.int64), b)
    ok &= same
    print("chunk", C, "ids equal", same, flush=True)
ids = np.array(a[:4096], np.int64)
t0 = time.time(); x = p1.fetch_rows(ids.tolist()); t1 = time.time(); y = p2.fetch_rows_fast(ids); t2 = time.time()
print("rows equal", torch.equal(x, y), f"old {t1-t0:.3f}s fast {t2-t1:.3f}s", flush=True)
p3 = fc.HostPLE(1)
big = toks[:1024] * 8
t0 = time.time(); p3.ngram_ids_batch(big); print(f"ids 8192 tokens: {time.time()-t0:.3f}s", flush=True)
p4 = fc.HostPLE(1)
t0 = time.time(); e = p4.embed_rows_batch(big[:1024]); print(f"embed_rows_batch 1024: {time.time()-t0:.3f}s", flush=True)
print("PLE_IDS_OK" if ok else "PLE_IDS_FAIL", flush=True)
