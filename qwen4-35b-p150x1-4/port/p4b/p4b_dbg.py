# debug: raw gate/up matmul (act=False) and which gate/up pairing the act path uses
import os, sys, json
src = open("/w/model/p4b/p4b_test.py").read().split("res = dict")[0]
exec(src)
emm = B.ExpertMM4(m)
NTg = 2 * I // 32
gu, Wgu, _ = synth(11, 2 * I, H)
torch.manual_seed(5)
ids_t = torch.randperm(E)[:K].to(torch.int32); ids_l = ids_t.tolist()
idt = ttnn.from_torch(ids_t.view(1, 1, 1, K), dtype=ttnn.uint16, layout=RM, device=m)
x_t = torch.randn(1, 1, 1, H).bfloat16()
xt = ttnn.from_torch(x_t, dtype=ttnn.bfloat16, layout=TILE, device=m, memory_config=ttnn.L1_MEMORY_CONFIG)
ref = torch.stack([x_t.float().reshape(H) @ Wgu[e] for e in ids_l])   # [K, 1024]
raw = ttnn.to_torch(ttnn.get_device_tensors(emm(xt, gu, idt, K, True, act=False))[0]).float().reshape(K, -1)
print("raw shape", tuple(raw.shape), flush=True)
print("RAW pcc all", pcc(raw, ref), flush=True)
for t in range(0, 1024, 128):
    print("RAW block", t, round(pcc(raw[:, t:t+128], ref[:, t:t+128]), 5), flush=True)
# try pairings of the act output (rows 0..511) against raw-derived candidates
ya = ttnn.to_torch(ttnn.get_device_tensors(emm(xt, gu, idt, K, True, act=True))[0]).float().reshape(K, -1)
g1, u1 = ref.reshape(K, 16, 64)[:, :, :32], ref.reshape(K, 16, 64)[:, :, 32:]
cands = {
 "tile-interleave silu(g)*u": ((g1 * torch.sigmoid(g1)) * u1).reshape(K, -1),
 "contig silu(g[:512])*u[512:]": ((ref[:, :512] * torch.sigmoid(ref[:, :512])) * ref[:, 512:]).reshape(K, -1),
 "contig silu(u)*g": ((ref[:, 512:] * torch.sigmoid(ref[:, 512:])) * ref[:, :512]).reshape(K, -1),
 "raw first half (no act)": ref[:, :512],
}
for k, v in cands.items():
    print("CAND", k, round(min(pcc(ya[s], v[s]) for s in range(K)), 5), flush=True)
print("ya stats", float(ya.abs().max()), float(raw.abs().max()), flush=True)
print("DBG_DONE", flush=True)
