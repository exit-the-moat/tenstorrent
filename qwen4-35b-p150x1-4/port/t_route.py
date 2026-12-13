# flash1: on-card routing for the expert pool: top-10 of the router logits, softmax over the 10, expert -> slot
# remap and residency mask through a per-card lookup table, slot ids as uint16 indices for sparse_matmul.
import torch, ttnn
dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)
lg = torch.randn(1, 1, 1, 512) * 2
lg_t = ttnn.from_torch(lg, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
vals, idx = ttnn.topk(ttnn.typecast(lg_t, ttnn.bfloat16), k=10, dim=-1)
print("topk", vals.shape, idx.shape, idx.dtype, idx.layout, flush=True)
ri = torch.topk(lg.to(torch.bfloat16).float(), 10).indices.reshape(-1)
di = ttnn.to_torch(idx).to(torch.int64).reshape(-1)
print("topk idx match", sorted(ri.tolist()) == sorted(di.tolist()), flush=True)
w = ttnn.softmax(ttnn.typecast(vals, ttnn.float32), dim=-1)
# table: slot id (as float) and resident mask, per expert
slot = torch.full((512,), 0.0); mask = torch.zeros(512)
for e in range(0, 512, 2):
    slot[e] = (e // 2) % 200; mask[e] = 1.0 if e // 2 < 200 else 0.0
tab = torch.zeros(512, 32); tab[:, 0] = slot; tab[:, 1] = mask
tab_t = ttnn.from_torch(tab.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
idx_rm = ttnn.to_layout(idx, ttnn.ROW_MAJOR_LAYOUT)
try:
    idx32 = ttnn.typecast(idx_rm, ttnn.uint32) if idx_rm.dtype != ttnn.uint32 else idx_rm
except Exception as e:
    print("typecast idx->u32 failed", str(e)[:200]); idx32 = idx_rm
emb = ttnn.embedding(ttnn.reshape(idx32, (1, 10)), tab_t, layout=ttnn.TILE_LAYOUT)   # [1, 10, 32]
eh = ttnn.to_torch(emb).float().reshape(10, 32)
ok = all(eh[i, 0] == slot[di[i]] and eh[i, 1] == mask[di[i]] for i in range(10))
print("embedding lookup ok", ok, flush=True)
sl = ttnn.slice(emb, [0, 0, 0], [1, 10, 1])
for target in (ttnn.uint16, ttnn.uint32):
    try:
        u = ttnn.typecast(ttnn.reshape(sl, (1, 1, 1, 10)), target)
        u = ttnn.to_layout(u, ttnn.ROW_MAJOR_LAYOUT)
        print("typecast bf16->", target, ttnn.to_torch(u).reshape(-1).tolist(), "expected", [int(slot[d]) for d in di], flush=True)
    except Exception as e:
        print("typecast", target, "failed", str(e)[:200], flush=True)
ttnn.close_device(dev)
