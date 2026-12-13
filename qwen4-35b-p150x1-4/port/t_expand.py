# flash1: on-card expansion of QSA block ids (uint32 [1,1,S,512]) to token ids (4b + 0..3) for sparse_sdpa.
import time, torch, ttnn
dev = ttnn.open_device(device_id=0)
S = 1024
b = torch.randint(0, 65536, (1, 1, S, 512), dtype=torch.int64)
bt = ttnn.from_torch(b.to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
off = ttnn.from_torch(torch.arange(4).repeat(512).view(1, 1, 1, 2048).float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)


def expand(bt):
    f = ttnn.typecast(ttnn.to_layout(bt, ttnn.TILE_LAYOUT), ttnn.float32)
    f = ttnn.multiply(f, 4.0)
    f = ttnn.repeat_interleave(f, 4, dim=-1)
    f = ttnn.add(f, off)
    return ttnn.to_layout(ttnn.typecast(f, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)


try:
    o = expand(bt)
    got = ttnn.to_torch(o).to(torch.int64) & 0xFFFFFFFF
    ref = (b.unsqueeze(-1) * 4 + torch.arange(4)).reshape(1, 1, S, 2048)
    print("expand exact:", torch.equal(got.reshape(ref.shape), ref), flush=True)
    t0 = time.time()
    for _ in range(10):
        expand(bt)
    ttnn.synchronize_device(dev)
    print(f"expand {S} rows: {(time.time()-t0)/10*1e3:.2f} ms (eager)", flush=True)
except Exception as e:
    print("failed:", str(e)[:400], flush=True)
ttnn.close_device(dev)
