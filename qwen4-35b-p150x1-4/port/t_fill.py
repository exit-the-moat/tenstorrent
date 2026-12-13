# flash1: (1) can an expert slot of a bfp4 pool be overwritten in place (fill_cache on dim 0)?
# (2) how fast are small host->device writes with prebuilt host tensors?
import time, torch, ttnn
dev = ttnn.open_device(device_id=0)
S, Kd, N = 4, 2560, 1280
pool = ttnn.from_torch(torch.randn(S, 1, Kd, N, dtype=torch.bfloat16), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev)
new = torch.randn(1, 1, Kd, N, dtype=torch.bfloat16)
newq = ttnn.to_torch(ttnn.from_torch(new, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev))
before = ttnn.to_torch(pool)
stage = ttnn.from_torch(new, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev)
for name, fn in [("fill_cache", lambda: ttnn.fill_cache(pool, stage, 2))]:
    try:
        fn(); ttnn.synchronize_device(dev)
        after = ttnn.to_torch(pool)
        ok2 = torch.equal(after[2:3], newq); oko = torch.equal(after[[0, 1, 3]], before[[0, 1, 3]])
        print(f"{name}: slot2 == new {ok2}, others unchanged {oko}", flush=True)
        t = time.time()
        for _ in range(20):
            hs = ttnn.from_torch(new, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
            ttnn.copy_host_to_device_tensor(hs, stage); fn()
        ttnn.synchronize_device(dev); print(f"{name}: host pack + upload + fill {(time.time()-t)/20*1e3:.2f} ms", flush=True)
        hs = ttnn.from_torch(new, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
        t = time.time()
        for _ in range(20):
            ttnn.copy_host_to_device_tensor(hs, stage); fn()
        ttnn.synchronize_device(dev); print(f"{name}: upload (prepacked) + fill {(time.time()-t)/20*1e3:.2f} ms", flush=True)
    except Exception as e:
        print(f"{name} failed: {str(e)[:300]}", flush=True)
# view [S,1,K,N] as [1,S,K,N] without data movement?
v = ttnn.reshape(pool, (1, S, Kd, N))
print("reshape view same buffer:", v.buffer_address() == pool.buffer_address(), flush=True)
# small writes
idx_dev = ttnn.from_torch(torch.zeros(1, 1, 1, 10, dtype=torch.int32), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
w_dev = ttnn.from_torch(torch.zeros(1, 10, 1, 1, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
w_rm = ttnn.from_torch(torch.zeros(1, 10, 1, 1, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
def tm(f, n=200):
    t = time.time()
    for _ in range(n): f()
    return (time.time() - t) / n * 1e6
print("from_torch idx uint16 RM host:", tm(lambda: ttnn.from_torch(torch.zeros(1,1,1,10,dtype=torch.int32), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT)), "us")
print("from_torch w bf16 TILE host:", tm(lambda: ttnn.from_torch(torch.zeros(1,10,1,1,dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)), "us")
print("from_torch w bf16 RM host:", tm(lambda: ttnn.from_torch(torch.zeros(1,10,1,1,dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)), "us")
hi = ttnn.from_torch(torch.zeros(1,1,1,10,dtype=torch.int32), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT)
hw = ttnn.from_torch(torch.zeros(1,10,1,1,dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
print("copy idx:", tm(lambda: ttnn.copy_host_to_device_tensor(hi, idx_dev)), "us")
print("copy w tile:", tm(lambda: ttnn.copy_host_to_device_tensor(hw, w_dev)), "us")
x = torch.zeros(1,1,1,10,dtype=torch.int32); hb = ttnn.from_torch(x, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
x[0,0,0,3] = 7
print("borrowed int32 host tensor sees in-place change:", int(ttnn.to_torch(hb)[0,0,0,3]) == 7)
ttnn.close_device(dev)
print("FILL_DONE")
