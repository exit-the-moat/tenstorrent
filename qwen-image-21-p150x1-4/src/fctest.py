import sys, torch, ttnn
sys.path.insert(0, "/opt/ep3/qi21/edit")
from qi21_tt import open_dev, to_t
dev = open_dev()
N, P = 8160, 4224
for dt in (ttnn.bfloat8_b, ttnn.bfloat16):
    k = torch.randn(1, 32, N, 128); kp = torch.randn(1, 32, P, 128)
    tk = ttnn.from_torch(k, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev); tkp = ttnn.from_torch(kp, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
    z = ttnn.from_torch(torch.zeros(1, 32, N, 128), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
    KB = ttnn.concat([z, tkp], dim=2)
    ref = to_t(ttnn.concat([tk, tkp], dim=2)).float()
    ttnn.fill_cache(KB, tk, 0)
    got = to_t(KB).float()
    d = (got - ref).abs()
    print(dt, "fill_cache max diff", float(d.max()), "rows bad", int((d.amax(dim=(0, 1, 3)) > 1e-3).sum()), "first bad row", int((d.amax(dim=(0, 1, 3)) > 1e-3).nonzero()[0]) if (d > 1e-3).any() else -1, flush=True)
    # per-head check
    print("  bad heads", [h for h in range(32) if float(d[0, h].max()) > 1e-3][:8], flush=True)
ttnn.close_mesh_device(dev)
