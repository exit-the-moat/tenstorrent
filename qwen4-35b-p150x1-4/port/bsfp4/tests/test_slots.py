"""bsfp4: ExpertMM4.fused(slots=(s0, s1)) per EP card share (N = 2 / 4 / 8 groups) into shared mid / out vs the full call
(1 card; the EP=4 inf: 2 slots per card leave phase-1 cores idle)."""
import os, sys, torch, ttnn
sys.path.insert(0, "/w/model-bsfp4")
import ink_w as W
import ink_bsfp4 as B
torch.manual_seed(0)
dev = ttnn.open_device(device_id=0, l1_small_size=32768)
gu, dn = B.load(dev, 7, "gu"), B.load(dev, 7, "dn")
emm = B.ExpertMM4(dev)
up = lambda t, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT, m=ttnn.L1_MEMORY_CONFIG: ttnn.from_torch(t, dtype=dt, layout=lay, device=dev, memory_config=m)  # noqa: E731
for trial in range(2):
    ids = torch.randperm(W.E)[:W.K]
    idt = up(ids.to(torch.int32).reshape(1, 1, 1, W.K), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
    x = up(torch.randn(1, 1, 1, W.H).bfloat16())
    ref = ttnn.to_torch(emm.fused(x, gu, dn, idt, W.K)).float().reshape(W.K, -1)
    for n in (2, 4, 8):
        if os.environ.get("SCRIB"):   # stale L1 like a card that never ran the full call: inf over the CB region
            junk = ttnn.from_torch(torch.full((1, 1, 32, 32 * 110 * int(os.environ.get("SCRIBT", "300"))), float("inf")).bfloat16(), dtype=ttnn.bfloat16,
                                   layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(junk)
        mid = ttnn.allocate_tensor_on_device(ttnn.Shape([1, W.K, 1, gu.NT * 16]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, W.K, 1, dn.NT * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        for c in range(n):
            emm.fused(x, gu, dn, idt, W.K, slots=(c * W.K // n, (c + 1) * W.K // n), mid=mid, out=out)
        got = ttnn.to_torch(out).float().reshape(W.K, -1)
        print(f"SLOTS trial {trial} N={n}: equal {bool(torch.equal(got, ref))} finite {bool(torch.isfinite(got).all())} "
              f"max abs {(got - ref).abs().max().item():.3e}", flush=True)
ttnn.close_device(dev); print("SLOTS_DONE")
