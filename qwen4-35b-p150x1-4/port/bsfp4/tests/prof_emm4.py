"""zone profile of separate ExpertMM4 gate_up (act) and down calls (INK_BSFP4_DEFS=BS_ZONES)."""
import os, sys, torch, ttnn
sys.path.insert(0, "/w/model-bsfp4")
import ink_w as W
import ink_bsfp4 as B
torch.manual_seed(0)
dev = ttnn.open_device(device_id=0, l1_small_size=32768)
gu, dn = B.load(dev, 7, "gu"), B.load(dev, 7, "dn")
emm = B.ExpertMM4(dev)
up = lambda t, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT, m=ttnn.L1_MEMORY_CONFIG: ttnn.from_torch(t, dtype=dt, layout=lay, device=dev, memory_config=m)  # noqa: E731
ids = torch.randperm(W.E)[:W.K]
idt = up(ids.to(torch.int32).reshape(1, 1, 1, W.K), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
x = up(torch.randn(1, 1, 1, W.H).bfloat16())
for _ in range(5):
    a = emm.fused(x, gu, dn, idt, W.K) if os.environ.get("FUSED") else emm(x, gu, idt, W.K, True, act=os.environ.get("ACT", "1") == "1")
ttnn.synchronize_device(dev); ttnn.ReadDeviceProfiler(dev); ttnn.close_device(dev); print("PROF_DONE")
