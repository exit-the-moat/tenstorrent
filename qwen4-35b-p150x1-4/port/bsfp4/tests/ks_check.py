"""bsfp4 S31: K-split fused vs KS=1 (full 8 slots and slots=(0, S)), rel error and which slot rows / column ranges differ."""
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
os.environ["INK_BSFP4_SLOTSYNC"] = "0"
rm0 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, W.K, 1, gu.NT * 16]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
ref = ttnn.to_torch(emm.fused(x, gu, dn, idt, W.K, mid=rm0)).float().reshape(W.K, -1)
rmid = ttnn.to_torch(rm0).float().reshape(W.K, -1)
for ks in [s.split(":") for s in os.environ.get("KSL", "2:2,3:2,3:1").split(",")]:
    os.environ["INK_BSFP4_KS1"], os.environ["INK_BSFP4_KS2"] = ks
    for S in (8, 2):
        mid = ttnn.allocate_tensor_on_device(ttnn.Shape([1, W.K, 1, gu.NT * 16]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, W.K, 1, dn.NT * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        emm.fused(x, gu, dn, idt, W.K, slots=(0, S), mid=mid, out=out)
        got = ttnn.to_torch(out).float().reshape(W.K, -1)[:S]
        r = ref[:S]
        rel = ((got - r).norm() / r.norm()).item()
        bad = [(s, t) for s in range(S) for t in range(r.shape[1] // 32) if not torch.allclose(got[s, 32 * t:32 * t + 32], r[s, 32 * t:32 * t + 32], rtol=0.02, atol=0.02 * r.abs().max().item())]
        gm = ttnn.to_torch(mid).float().reshape(W.K, -1)[:S]
        badp = [s_ * 36 + t for s_ in range(S) for t in range(36) if not torch.equal(gm[s_, 32*t:32*t+32], rmid[s_, 32*t:32*t+32])]
        print(f"KSC mid pairs differing: {len(badp)} {badp[:40]}", flush=True)
        rows = [round(((got[i] - r[i]).norm() / r[i].norm()).item(), 3) for i in range(S)]
        cols = [round(((got[:, 32*t:32*t+32] - r[:, 32*t:32*t+32]).norm() / r[:, 32*t:32*t+32].norm()).item(), 2) for t in range(0, r.shape[1] // 32, 9)]
        print(f"KSC ks {ks} slots {S}: rel {rel:.2e} rows {rows} cols/9 {cols}", flush=True)
ttnn.close_device(dev); print("KSC_DONE")
