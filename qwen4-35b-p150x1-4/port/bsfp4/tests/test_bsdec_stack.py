"""BsDec output vs the cached BF8 prefill stack (l{L}.gu_all / dn_all) for 8 experts: exact match rate."""
import os, sys, torch, ttnn
sys.path.insert(0, "/w/model-bsfp4")
import ink_w as W
import ink_bsfp4 as B
from ink_bsdec import BsDec
from ink_tt import CACHE, dtname
dev = ttnn.open_device(device_id=0, l1_small_size=32768)
L = int(os.environ.get("LAYER", "7"))
ids = [3, 17, 40, 64, 77, 90, 101, 127]
bd = BsDec(dev)
for which, key in (("gu", "gu_all"), ("dn", "dn_all")):
    w = B.load(dev, L, which)
    out = bd(w, ids)
    got = ttnn.to_torch(ttnn.slice(out, (0, 0, 0, 0), (1, len(ids), w.K, w.N))).float()[0]
    fn = f"{CACHE}/l{L}.{key}.{dtname(ttnn.bfloat8_b)}"
    st = ttnn.as_tensor(torch.zeros(1), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, cache_file_name=fn)
    print("BSST stack shape", tuple(st.shape), flush=True)
    ref = torch.stack([ttnn.to_torch(ttnn.slice(st, (0, e, 0, 0), (1, e + 1, w.K, w.N))).float()[0, 0] for e in ids])
    print(f"BSST {which}: equal {(got == ref).float().mean().item()*100:.4f} %  max abs {(got - ref).abs().max().item():.3e}  rel {((got - ref).norm() / ref.norm()).item():.3e}", flush=True)
    ttnn.deallocate(st)
ttnn.close_device(dev)
print("BSST_DONE")
