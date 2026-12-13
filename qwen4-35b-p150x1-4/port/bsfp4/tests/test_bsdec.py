"""BsDec vs the host dequant (W.experts) for 8 experts of a layer (gu and dn): exact BF8 match rate, max abs / rel error,
PCC; and vs the host BF8 rounding of the same dequant; traced time of decoding all 128 experts."""
import os, sys, time, torch, ttnn
sys.path.insert(0, "/w/model-bsfp4")
os.environ.setdefault("INK_BSFP4_NOCACHE", "0")
import ink_w as W
import ink_bsfp4 as B
from ink_bsdec import BsDec
dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=64 * 1024 * 1024)
L = int(os.environ.get("LAYER", "7"))
ids = [3, 17, 40, 64, 77, 90, 101, 127]
bd = BsDec(dev)
ref_gu, ref_dn = W.experts(L, ids)            # gate_up [e, 2I, H], down [e, H, I]
for which, ref in (("gu", ref_gu.transpose(1, 2)), ("dn", ref_dn.transpose(1, 2))):   # -> [e, K, N]
    w = B.load(dev, L, which)
    out = bd(w, ids)
    got = ttnn.to_torch(ttnn.slice(out, (0, 0, 0, 0), (1, len(ids), w.K, w.N))).float()[0]
    r = ref.float()[:, :w.K, :w.N]
    hb = ttnn.to_torch(ttnn.from_torch(r.reshape(1, len(ids), w.K, w.N), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).float()[0]
    pcc = torch.corrcoef(torch.stack([got.flatten(), r.flatten()]))[0, 1].item()
    print(f"BSDEC {which} K {w.K} N {w.N}: pcc {pcc:.6f}  rel {((got - r).norm() / r.norm()).item():.3e}  "
          f"max abs {(got - r).abs().max().item():.3e}  |  vs host BF8: equal {(got == hb).float().mean().item()*100:.3f} %  "
          f"rel {((got - hb).norm() / hb.norm()).item():.3e}  | host BF8 vs ref rel {((hb - r).norm() / r.norm()).item():.3e}", flush=True)
    allids = list(range(128))
    fn = lambda: bd(w, allids)  # noqa: E731
    fn(); ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(3):
        fn()
    ttnn.synchronize_device(dev)
    print(f"BSDEC {which} all 128 experts: {(time.perf_counter() - t0) / 3 * 1e3:.2f} ms", flush=True)
ttnn.close_device(dev)
print("BSDEC_DONE")
