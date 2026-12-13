# flash1: prefill parts vs their one-row decode counterparts on layer 0 (random inputs): Gated Residual rows,
# GDN chunk vs recurrent, grouped MoE prefill vs the decode pool path.
import os, sys, numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_stage as fs
from flash_long import LongRunner, gr_rows
from flash_card import H, HC, ckc
C, NV = 128, 64
counts = np.load("/out/ref_c1/counts.npy")
order = {L: [int(e) for e in np.argsort(-counts[L], kind="stable")] for L in range(48)}
dev = ttnn.open_device(device_id=0, l1_small_size=32768)
st = fs.Stage(dev, 0, 1, placement=order, qsa=dict(sessions=2, max_ctx=4096, kv_fmt="bf16", chunk=C), auto_slots=True, counts_warm=counts)
os.environ["FLASH_DRAM_GB"] = "12"
run = LongRunner(st)
lay = st.layers[0]
pc = lambda a, b: torch.corrcoef(torch.stack([a.flatten().float(), b.flatten().float()]))[0, 1].item()
torch.manual_seed(0)
hh = (torch.randn(1, HC, C, H) * 0.3).to(torch.bfloat16)
h = ttnn.from_torch(hh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
x, inj = gr_rows(lay["gra"], h)
xr = ttnn.to_torch(x).float()[0, 0]
ir = ttnn.to_torch(inj).float()[0]
x1, i1 = [], []
for r in [0, 5, 63]:
    hr = ttnn.from_torch(hh[:, :, r:r + 1].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    a, b = lay["gra"](hr)
    print(f"[gr] row {r}: mixed pcc {pc(ttnn.to_torch(a).float().reshape(-1), xr[r]):.5f}, inject pcc {pc(ttnn.to_torch(b).float()[0, :, 0], ir[:, r]):.5f}", flush=True)
# GDN: chunk vs recurrent
g = lay["mix"]
xx = (torch.randn(1, C, H) * 0.3).to(torch.bfloat16)
run.use_session(1); run.reset(1)
g._chunk_inplace_state = True
oc = ttnn.to_torch(g.forward(ttnn.from_torch(xx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev), mode="chunk", valid_len=NV)).float()[0]
run.use_session(0); run.reset(0)
orr = []
for r in range(NV):
    o = g.forward(ttnn.from_torch(xx[:, r:r + 1].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev), mode="recurrent")
    orr.append(ttnn.to_torch(o).float().reshape(-1))
orr = torch.stack(orr)
print(f"[gdn] chunk vs recurrent: row0 {pc(oc[0], orr[0]):.5f}, row10 {pc(oc[10], orr[10]):.5f}, row63 {pc(oc[63], orr[63]):.5f}, all {pc(oc[:NV], orr):.5f}", flush=True)
st0 = ttnn.to_torch(lay["states"][0][0]).float(); st1 = ttnn.to_torch(lay["states"][1][0]).float()
print(f"[gdn] final state pcc chunk vs recurrent {pc(st0, st1):.5f}", flush=True)
# MoE prefill vs decode path
xm = (torch.randn(1, 1, C, H) * 0.3).to(torch.bfloat16)
xmt = ttnn.from_torch(xm, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
mp = ttnn.to_torch(run._moe(0, xmt, NV, C)).float()[0, 0]
for r in [0, 7, 40, 63]:
    xr1 = ttnn.from_torch(xm[:, :, r:r + 1].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    md = ttnn.to_torch(run._moe(0, xr1, 1, 1)).float().reshape(-1)
    print(f"[moe] row {r}: prefill vs decode pcc {pc(mp[r], md):.5f}", flush=True)
print(f"[moe] rows past valid all zero: {bool((mp[NV:] == 0).all())}", flush=True)
ttnn.close_device(dev)
