#!/usr/bin/env python3
"""loa-qi21 gate: Qwen3-VL vision tower on the card vs the CPU fp32 transformers module (merged + deepstack)."""
import sys, time, torch, ttnn
sys.path.insert(0, "/opt/ep3/qi21/edit")
from PIL import Image
from refs_tt import RefPrep, calc_dims
from qi21_tt import open_dev
from vis_tt import VisTT
R = int(sys.argv[1]); paths = sys.argv[2:]
p = RefPrep()
pcc = lambda a, b: float(torch.corrcoef(torch.stack([a.flatten().float(), b.flatten().float()]))[0, 1])
dev = open_dev()
try:
    vt = VisTT(dev, p.vis())
    for path in paths:
        img = Image.open(path).convert("RGBA"); iw, ih = calc_dims(R, *img.size)
        rs = p.ip.resize(img, width=iw, height=ih); w = Image.new("RGB", rs.size, (255, 255, 255)); w.paste(rs, mask=rs.getchannel("A"))
        pv = p.proc.image_processor(images=[w], return_tensors="pt")
        t0 = time.time()
        with torch.no_grad():
            o = p.vis()(pv["pixel_values"].float(), grid_thw=pv["image_grid_thw"])
        tc = time.time() - t0
        ref_m = o.pooler_output if not isinstance(o.pooler_output, (list, tuple)) else torch.cat(list(o.pooler_output))
        for rep in range(2):
            t0 = time.time(); m, d = vt(pv["pixel_values"], pv["image_grid_thw"]); tt_ = time.time() - t0
        print(f"{path.split('/')[-1]} {iw}x{ih}: merged pcc {pcc(m, ref_m):.6f} rel {float((m-ref_m).norm()/ref_m.norm()):.4f} deep "
              f"{[round(pcc(a, b), 6) for a, b in zip(d, o.deepstack_features)]} card {tt_:.2f}s cpu {tc:.1f}s", flush=True)
finally:
    ttnn.close_mesh_device(dev)
print("DONE")
