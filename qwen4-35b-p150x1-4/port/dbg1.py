import sys, torch, ttnn
sys.path.insert(0,"/w/model")
import flash_card as fc
dev = ttnn.open_device(device_id=0)
m = fc.FlashModel(dev, layers=1)
gr = m.layers[0]["gra"]
e = m.embed[100].view(1,1,1,fc.H).expand(1,4,1,fc.H).contiguous()
h = ttnn.from_torch(e, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
print("h", h.shape, h.padded_shape)
hn = ttnn.multiply(ttnn.rms_norm(h, epsilon=fc.EPS), gr.nw); print("hn", hn.shape, hn.padded_shape)
mm = ttnn.matmul(hn, gr.wd); print("mm", mm.shape)
z = ttnn.sum(mm, dim=1, keepdim=True); print("z", z.shape, z.padded_shape)
r = ttnn.repeat(z, ttnn.Shape([1,4,1,1])); print("rep", r.shape)
ttnn.close_device(dev)
