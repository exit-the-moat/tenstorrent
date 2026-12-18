import torch, ttnn, sys
sys.path.insert(0, "/opt/ep3/qi21/edit")
from qi21_tt import open_dev, to_t
d = open_dev(); a = ttnn.from_torch(torch.ones(1,1,64,64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=d)
print("SMOKE", float(to_t(ttnn.add(a, a)).sum())); ttnn.close_mesh_device(d)
