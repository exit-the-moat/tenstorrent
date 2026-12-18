import torch, ttnn, time
from qi21_tt import open_dev
d = open_dev()
a = ttnn.from_torch(torch.randn(1,1,2048,2048,dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=d)
t0=time.time(); 
for i in range(20): b = ttnn.matmul(a, a)
ttnn.synchronize_device(d); print("HEALTH_OK", round(time.time()-t0,3), float(ttnn.to_torch(b).float().abs().mean()))
ttnn.close_mesh_device(d)
