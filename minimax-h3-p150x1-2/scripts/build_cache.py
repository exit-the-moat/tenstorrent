import sys, time, torch, ttnn
sys.path.insert(0, "/mnt/nvme/h3/pylib")
from h3_common import StWeights
from models.tt_dit.models.transformers.minimax_h3.transformer_h3 import H3Transformer
torch.set_num_threads(6)
dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=32768)
try:
    t0 = time.time()
    m = H3Transformer(dev, StWeights("transformer"), "/mnt/nvme/h3/cache/dit", nblocks=int(sys.argv[1]) if len(sys.argv) > 1 else 50)
    print("CACHE_OK", time.time() - t0, flush=True)
    print(ttnn.get_memory_view(dev, ttnn.BufferType.DRAM) if hasattr(ttnn, "get_memory_view") else "", flush=True)
finally:
    ttnn.close_mesh_device(dev)
