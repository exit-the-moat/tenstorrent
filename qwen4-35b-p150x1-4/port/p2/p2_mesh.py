# P2-prep: single-card mesh without the flash_tp MeshCtx (it forces FABRIC_1D, which needs 2 chips).
import ttnn

class MC:
    def __init__(self, trace_mb=64):
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        self.mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=32768, trace_region_size=trace_mb << 20)

    def rep(self, t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, cache=None):
        return ttnn.as_tensor(t.contiguous(), dtype=dtype, layout=layout, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))

    def close(self):
        ttnn.close_mesh_device(self.mesh)
