"""ink2: open / close the 1 x N mesh (FABRIC_1D: FABRIC_1D_RING hung the cards in Ep5)."""
import os
import ttnn
from ink_open import dev_kw, pf_trace_mb


def open_mesh(n=None):
    n = n or int(os.environ.get("INK_TP", "2"))
    if n > 1:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    return ttnn.open_mesh_device(ttnn.MeshShape(1, n), l1_small_size=32768,
                                 trace_region_size=pf_trace_mb() * 1024 * 1024, **dev_kw(mesh=n > 1))


def close_mesh(mesh):
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
