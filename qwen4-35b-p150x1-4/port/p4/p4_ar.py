# P4: ttnn.all_reduce of one [1,2048] combine vector (padded to a tile [32,2048]) over the mesh; PCC vs host sum; us (trace median).
import os, sys, json, time as _t
import numpy as np, torch, ttnn
N, LINKS = int(os.environ["N"]), int(os.environ.get("LINKS", "1"))
TOPO = {"LIN": ttnn.Topology.Linear, "RING": ttnn.Topology.Ring}[os.environ.get("TOPO", "LIN")]
ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
m = ttnn.open_mesh_device(ttnn.MeshShape(1, N), l1_small_size=32768, trace_region_size=64 << 20)
sync = lambda: ttnn.synchronize_device(m)
torch.manual_seed(7)
xs = torch.randn(N, 1, 32, 2048).to(torch.bfloat16)
x = ttnn.from_torch(xs, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=m,
                    mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))
call = lambda: ttnn.all_reduce(x, num_links=LINKS, topology=TOPO)
y = call(); sync()
got = ttnn.to_torch(ttnn.get_device_tensors(y)[0]).float()[0, 0, 0]
want = xs.float()[:, 0, 0].sum(0)
pcc = float(torch.corrcoef(torch.stack([got.double(), want.double()]))[0, 1])
def ttime(fn, n=50):
    fn(); sync()
    tid = ttnn.begin_trace_capture(m, cq_id=0)
    for _ in range(n):
        fn()
    ttnn.end_trace_capture(m, tid, cq_id=0)
    ts = []
    for _ in range(9):
        t0 = _t.time(); ttnn.execute_trace(m, tid, cq_id=0, blocking=False); sync(); ts.append(_t.time() - t0)
    ttnn.release_trace(m, tid)
    return round(float(np.median(ts)) / n * 1e6, 1)
us = ttime(call)
print("[p4-ar]", json.dumps(dict(N=N, LINKS=LINKS, TOPO=os.environ.get("TOPO", "LIN"), pcc=round(pcc, 6), us=us)), flush=True)
ttnn.close_mesh_device(m)
ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("[p4-ar] DONE", flush=True)
