# flash1 TP step 0: open both cards as a (1,2) mesh with FABRIC_1D, all-reduce a 2560-vector (all-gather + sum),
# check it, time it traced, close cleanly.
import time, torch, ttnn
from models.tt_transformers.tt.ccl import TT_CCL

ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), l1_small_size=32768, trace_region_size=64 << 20)
print("mesh", mesh.shape, mesh.get_num_devices(), flush=True)
ccl = TT_CCL(mesh)
x = torch.randn(2, 1, 1, 2560)
t = ttnn.from_torch(x.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))          # device c holds x[c]


def allreduce(t):
    g = ttnn.experimental.all_gather_async(t, persistent_output_buffer=None, dim=1,
                                           multi_device_global_semaphore=ccl.get_and_cycle_ag_semaphore_handles(1),
                                           num_links=1, cluster_axis=1, topology=ttnn.Topology.Linear,
                                           memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                           barrier_semaphore=ccl.get_and_cycle_barrier_semaphore_handle(1))
    return ttnn.sum(g, dim=1, keepdim=True)


r = allreduce(t)
outs = [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(r)]
ref = x.sum(0).float()
for i, o in enumerate(outs):
    print(f"device {i}: max |allreduce - ref| {(o.reshape(-1) - ref.reshape(-1).to(torch.bfloat16).float()).abs().max():.4f}", flush=True)
allreduce(t); ttnn.synchronize_device(mesh)
tid = ttnn.begin_trace_capture(mesh, cq_id=0)
for _ in range(20):
    allreduce(t)
ttnn.end_trace_capture(mesh, tid, cq_id=0)
ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
t0 = time.time()
for _ in range(5):
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
ttnn.synchronize_device(mesh)
print(f"all-reduce (gather + sum) of 2560 bf16, traced: {(time.time()-t0)/100*1e6:.1f} us", flush=True)
ttnn.release_trace(mesh, tid)
ttnn.close_mesh_device(mesh)
ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("TP_SMOKE_DONE", flush=True)
