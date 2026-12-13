# flash1: host -> card upload paths for expert bytes (2.76 MB per expert, int32 pages [.,144]).
# Measures: both cards via the mesh write; card 0 only / card 1 only (per-device tensor views); both in parallel
# threads; card 0 -> card 1 over the direct links (all_gather, num_links 1/2); with 1 and with 2 command queues.
import os, sys, time, json, threading
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
from models.tt_transformers.tt.ccl import TT_CCL

PAGES = 4800                         # one expert (gate_up + down, bfp4 pages of 576 B)
NCQ = int(os.environ.get("NCQ", "1"))
ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), l1_small_size=32768, num_command_queues=NCQ)
ccl = TT_CCL(mesh)
rep = dict(ncq=NCQ, grid=str(mesh.compute_with_storage_grid_size()))
print("[pcie] grid", rep["grid"], flush=True)


def tm(f, n=3):
    f(); ttnn.synchronize_device(mesh)
    ts = []
    for _ in range(n):
        t0 = time.time(); f(); ttnn.synchronize_device(mesh); ts.append(time.time() - t0)
    return float(np.median(ts))


try:
    for NE in (1, 16, 100):
        P = PAGES * NE
        mb = P * 576 / 1e6
        part = torch.randint(-2**31, 2**31 - 1, (1, 1, P, 144), dtype=torch.int32)
        dev = ttnn.from_torch(torch.cat([part, part]), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                              mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
        host_both = ttnn.from_torch(torch.cat([part, part]), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
        host1 = ttnn.from_torch(part, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        views = ttnn.get_device_tensors(dev)
        r = dict(experts=NE, mb_per_card=round(mb, 1))
        t = tm(lambda: ttnn.copy_host_to_device_tensor(host_both, dev))
        r["both_mesh_s"] = round(t, 4); r["both_mesh_gbs_total"] = round(2 * mb / 1e3 / t, 2)
        for c in range(2):
            try:
                t = tm(lambda: ttnn.copy_host_to_device_tensor(host1, views[c]))
                r[f"card{c}_only_s"] = round(t, 4); r[f"card{c}_gbs"] = round(mb / 1e3 / t, 2)
            except Exception as e:
                r[f"card{c}_only_err"] = str(e)[:200]
        if "card0_only_s" in r and "card1_only_s" in r:
            def par():
                th = [threading.Thread(target=ttnn.copy_host_to_device_tensor, args=(host1, views[c])) for c in range(2)]
                [x.start() for x in th]; [x.join() for x in th]
            t = tm(par)
            r["both_threads_s"] = round(t, 4); r["both_threads_gbs_total"] = round(2 * mb / 1e3 / t, 2)
        # card 0 -> card 1 over the direct links: all_gather of the [P,144] shards (each card ends with both)
        for nl in (1, 2):
            try:
                def ag():
                    ttnn.experimental.all_gather_async(dev, persistent_output_buffer=None, dim=1,
                                                       multi_device_global_semaphore=ccl.get_and_cycle_ag_semaphore_handles(1),
                                                       num_links=nl, cluster_axis=1, topology=ttnn.Topology.Linear,
                                                       memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                                       barrier_semaphore=ccl.get_and_cycle_barrier_semaphore_handle(1))
                t = tm(ag)
                r[f"allgather_links{nl}_s"] = round(t, 4); r[f"allgather_links{nl}_gbs_per_dir"] = round(mb / 1e3 / t, 2)
            except Exception as e:
                r[f"allgather_links{nl}_err"] = str(e)[:200]
        if NCQ == 2:
            try:
                t = tm(lambda: ttnn.copy_host_to_device_tensor(host_both, dev, cq_id=1))
                r["both_mesh_cq1_s"] = round(t, 4)
            except Exception as e:
                r["cq1_err"] = str(e)[:200]
        print("[pcie]", json.dumps(r), flush=True)
        rep[f"n{NE}"] = r
        del dev, host_both, host1, views
    json.dump(rep, open(f"/out/pcie_ncq{NCQ}.json", "w"), indent=1)
finally:
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("PCIE_DONE", flush=True)
