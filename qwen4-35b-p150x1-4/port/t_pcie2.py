# flash1: where the 3.1 GB/s per card host->card write cap comes from.
# a) time of the copy call itself vs until the card is done (host memcpy vs device pull)
# b) card 0 with two command queues at once (two halves, cq 0 and cq 1, issued back to back)
# c) page size: ROW_MAJOR rows of 576 B vs 2,304 B vs 9,216 B (same bytes)
import os, sys, time, json
import numpy as np, torch, ttnn

ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), l1_small_size=32768, num_command_queues=2)
rep = {}
MB = 276.5
try:
    for row in (144, 576, 2304):                       # int32 per row -> page 576 B, 2,304 B, 9,216 B
        P = int(MB * 1e6 / 4 / row)
        part = torch.randint(-2**31, 2**31 - 1, (1, 1, P, row), dtype=torch.int32)
        dev = ttnn.from_torch(torch.cat([part, part]), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                              mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
        host1 = ttnn.from_torch(part, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        v0 = ttnn.get_device_tensors(dev)[0]
        r = dict(page_bytes=row * 4)
        call, tot = [], []
        for _ in range(4):
            ttnn.synchronize_device(mesh)
            t0 = time.time(); ttnn.copy_host_to_device_tensor(host1, v0, cq_id=0); t1 = time.time()
            ttnn.synchronize_device(mesh); t2 = time.time()
            call.append(t1 - t0); tot.append(t2 - t0)
        r["card0_call_s"] = round(float(np.median(call[1:])), 4); r["card0_total_s"] = round(float(np.median(tot[1:])), 4)
        r["card0_gbs"] = round(part.numel() * 4 / 1e9 / r["card0_total_s"], 2)
        # two halves on two command queues
        half = part[:, :, : P // 2].contiguous()
        dA = ttnn.from_torch(torch.cat([half, half]), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                             mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
        dB = ttnn.from_torch(torch.cat([half, half]), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                             mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
        hh = ttnn.from_torch(half, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        a0, b0 = ttnn.get_device_tensors(dA)[0], ttnn.get_device_tensors(dB)[0]
        ts = []
        for _ in range(4):
            ttnn.synchronize_device(mesh)
            t0 = time.time()
            ttnn.copy_host_to_device_tensor(hh, a0, cq_id=0)
            ttnn.copy_host_to_device_tensor(hh, b0, cq_id=1)
            ttnn.synchronize_device(mesh); ts.append(time.time() - t0)
        r["card0_2cq_s"] = round(float(np.median(ts[1:])), 4)
        r["card0_2cq_gbs"] = round(2 * half.numel() * 4 / 1e9 / r["card0_2cq_s"], 2)
        print("[pcie2]", json.dumps(r), flush=True)
        rep[f"row{row}"] = r
        del dev, host1, v0, dA, dB, hh, a0, b0
    json.dump(rep, open("/out/pcie2.json", "w"), indent=1)
finally:
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("PCIE2_DONE", flush=True)
