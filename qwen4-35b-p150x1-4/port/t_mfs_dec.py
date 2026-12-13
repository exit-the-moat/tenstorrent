# flash1: moe_fused_swiglu for a decode token: 256 local experts in the list, 5 active (count 1 each), x = one token
# row (padded to 32), each active expert writes its row at its region offset. Correctness vs torch + time per call.
import os, time, json
import numpy as np, torch, ttnn

H, I, E, EL, K = 2560, 640, 512, 256, 10
MS = tuple(int(v) for v in os.environ.get("MESH", "2,1").split(","))
ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(*MS), l1_small_size=32768)
dp = ttnn.experimental.deepseek_prefill
rep = {}


def rep_t(t, dt, lay):
    return ttnn.from_torch(t.contiguous(), dtype=dt, layout=lay, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


try:
    torch.manual_seed(1)
    NG = 16
    Wg = [torch.randn(H, I) * 0.02 for _ in range(NG)]; Wu = [torch.randn(H, I) * 0.02 for _ in range(NG)]; Wd = [torch.randn(I, H) * 0.02 for _ in range(NG)]
    tg = [rep_t(a, ttnn.bfloat4_b, ttnn.TILE_LAYOUT) for a in Wg]; tu = [rep_t(a, ttnn.bfloat4_b, ttnn.TILE_LAYOUT) for a in Wu]
    td = [rep_t(a, ttnn.bfloat4_b, ttnn.TILE_LAYOUT) for a in Wd]
    G = [tg[l % NG] for l in range(EL)]; U = [tu[l % NG] for l in range(EL)]; D = [td[l % NG] for l in range(EL)]
    x = torch.zeros(32, H); x[0] = torch.randn(H) * 0.5
    tx = rep_t(x.view(1, 1, 32, H), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    act = [3, 17, 40, 41, 200]                      # local ids
    cnt = torch.zeros(E, dtype=torch.int32); off = torch.zeros(E, dtype=torch.int32)
    for k, l in enumerate(act):
        cnt[l] = 1; off[l] = 32 * k
    tc = rep_t(cnt.view(1, E), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT); to = rep_t(off.view(1, E), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    gidx = rep_t(torch.arange(EL, dtype=torch.int32).view(1, EL), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    outbuf = ttnn.from_torch(torch.zeros(1, 1, 32 * K, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    variants = {"rm_x_out_tile_bf16": dict(output=outbuf, expert_region_offsets=to, read_x_at_offset=False)}
    for name, kw in variants.items():
        try:
            o = dp.moe_fused_swiglu(tx, G, U, D, tc, gidx, input_m_tiles=1, **kw)
            ttnn.synchronize_device(mesh)
            ts = []
            for _ in range(20):
                t0 = time.time(); dp.moe_fused_swiglu(tx, G, U, D, tc, gidx, input_m_tiles=1, **kw); ttnn.synchronize_device(mesh); ts.append(time.time() - t0)
            got = ttnn.to_torch(ttnn.get_device_tensors(o if o is not None else outbuf)[0]).float().reshape(-1, H)
            deq = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()
            errs = []
            for k, l in enumerate(act):
                g, u, d = deq(tg[l % NG]), deq(tu[l % NG]), deq(td[l % NG])
                ref = (torch.nn.functional.silu(x[0] @ g) * (x[0] @ u)) @ d
                errs.append(float((got[32 * k] - ref).norm() / ref.norm()))
            rep[name] = dict(ms=round(1e3 * float(np.median(ts[2:])), 3), rel_l2=errs, out_dtype=str(o.dtype) if o is not None else "")
            print("[mfs]", name, rep[name], flush=True)
        except Exception as e:
            rep[name] = str(e)[:500]; print("[mfs]", name, "FAILED", str(e)[:500], flush=True)
    json.dump(rep, open("/out/mfs_dec.json", "w"), indent=1)
finally:
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("MFS_DONE", flush=True)
