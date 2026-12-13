# flash1: on-card MoE for prefill with tt-metal's DeepSeek prefill ops on our (1,2) mesh: routing setup
# (masked_bincount + offset_cumsum), dispatch, unified_routed_expert_moe (all 256 local experts in one program,
# BF4 weights), combine, post_combine_reduce. Expert ids are logical: card c owns [256c, 256c+256).
# One synthetic layer at C tokens: correctness vs torch for the card partials, and device time.
import os, sys, time, json
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
from models.tt_transformers.tt.ccl import TT_CCL

C = int(os.environ.get("C", "8192")); H = 2560; I = 640; E = 512; EL = 256; K = 10
ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
MS = tuple(int(v) for v in os.environ.get("MESH", "2,1").split(","))
mesh = ttnn.open_mesh_device(ttnn.MeshShape(*MS), l1_small_size=32768)
ccl = TT_CCL(mesh)
rep = dict(C=C)
dp = ttnn.deepseek_prefill if hasattr(ttnn, "deepseek_prefill") else ttnn.experimental.deepseek_prefill


def rep_t(t, dt, lay):
    return ttnn.from_torch(t.contiguous(), dtype=dt, layout=lay, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def parts(ps, dt, lay):
    return ttnn.from_torch(torch.cat([p.contiguous() for p in ps], 0), dtype=dt, layout=lay, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))


def stage(name, f):
    t0 = time.time()
    try:
        r = f(); ttnn.synchronize_device(mesh)
        print(f"[md] {name} ok {time.time()-t0:.3f}s", flush=True); return r
    except Exception as e:
        print(f"[md] {name} FAILED: {str(e)[:600]}", flush=True); raise


try:
    torch.manual_seed(0)
    pop = torch.rand(E) ** 3 + 0.01
    idx = torch.stack([torch.multinomial(pop, K, replacement=False) for _ in range(C)])          # [C, K] logical ids
    w = torch.softmax(torch.randn(C, K), -1)
    x = torch.randn(C, H) * 0.5
    NG = int(os.environ.get("NG", "256"))      # distinct weight tensors (perf: reuse them across the 256 experts)
    Wg = [torch.randn(H, I) * 0.02 for _ in range(NG)]; Wu = [torch.randn(H, I) * 0.02 for _ in range(NG)]
    Wd = [torch.randn(I, H) * 0.02 for _ in range(NG)]
    tg = [rep_t(a, ttnn.bfloat4_b, ttnn.TILE_LAYOUT) for a in Wg]
    tu = [rep_t(a, ttnn.bfloat4_b, ttnn.TILE_LAYOUT) for a in Wu]
    td = [rep_t(a, ttnn.bfloat4_b, ttnn.TILE_LAYOUT) for a in Wd]
    gates = [tg[l % NG] for l in range(EL)]; ups = [tu[l % NG] for l in range(EL)]; downs = [td[l % NG] for l in range(EL)]
    tx = rep_t(x.view(1, C, H), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    tidx = rep_t(idx.to(torch.int32).view(C, K), ttnn.uint16, ttnn.TILE_LAYOUT)
    tidx3 = rep_t(idx.to(torch.int32).view(1, C, K), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
    tw3 = rep_t(w.view(1, C, K), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    # each card counts / dispatches only its own experts (table value = its own chip index on axis 1, others -1);
    # tokens are replicated, so every write is local and nothing is counted twice
    own = [torch.where((torch.arange(E) // EL) == c, c if MS[0] == 2 else 0, -1).to(torch.int32) for c in range(2)]
    mask = parts([o.view(1, E) for o in own], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    gidx = parts([(torch.arange(EL) + c * EL).to(torch.int32).view(1, EL) for c in range(2)], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    tw5 = rep_t(w.view(1, 1, C, K, 1), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    tidx4 = rep_t(idx.to(torch.int32).view(1, 1, C, K), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
    mask1 = ttnn.from_torch(torch.cat([o.view(E) for o in own]), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
    MAXBUF = C * K + EL * 32
    AX, DG = int(os.environ.get("AX", "0")), int(os.environ.get("DG", str(MS[0])))
    for it in range(3):
        t0 = time.time()
        hist = stage("masked_bincount", lambda: dp.masked_bincount(tidx, mask, E, K))
        def local_offsets():
            # each card is the only source for its experts: counts = its histogram, region offsets = exclusive
            # prefix sum of the tile-aligned counts (other cards' experts count 0), global offsets = region offsets
            h = ttnn.typecast(ttnn.to_layout(ttnn.reshape(hist, (1, 1, 1, E)), ttnn.TILE_LAYOUT), ttnn.float32)
            al = ttnn.multiply(ttnn.floor(ttnn.multiply(ttnn.add(h, 31.0), 1.0 / 32)), 32.0)
            ex = ttnn.subtract(ttnn.cumsum(al, dim=-1), al)
            u = lambda t: ttnn.to_layout(ttnn.reshape(ttnn.typecast(t, ttnn.uint32), (1, E)), ttnn.ROW_MAJOR_LAYOUT)
            r = u(ex)
            return r, u(h), r, None
        offs, counts, regs, _ = stage("local_offsets", local_offsets)
        if it == 0:
            hh = ttnn.to_torch(ttnn.get_device_tensors(counts)[1]).reshape(-1).long()
            rr = ttnn.to_torch(ttnn.get_device_tensors(regs)[1]).reshape(-1).long()
            ref_h = torch.bincount(idx.reshape(-1), minlength=E); ref_h[:EL] = 0
            print("[md] card1 counts ok", bool(torch.equal(hh, ref_h)), "regions[256:260]", rr[256:260].tolist(), flush=True)
        buf, meta = stage("dispatch", lambda: dp.dispatch(input_tensor=tx, indices_tensor=tidx3, expert_offsets_tensor=offs,
                                                          expert_dispatch_table_tensor=mask, dispatch_group_size=DG,
                                                          experts_per_chip=EL, num_routed_experts=E, num_experts_per_tok=K,
                                                          metadata_len=3, max_dispatch_buffer_token_size=MAXBUF, cluster_axis=AX,
                                                          num_links=1, topology=ttnn.Topology.Linear))
        out = stage("unified_routed_expert_moe", lambda: dp.unified_routed_expert_moe(
            buf, regs, counts, gidx, gates, ups, downs, max_dispatched_tokens_per_expert=C))
        FP8C = os.environ.get("FP8C", "0") == "1"
        if not FP8C and out.layout == ttnn.TILE_LAYOUT:
            out = stage("out_to_rm", lambda: ttnn.to_layout(ttnn.typecast(out, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT))
        comb = stage("combine", lambda: dp.combine(out, meta, counts, regs, dispatch_group_size=DG, experts_per_chip=EL,
                                                   num_experts_per_tok=K, seq_len_per_chip=C, cluster_axis=AX, num_links=1,
                                                   topology=ttnn.Topology.Linear, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                                   init_zeros=True, use_fp8_combine=FP8C))
        red = stage("post_combine_reduce", lambda: dp.post_combine_reduce(comb, tw5, tidx4, mask1, expert_dim=3,
                                                                           output_memory_config=ttnn.DRAM_MEMORY_CONFIG))
        if it == 0:
            print("[md] shapes", comb.shape, comb.dtype, comb.layout, red.shape, red.dtype, flush=True)
        ttnn.synchronize_device(mesh)
        rep[f"iter{it}_s"] = round(time.time() - t0, 4)
        print(f"[md] iter {it}: {time.time()-t0:.3f}s total", flush=True)
    # correctness: per card partial vs torch (bf16/bfp4 weights quantised the same way: dequantise via to_torch)
    deq = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()
    Wgq, Wuq, Wdq = [deq(t) for t in tg], [deq(t) for t in tu], [deq(t) for t in td]
    got = [ttnn.to_torch(d).float().reshape(C, H) for d in ttnn.get_device_tensors(red)]
    rows = torch.arange(0, C, max(1, C // 64))
    for c in range(2):
        ref = torch.zeros(len(rows), H)
        for i, t in enumerate(rows.tolist()):
            for k in range(K):
                e = int(idx[t, k])
                if e // EL != c:
                    continue
                l = (e % EL) % NG
                a = torch.nn.functional.silu(x[t] @ Wgq[l]) * (x[t] @ Wuq[l])
                ref[i] += w[t, k] * (a @ Wdq[l])
        g = got[c][rows]
        rel = float((g - ref).norm() / ref.norm())
        rep[f"card{c}_rel_l2"] = rel
        print(f"[md] card {c} rel L2 vs torch: {rel:.4f}", flush=True)
    rep["out_layout"] = str(out.layout); rep["out_dtype"] = str(out.dtype)
    json.dump(rep, open(f"/out/moe_dev_C{C}.json", "w"), indent=1)
finally:
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("MD_DONE", flush=True)
