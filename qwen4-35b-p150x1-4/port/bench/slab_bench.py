"""stk: cost of the dense-on-slab path INCLUDING the per-step slab slice + tilize (caveat 1 of the adapter).

Compares, at positions P (valid tokens P+1), traced, one layer's attention core (no projections):
  sparse : current path (per KV head: pad q to [0|q] 32 heads, sparse_sdpa over 2176 index slots, to_layout, slice)
  slab   : Q4_DENSE_SDPA path as written in flash_qsa._attend_dense (slice rows [0, 2176) of the V|K slab per KV head,
           to_layout TILE, dense SDPA with k = v = slab, output columns 0:256, heads transposed)
Also checks slab output vs torch (PCC). Markers: SLAB_DONE / SLAB_FAIL.
"""
import os, sys, time, traceback
import numpy as np
import torch
import ttnn

HD, NH, NKV = 256, 24, 2
G = NH // NKV
S = 4096
ROWS = 2176
TOPK = 2048 + 128
POS = [int(x) for x in os.environ.get("SLAB_POS", "116,2000").split(",")]
INNER, REPS = 10, 5
SCALE = HD ** -0.5


def say(*a):
    print("[slab]", *a, flush=True)


def traced(dev, f, inner=INNER, reps=REPS):
    f()
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(inner):
        f()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t = time.time()
    for _ in range(reps):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    dt = (time.time() - t) / (reps * inner) * 1e6
    ttnn.release_trace(dev, tid)
    return dt


def pcc(a, b):
    a = a.flatten().double(); b = b.flatten().double()
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def main():
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=32768, trace_region_size=256 << 20)
    torch.manual_seed(0)
    K = torch.randn(NKV, S, HD) * 0.5
    V = torch.randn(NKV, S, HD) * 0.5
    q_t = torch.randn(1, NH, 1, HD) * 0.5
    slab = torch.cat([V, K], dim=-1).unsqueeze(1).to(torch.bfloat16)          # [NKV,1,S,512] like flash_qsa.kv
    kv_sp = ttnn.from_torch(slab, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG)
    q_dev = ttnn.permute(ttnn.from_torch(q_t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                         device=dev), (0, 2, 1, 3))            # [1,1,24,256]
    zh = ttnn.from_torch(torch.zeros(1, 1, G, HD), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    cfg = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(8, 8), exp_approx_mode=False,
                                 q_chunk_size=0, k_chunk_size=128)
    for p in POS:
        say(f"--- pos {p} (valid tokens {p + 1})")
        idx = np.full((1, 1, 1, TOPK), 0xFFFFFFFF, dtype=np.uint32)
        idx[0, 0, 0, : p + 1] = np.arange(p + 1)
        idx_t = ttnn.from_torch(torch.from_numpy(idx.view(np.int32)), dtype=ttnn.uint32,
                                layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        cur = ttnn.from_torch(torch.tensor([p], dtype=torch.int32), dtype=ttnn.int32, device=dev)

        def sparse_path():
            outs = []
            for g in range(NKV):
                qg = ttnn.reshape(ttnn.slice(q_dev, [0, 0, g * G, 0], [1, 1, (g + 1) * G, HD]), (1, G, 1, HD))
                qp = ttnn.pad(ttnn.to_layout(qg, ttnn.ROW_MAJOR_LAYOUT), padding=[(0, 0), (0, 32 - G), (0, 0), (HD, 0)],
                              value=0.0)
                o = ttnn.transformer.sparse_sdpa(qp, kv_sp, idx_t, v_dim=HD,
                                                 kv_format=ttnn.transformer.SparseKVFormat.BF16,
                                                 scale=SCALE, k_chunk_size=128, cache_batch_idx=g)
                o = ttnn.to_layout(o, ttnn.TILE_LAYOUT)
                outs.append(ttnn.slice(o, [0, 0, 0, 0], [1, G, 1, HD]))
            return ttnn.concat(outs, dim=1)                                   # [1,NH,1,HD]

        def slab_path():
            outs = []
            for g in range(NKV):
                qg = ttnn.transpose(ttnn.slice(q_dev, [0, 0, g * G, 0], [1, 1, (g + 1) * G, HD]), 1, 2)   # [1,1,G,HD]
                qp = ttnn.pad(ttnn.concat([zh, qg], dim=-1), padding=[(0, 0), (0, 0), (0, 32 - G), (0, 0)], value=0.0)
                kv = ttnn.to_layout(ttnn.slice(kv_sp, [g, 0, 0, 0], [g + 1, 1, ROWS, 2 * HD]), ttnn.TILE_LAYOUT)
                o = ttnn.transformer.scaled_dot_product_attention_decode(qp, kv, kv, cur_pos_tensor=cur, scale=SCALE,
                                                                         program_config=cfg)
                outs.append(ttnn.transpose(ttnn.slice(o, [0, 0, 0, 0], [1, 1, G, HD]), 1, 2))             # [1,G,1,HD]
            return ttnn.concat(outs, dim=1)                                   # [1,NH,1,HD]

        rt = torch.zeros(NH, HD)
        for h in range(NH):
            g = h // G
            sc = (q_t[0, h, 0].float() @ K[g, : p + 1].float().T) * SCALE
            rt[h] = torch.softmax(sc, -1) @ V[g, : p + 1].float()
        try:
            got = ttnn.to_torch(slab_path()).float().reshape(NH, HD)
            say(f"slab path PCC vs torch {pcc(got, rt):.6f} (sparse vs torch "
                f"{pcc(ttnn.to_torch(sparse_path()).float().reshape(NH, HD), rt):.6f})")
        except Exception as e:
            say("slab numerics FAILED", repr(e)[:600]); traceback.print_exc(); continue
        try:
            say(f"traced sparse path {traced(dev, sparse_path):.1f} us/layer")
        except Exception as e:
            say("traced sparse FAILED", repr(e)[:300])
        try:
            say(f"traced slab path (slice+tilize included) {traced(dev, slab_path):.1f} us/layer")
        except Exception as e:
            say("traced slab FAILED", repr(e)[:300])
    ttnn.close_mesh_device(dev)
    say("SLAB_DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        say("SLAB_FAIL")
        sys.exit(1)
