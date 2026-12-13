"""stk candidate 1: dense SDPA decode for short context vs the current sparse_sdpa path (one card).

Current path (flash_qsa._attend): per KV head g, slice q, pad to [1,32,1,512] (zeros | q), sparse_sdpa over the
2,176-slot index row, to_layout, slice; concat heads. Dense path: pad q to 32 heads, one
scaled_dot_product_attention_decode over K/V caches [1,2,S,256] with cur_pos, slice heads.
Both are timed traced (inner x reps), on identical synthetic KV (bf16), at positions STK_POS.
Output: PCC dense vs sparse per position. Markers: STK_DONE / STK_FAIL.
"""
import os, sys, time, traceback
import numpy as np
import torch
import ttnn

HD, NH, NKV = 256, 24, 2
G = NH // NKV
S = int(os.environ.get("STK_S", "4096"))          # cache capacity (max context)
TOPK = 2048 + 128                                  # index row length of the sparse path
POS = [int(x) for x in os.environ.get("STK_POS", "116,2000").split(",")]
INNER = int(os.environ.get("STK_INNER", "10"))
REPS = int(os.environ.get("STK_REPS", "5"))
SCALE = HD ** -0.5


def say(*a):
    print("[stk]", *a, flush=True)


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
    say("device open; grid", dev.compute_with_storage_grid_size())
    torch.manual_seed(0)
    K = torch.randn(1, NKV, S, HD) * 0.5
    V = torch.randn(1, NKV, S, HD) * 0.5
    q_t = torch.randn(1, NH, 1, HD) * 0.5
    # sparse layout: slab = concat(V, K) per kv head -> [NKV,1,S,512] row-major (as flash_qsa KV cache)
    slab = torch.cat([V[0].unsqueeze(1), K[0].unsqueeze(1)], dim=-1)
    kv_sp = ttnn.from_torch(slab.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    k_d = ttnn.from_torch(K.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                          device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    v_d = ttnn.from_torch(V.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                          device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    q_dev = ttnn.from_torch(q_t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)   # [1,NH,1,HD]
    q_dev = ttnn.permute(q_dev, (0, 2, 1, 3))                                     # [1,1,NH,HD]
    try:
        cfg = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(8, 8), exp_approx_mode=False,
                                     q_chunk_size=0, k_chunk_size=128)
    except Exception as e:
        say("SDPAProgramConfig failed", repr(e)); cfg = None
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
                qg = ttnn.slice(q_dev, [0, 0, g * G, 0], [1, 1, (g + 1) * G, HD])          # [1,1,12,HD]
                qg = ttnn.reshape(qg, (1, G, 1, HD))
                qp = ttnn.pad(ttnn.to_layout(qg, ttnn.ROW_MAJOR_LAYOUT),
                              padding=[(0, 0), (0, 32 - G), (0, 0), (HD, 0)], value=0.0)
                o = ttnn.transformer.sparse_sdpa(qp, kv_sp, idx_t, v_dim=HD,
                                                 kv_format=ttnn.transformer.SparseKVFormat.BF16,
                                                 scale=SCALE, k_chunk_size=128, cache_batch_idx=g)
                o = ttnn.to_layout(o, ttnn.TILE_LAYOUT)
                outs.append(ttnn.slice(o, [0, 0, 0, 0], [1, G, 1, HD]))
            return ttnn.concat(outs, dim=1)                                                 # [1,NH,1,HD]

        def dense_path():
            # unpadded 24 heads: padding to 32 changes the head->KV grouping (PCC 0.81); unpadded PCC 1.0000
            return ttnn.transformer.scaled_dot_product_attention_decode(
                q_dev, k_d, v_d, cur_pos_tensor=cur, scale=SCALE, program_config=cfg)   # [1,1,NH,HD]

        try:
            ref = ttnn.to_torch(sparse_path()).float().reshape(1, NH, HD)
            got = ttnn.to_torch(dense_path()).float().reshape(1, NH, HD)
            say(f"PCC dense vs sparse {pcc(got, ref):.6f}  maxabs {float((got - ref).abs().max()):.5f}")
            # torch reference: head h uses kv head h // G, tokens 0..p
            rt = torch.zeros(1, NH, HD)
            for h in range(NH):
                g = h // G
                sc = (q_t[0, h, 0].float() @ K[0, g, : p + 1].float().T) * SCALE
                rt[0, h] = torch.softmax(sc, -1) @ V[0, g, : p + 1].float()
            say(f"PCC sparse vs torch {pcc(ref, rt):.6f}   PCC dense vs torch {pcc(got, rt):.6f}")
        except Exception as e:
            say("numerics FAILED", repr(e)); traceback.print_exc(); continue
        try:
            say(f"traced sparse path {traced(dev, sparse_path):.1f} us/layer (2 sparse_sdpa + glue)")
        except Exception as e:
            say("traced sparse FAILED", repr(e))
        try:
            say(f"traced dense path {traced(dev, dense_path):.1f} us/layer (1 sdpa_decode + pad + slice)")
        except Exception as e:
            say("traced dense FAILED", repr(e))
    ttnn.close_mesh_device(dev)
    say("STK_DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        say("STK_FAIL")
        sys.exit(1)
