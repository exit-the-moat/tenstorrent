"""stk candidates 2 and 3b (gate fusion), one card, traced us + PCC vs torch.

2: head concat after the dense SDPA. Current: [1,1,24,256] -> reshape [1,1,1,6144] (row-major order h*256+d, same
   as the sparse path's transpose+reshape). Stock: nlp_concat_heads_decode (HEIGHT-sharded input, 32 padded heads,
   sharded_to_interleaved, slice to the real batch) as in models/demos/blackhole/qwen36/tt/attention/tp.py:397-416.
3b: attention output gate. Current: multiply(o, sigmoid(g)). Fused: multiply(o, g, input_tensor_b_activations=[SIGMOID]).
"""
import sys, time, traceback
import torch
import ttnn

NH, HD = 24, 256
W = NH * HD


def say(*a):
    print("[small]", *a, flush=True)


def traced(dev, f, inner=10, reps=5):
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
    torch.manual_seed(1)
    o_t = torch.randn(1, 1, NH, HD)
    g_t = torch.randn(1, 1, 1, W)
    DRAM = ttnn.DRAM_MEMORY_CONFIG
    o = ttnn.from_torch(o_t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM)
    g = ttnn.from_torch(g_t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM)
    ref_cat = o_t.reshape(1, 1, 1, W)

    # --- 2: concat heads
    def cur_concat():
        return ttnn.reshape(o, (1, 1, 1, W))

    grid = dev.compute_with_storage_grid_size()
    shard_cfg = ttnn.create_sharded_memory_config(shape=(32, HD), core_grid=ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}), strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True)
    o32 = ttnn.from_torch(torch.nn.functional.pad(o_t.to(torch.bfloat16), (0, 0, 0, 32 - NH)).reshape(1, 1, 32, HD),
                          dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM)

    def stock_concat():
        sh = ttnn.to_memory_config(o32, shard_cfg)
        out_sh = ttnn.experimental.nlp_concat_heads_decode(sh, num_heads=NH)
        out = ttnn.sharded_to_interleaved(out_sh, ttnn.L1_MEMORY_CONFIG)
        return ttnn.slice(out, [0, 0, 0, 0], [1, 1, 1, W])

    for name, f in (("current reshape", cur_concat), ("stock nlp_concat_heads_decode", stock_concat)):
        try:
            got = ttnn.to_torch(f()).float().reshape(1, 1, 1, W)
            say(f"concat {name}: PCC vs ref {pcc(got, ref_cat):.6f} maxabs {float((got - ref_cat).abs().max()):.5f}")
            say(f"concat {name}: traced {traced(dev, f):.1f} us")
        except Exception as e:
            say(f"concat {name} FAILED", repr(e)[:600])

    # --- 3b: gate fusion
    def cur_gate():
        return ttnn.multiply(o_flat, ttnn.sigmoid(g))

    o_flat = ttnn.reshape(o, (1, 1, 1, W))

    def fused_gate():
        return ttnn.multiply(o_flat, g, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])

    ref_gate = ref_cat * torch.sigmoid(g_t)
    for name, f in (("sigmoid+multiply", cur_gate), ("multiply(SIGMOID fused)", fused_gate)):
        try:
            got = ttnn.to_torch(f()).float().reshape(1, 1, 1, W)
            say(f"gate {name}: PCC vs ref {pcc(got, ref_gate):.6f} maxabs {float((got - ref_gate).abs().max()):.5f}")
            say(f"gate {name}: traced {traced(dev, f):.1f} us")
        except Exception as e:
            say(f"gate {name} FAILED", repr(e)[:600])

    ttnn.close_mesh_device(dev)
    say("SMALL_DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        say("SMALL_FAIL")
        sys.exit(1)
