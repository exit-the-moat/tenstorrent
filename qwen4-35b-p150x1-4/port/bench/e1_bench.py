"""stk2: traced cost of the shared-expert gate tail: E1 matmul vs broadcast sigmoid (same y, same o). One card."""
import sys, time, traceback
import torch, ttnn
H, h = 2048, 320
def say(*a): print("[e1]", *a, flush=True)
def traced(dev, f, inner=10, reps=5):
    f(); ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(inner): f()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t = time.time()
    for _ in range(reps): ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    dt = (time.time() - t) / (reps * inner) * 1e6
    ttnn.release_trace(dev, tid); return dt
def main():
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=32768, trace_region_size=256 << 20)
    torch.manual_seed(0)
    T, DR = ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    y_t = torch.randn(1, 1, 32, 2 * h + 32) * 2
    o_t = torch.randn(1, 1, 32, H)
    E1 = torch.zeros(32, H); E1[0] = 1.0
    y = ttnn.from_torch(y_t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=T, device=dev, memory_config=DR)
    o = ttnn.from_torch(o_t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=T, device=dev, memory_config=DR)
    e1 = ttnn.from_torch(E1.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=T, device=dev, memory_config=DR)
    c = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False)
    def mat():
        s = ttnn.matmul(ttnn.sigmoid(ttnn.slice(y, [0, 0, 0, 2 * h], [1, 1, 32, 2 * h + 32])), e1, compute_kernel_config=c)
        return ttnn.multiply(o, s)
    def bc():
        s = ttnn.sigmoid(ttnn.slice(y, [0, 0, 0, 2 * h], [1, 1, 32, 2 * h + 1]))
        return ttnn.multiply(o, s)
    try:
        a = ttnn.to_torch(mat()).float(); b = ttnn.to_torch(bc()).float()
        say("bit-identical outputs:", bool(torch.equal(a, b)), "maxdiff", float((a - b).abs().max()))
        say(f"traced E1 matmul tail {traced(dev, mat):.2f} us")
        say(f"traced broadcast tail {traced(dev, bc):.2f} us")
    except Exception as e:
        say("FAILED", repr(e)[:400]); traceback.print_exc()
    ttnn.close_mesh_device(dev); say("E1_DONE")
if __name__ == "__main__":
    try: main()
    except Exception: traceback.print_exc(); say("E1_FAIL"); sys.exit(1)
