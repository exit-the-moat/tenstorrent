"""stk candidate 6: compute-config A/B on the attention projections (bf8 weights, decode rows padded to 32).

Shapes from flash_qsa: in-proj wqkvi [2560, 14080] (x [1,1,32,2560]); out-proj wo [6144, 2560] (x [1,1,32,6144]).
Configs: HiFi4 fp32-dest packer-off (current ckc) vs LoFi fp32-dest packer-on vs HiFi2 packer-on.
Default matmul program config (the production program config is DRAM-sharded; this is a relative A/B only).
"""
import sys, time, traceback
import torch
import ttnn

M = 32


def say(*a):
    print("[ckc]", *a, flush=True)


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
    torch.manual_seed(2)
    DRAM = ttnn.DRAM_MEMORY_CONFIG
    cfgs = {
        "HiFi4 fp32 packer-off (current)": ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False),
        "LoFi fp32 packer-on": ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, packer_l1_acc=True),
        "HiFi2 fp32 packer-on": ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, packer_l1_acc=True),
    }
    for label, K, N in (("in-proj", 2560, 14080), ("out-proj", 6144, 2560)):
        x_t = torch.randn(1, 1, M, K) * 0.5
        w_t = torch.randn(K, N) * (K ** -0.5)
        ref = x_t.double() @ w_t.double()
        x = ttnn.from_torch(x_t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                            memory_config=DRAM)
        w = ttnn.from_torch(w_t.to(torch.bfloat16), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev,
                            memory_config=DRAM)
        base = None
        for name, c in cfgs.items():
            f = (lambda c=c: ttnn.matmul(x, w, compute_kernel_config=c, memory_config=DRAM))
            try:
                got = ttnn.to_torch(f()).double()
                p = pcc(got, ref)
                if base is None:
                    base = got
                d = float((got - base).abs().max())
                say(f"{label} {name}: PCC vs fp64 {p:.6f}  maxdiff vs HiFi4 {d:.5f}")
                say(f"{label} {name}: traced {traced(dev, f):.1f} us")
            except Exception as e:
                say(f"{label} {name} FAILED", repr(e)[:500])
    ttnn.close_mesh_device(dev)
    say("CKC_DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        say("CKC_FAIL")
        sys.exit(1)
