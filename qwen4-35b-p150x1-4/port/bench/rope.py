"""stk candidate 3a: partial RoPE (rotary 64 of 256 dims, HF rotate-half) for decode q [1,1,24,256].

Current (flash_qsa._rope1, ROPE2 path): x*cos256 + rot_sl(x)*sin256 with rot_sl = concat(-x[32:64], x[0:32], x[64:256]).
Stock: slice the 64 rotary dims, transpose heads to dim 1, pad the single decode row to a 32-row tile,
ttnn.experimental.rotary_embedding_hf(is_decode_mode=False), slice row 0, transpose back, concat the pass-through tail
(the form in models/demos/blackhole/qwen36/tt/attention/rope_tp.py:311-335).
Reference: torch HF rotate-half on the first 64 dims, tail unchanged.
"""
import sys, time, traceback
import torch
import ttnn

NH, HD, R = 24, 256, 64


def say(*a):
    print("[rope]", *a, flush=True)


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


def rot_half(x):
    return torch.cat([-x[..., R // 2:], x[..., : R // 2]], dim=-1)


def main():
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=32768, trace_region_size=256 << 20)
    torch.manual_seed(3)
    DRAM = ttnn.DRAM_MEMORY_CONFIG
    x_t = torch.randn(1, 1, NH, HD) * 0.5
    c32 = torch.rand(R // 2) * 2 - 1
    s32 = torch.rand(R // 2) * 2 - 1
    c64 = torch.cat([c32, c32]); s64 = torch.cat([s32, s32])
    # reference
    ref = x_t.clone()
    ref[..., :R] = x_t[..., :R] * c64 + rot_half(x_t[..., :R]) * s64
    # current form: 256-wide tables (rotary part, then identity for the tail)
    c256 = torch.cat([c64, torch.ones(HD - R)]).view(1, 1, 1, HD)
    s256 = torch.cat([s64, torch.zeros(HD - R)]).view(1, 1, 1, HD)
    x = ttnn.from_torch(x_t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM)
    c_d = ttnn.from_torch(c256.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM)
    s_d = ttnn.from_torch(s256.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM)
    # stock-form tables: [1,1,32,64] with the single decode row repeated to one tile
    c_t = ttnn.from_torch(c64.view(1, 1, 1, R).repeat(1, 1, 32, 1).to(torch.bfloat16), dtype=ttnn.bfloat16,
                          layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM)
    s_t = ttnn.from_torch(s64.view(1, 1, 1, R).repeat(1, 1, 32, 1).to(torch.bfloat16), dtype=ttnn.bfloat16,
                          layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM)

    def cur_rope():
        xr = ttnn.slice(x, [0, 0, 0, 0], [1, 1, NH, HD])
        rot = ttnn.concat([ttnn.neg(ttnn.slice(xr, [0, 0, 0, 32], [1, 1, NH, 64])),
                           ttnn.slice(xr, [0, 0, 0, 0], [1, 1, NH, 32]),
                           ttnn.slice(xr, [0, 0, 0, 64], [1, 1, NH, HD])], dim=-1)
        return ttnn.add(ttnn.multiply(xr, c_d), ttnn.multiply(rot, s_d))

    def stock_rope():
        xr = ttnn.slice(x, [0, 0, 0, 0], [1, 1, NH, R])                          # [1,1,24,64]
        xt = ttnn.transpose(xr, 1, 2)                                            # [1,24,1,64]
        xp = ttnn.pad(xt, padding=[(0, 0), (0, 0), (0, 31), (0, 0)], value=0.0)  # [1,24,32,64]
        ro = ttnn.experimental.rotary_embedding_hf(xp, c_t, s_t, is_decode_mode=False, memory_config=DRAM)
        ro = ttnn.slice(ro, [0, 0, 0, 0], [1, NH, 1, R])                         # [1,24,1,64]
        ro = ttnn.transpose(ro, 1, 2)                                            # [1,1,24,64]
        tail = ttnn.slice(x, [0, 0, 0, R], [1, 1, NH, HD])
        return ttnn.concat([ro, tail], dim=-1)

    ref_t = ref.reshape(1, 1, NH, HD)
    for name, f in (("current 4-op 256-wide", cur_rope), ("stock rotary_embedding_hf", stock_rope)):
        try:
            got = ttnn.to_torch(f()).float().reshape(1, 1, NH, HD)
            say(f"{name}: PCC vs ref {pcc(got, ref_t):.6f} maxabs {float((got - ref_t).abs().max()):.5f}")
            say(f"{name}: traced {traced(dev, f):.1f} us")
        except Exception as e:
            say(f"{name} FAILED", repr(e)[:700])
    ttnn.close_mesh_device(dev)
    say("ROPE_DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        say("ROPE_FAIL")
        sys.exit(1)
