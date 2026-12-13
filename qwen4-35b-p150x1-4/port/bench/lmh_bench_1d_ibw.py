# mk5 lm_head microbench (card 3): current bf4 1D-multicast (11x10, Np=249920) vs DRAM-sharded DramLin (nc=16/32/64).
# Traced, 50 replays, median of 3 blocks. Ideal = V x K x 0.5625 B / 496 GB/s (V = 248320 real+pad rows of the head).
import sys, time, statistics, math, torch, ttnn
sys.path.insert(0, "/w/mk5")
import fl_dram
dev = ttnn.open_device(device_id=0)
K = 2048; V = 248320
IDEAL = V * K * 0.5625 / 496e9 * 1e6
ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
                                             fp32_dest_acc_en=True, packer_l1_acc=True)
def trace_time(f, name, n=50):
    f(); ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    out = f()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ts = []
    for _ in range(3):
        t0 = time.time()
        for _ in range(n):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        ts.append((time.time() - t0) / n * 1e6)
    med = statistics.median(ts)
    print(f"LMH {name} median {med:.1f} us  (3 blocks {[round(t,1) for t in ts]})  ideal {IDEAL:.1f} us  achieved {IDEAL/med*100:.1f} %", flush=True)
    ttnn.release_trace(dev, tid)
    return med
x = ttnn.from_torch(torch.randn(1, 1, 1, K).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
Np = math.ceil(V / 3520) * 3520
wA = ttnn.from_torch(torch.randn(K, Np).to(torch.bfloat16), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT,
                     device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
pcn = Np // 32 // 110
for ibw in (1, 2, 4, 8, 16):
    for ob in (1,):
        pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(11, 10), in0_block_w=ibw,
            out_subblock_h=1, out_subblock_w=1, out_block_h=1, out_block_w=pcn, per_core_M=1, per_core_N=pcn, fuse_batch=True,
            fused_activation=None, mcast_in0=True)
        try:
            trace_time(lambda: ttnn.matmul(x, wA, program_config=pc, compute_kernel_config=ckc, dtype=ttnn.bfloat16), f"A_1Dmcast_ibw{ibw}")
        except Exception as e:
            print(f"LMH A ibw{ibw} failed: {str(e)[:160]}", flush=True)
print("LMH_DONE", flush=True)
ttnn.close_device(dev)
