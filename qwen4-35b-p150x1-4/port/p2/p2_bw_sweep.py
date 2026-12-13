# P2-prep: in0 block width sweep for the HC mm1 (k = 8192 -> n = 256, silu) at Qwen4 sizes; BEST_BW has no (8192, 256) key.
import os, sys, json, time
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model"); sys.path.insert(0, "/w/p2")
from p2_mesh import MC
import mmcfg, fl_hc
from flash_cfg import HC_W, HC_LOWRANK

TAG = os.environ.get("TAG", "v")
mc = MC(trace_mb=64); m = mc.mesh
sync = lambda: ttnn.synchronize_device(m)
torch.manual_seed(0)
R = 3
hn_t = torch.randn(1, 1, R, HC_W).to(torch.bfloat16)
w_t = (torch.randn(1, 1, HC_W, HC_LOWRANK) / HC_W ** 0.5).to(torch.bfloat16)
hn = mc.rep(hn_t); wd = mc.rep(w_t, dtype=ttnn.bfloat8_b)
ckc = fl_hc.ckc()
ref = torch.nn.functional.silu(hn_t.float() @ ttnn.to_torch(ttnn.get_device_tensors(wd)[0]).float())
def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 6)
def ttime(fn, n=10):
    fn(); sync()
    tid = ttnn.begin_trace_capture(m, cq_id=0)
    for _ in range(n): fn()
    ttnn.end_trace_capture(m, tid, cq_id=0)
    ts = []
    for _ in range(9):
        t0 = time.time(); ttnn.execute_trace(m, tid, cq_id=0, blocking=False); sync(); ts.append(time.time() - t0)
    ttnn.release_trace(m, tid)
    return round(float(np.median(ts)) / n * 1e6, 1)
res = {}
try:
    for bw in [1, 2, 4, 8, 16, 32]:
        mmcfg.BEST_BW[(HC_W, HC_LOWRANK)] = bw
        mmcfg._cache.clear()
        cfg = fl_hc._cfg(m, HC_LOWRANK, HC_W, ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU))
        L1 = ttnn.L1_MEMORY_CONFIG
        f = lambda: ttnn.matmul(hn, wd, program_config=cfg, compute_kernel_config=ckc, memory_config=L1)
        y = ttnn.to_torch(ttnn.get_device_tensors(f())[0]).float()[0, 0]
        res[bw] = dict(pcc=pcc(y, ref), us=ttime(f))
        print("[p2-bw] mm1 bw", bw, res[bw], flush=True)
finally:
    json.dump(res, open(f"/out/p2/bw_{TAG}.json", "w"), indent=1)
    mc.close(); print("[p2-bw] DONE", flush=True)
