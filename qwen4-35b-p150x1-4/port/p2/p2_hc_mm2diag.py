# P2-prep: fused HC pre (hcpre_*) and the mm1 / mm2 matmuls at Qwen4 sizes, synthetic weights, vs torch.
# run inside /opt/qwen4/run.sh with CARDS=1: python3 /w/p2_hc_test.py  -> /out/p2/hc_<TAG>.json
import os, sys, json, time
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_tp as ft
sys.path.insert(0, "/w/p2")
from p2_mesh import MC
from flash_card import H, HC, EPS
from flash_cfg import HC_W, HC_LOWRANK, HC_ZW
import fl_hc
import mmcfg

TAG = os.environ.get("TAG", "v")
os.makedirs("/out/p2", exist_ok=True)
torch.manual_seed(0)
mc = MC(trace_mb=64)
sync = lambda: ttnn.synchronize_device(mc.mesh)
R = int(os.environ.get("ROWS", "3"))
out = dict(H=H, HC=HC, HC_W=HC_W, NCH=fl_hc.NCH, TPC=fl_hc.TPC, ROWS=R)


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 6)


def ttime(fn, n=20):
    fn(); sync()
    tid = ttnn.begin_trace_capture(mc.mesh, cq_id=0)
    for _ in range(n):
        fn()
    ttnn.end_trace_capture(mc.mesh, tid, cq_id=0)
    ts = []
    for _ in range(9):
        t0 = time.time(); ttnn.execute_trace(mc.mesh, tid, cq_id=0, blocking=False); sync(); ts.append(time.time() - t0)
    ttnn.release_trace(mc.mesh, tid)
    return round(float(np.median(ts)) / n * 1e6, 1)  # us per call (trace of n calls)


class G:  # stand-in for flash_card.GatedResidual with synthetic weights
    pass


try:
    for combine in (False,):
        gr = G()
        gr.combine = combine
        gr.wdi = mc.rep((torch.randn(HC * H, HC_ZW) * 0.02).to(torch.bfloat16), dtype=ttnn.bfloat8_b)
        gr.nw = mc.rep((1.0 + torch.randn(HC, H) * 0.1).to(torch.bfloat16))
        gr.wu = mc.rep((torch.randn(HC_LOWRANK, HC * H) * 0.02).to(torch.bfloat16), dtype=ttnn.bfloat8_b)
        hc = fl_hc.HCFused(gr, mc.mesh)
        wd4 = ttnn.to_torch(ttnn.get_device_tensors(hc.wd4)[0]).float()   # [HC*H, 256] bf8 values
        nw = ttnn.to_torch(ttnn.get_device_tensors(hc.nw32)[0]).float()[0, :, 0, :]  # [HC, H]
        wu = ttnn.to_torch(ttnn.get_device_tensors(hc.wu)[0]).float()
        h_t = (torch.randn(1, HC, R, H) * 0.3 + torch.randn(1, HC, 1, H) * 0.2).to(torch.bfloat16)
        h = mc.rep(h_t)
        L1 = ttnn.L1_MEMORY_CONFIG
        hn = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, HC * H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mc.mesh, L1)
        hc.pre(h, hn)
        hn_d = ttnn.to_torch(ttnn.get_device_tensors(hn)[0]).float()[0, 0]  # [R, HC*H]
        x = h_t.float()[0]  # [HC, R, H]
        ref_hn = (x / torch.sqrt((x * x).mean(-1, keepdim=True) + EPS) * nw[:, None, :]).permute(1, 0, 2).reshape(R, HC * H)
        r = dict(combine=combine, pre_pcc=pcc(hn_d, ref_hn), pre_maxabs=round(float((hn_d - ref_hn).abs().max()), 5))
        # mm1: z = silu(hn @ wd4), mm2: g = sigmoid(z @ wu) (same program configs as HCFused.__call__)
        z = ttnn.matmul(hn, hc.wd4, program_config=hc.c_mm1, compute_kernel_config=hc.ckc, memory_config=L1)
        z_d = ttnn.to_torch(ttnn.get_device_tensors(z)[0]).float()[0, 0]
        ref_z = torch.nn.functional.silu(ref_hn @ wd4)
        r["mm1_pcc"] = pcc(z_d, ref_z)
        g = ttnn.matmul(z, hc.wu, program_config=hc.c_mm2, compute_kernel_config=hc.ckc, memory_config=L1)
        g_d = ttnn.to_torch(ttnn.get_device_tensors(g)[0]).float()[0, 0]
        ref_g = torch.sigmoid(z_d @ wu) if False else torch.sigmoid(z_d @ wu)  # z taken from device: isolates mm2
        r["mm2_pcc"] = pcc(g_d, ref_g)
        # mm2 diagnostics: pre-activation (same matmul, no fused sigmoid), sigmoid of the device pre-activation, bf16 rounding
        pre_t = ttnn.matmul(z, hc.wu, program_config=mmcfg.cfg1d(mc.mesh, HC_W, HC_LOWRANK), compute_kernel_config=hc.ckc, memory_config=L1)
        pre_d = ttnn.to_torch(ttnn.get_device_tensors(pre_t)[0]).float()[0, 0]
        ref_pre = z_d @ wu
        r["pre_pcc"] = pcc(pre_d, ref_pre)
        r["pre_maxabs"] = round(float((pre_d - ref_pre).abs().max()), 5)
        r["pre_std"] = round(float(ref_pre.std()), 4)
        r["g_std"] = round(float(ref_g.std()), 5)
        r["g_maxabs_err"] = round(float((g_d - ref_g).abs().max()), 5)
        r["g_mean_abs_err"] = round(float((g_d - ref_g).abs().mean()), 6)
        r["g_pcc_vs_sigmoid_of_dev_pre"] = pcc(g_d, torch.sigmoid(pre_d))
        r["pcc_bf16_rounded_ref_vs_ref"] = pcc(ref_g.to(torch.bfloat16).float(), ref_g)
        r["g_pcc_vs_bf16_rounded_ref"] = pcc(g_d, ref_g.to(torch.bfloat16).float())
        print("[p2-mm2]", json.dumps(r), flush=True)
        r["us_pre"] = ttime(lambda: hc.pre(h, hn))
        r["us_mm1"] = ttime(lambda: ttnn.matmul(hn, hc.wd4, program_config=hc.c_mm1, compute_kernel_config=hc.ckc, memory_config=L1))
        r["us_mm2"] = ttime(lambda: ttnn.matmul(z, hc.wu, program_config=hc.c_mm2, compute_kernel_config=hc.ckc, memory_config=L1))
        out[f"combine{int(combine)}"] = r
        print("[p2-hc]", json.dumps(r), flush=True)
finally:
    json.dump(out, open(f"/out/p2/hc_{TAG}.json", "w"), indent=1)
    mc.close()
    print("[p2-hc] DONE", flush=True)
