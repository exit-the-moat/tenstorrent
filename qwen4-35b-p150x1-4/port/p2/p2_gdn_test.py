# P2-prep: GDN decode, drama3 fused kernel (gdn_decode v1 / v3) at Qwen4 sizes (16 key / 32 value heads x 128),
# one layer, random weights and state, vs a torch fp32 recurrence on the device's own bf16 inputs/state.
# run: job_card1.sh gdn_<VER> env TAG=<VER> DRAMA3_GDN_FUSED_V=<VER> FLASH_MODEL=/w/ref python3 /w/p2/p2_gdn_test.py
import os, sys, json, time, types
import numpy as np, torch, ttnn
import torch.nn.functional as F
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model"); sys.path.insert(0, "/w/p2")
from p2_mesh import MC
from models.demos.blackhole.drama3.tt.gdn_fused_decode import FusedGDNDecode

TAG = os.environ.get("TAG", "v")
STEPS = int(os.environ.get("STEPS", "3"))
os.makedirs("/out/p2", exist_ok=True)
torch.manual_seed(0)
mc = MC(trace_mb=64)
mesh = mc.mesh
sync = lambda: ttnn.synchronize_device(mesh)
out = dict(TAG=TAG, ver=os.environ.get("DRAMA3_GDN_FUSED_V", "1"), steps=[])
EPS = 1e-6


def up(t):
    return ttnn.from_torch(t.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def h(t):
    return ttnn.to_torch(t).float()


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return round(float((a @ b) / (a.norm() * b.norm() + 1e-30)), 6)


def torch_ref(mega, Q, taps, S, aneg, dtb, onw, eps):
    # same fp32 recurrence as drama3 tests/check_gdn_fused.py torch_ref (16 key heads repeated to 32 value heads)
    x = mega[:8192]
    a, b, z = mega[8192:8224], mega[8224:8256], mega[8256:8256 + 4096]
    y = F.silu(Q[0] + taps[3] * x)
    Qn = [Q[1] + taps[2] * x, Q[2] + taps[1] * x, taps[0] * x]
    q = y[:2048].reshape(16, 128).repeat_interleave(2, 0)
    k = y[2048:4096].reshape(16, 128).repeat_interleave(2, 0)
    v = y[4096:].reshape(32, 128)
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * 128 ** -0.5
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    beta = torch.sigmoid(b)
    decay = torch.exp(aneg * F.softplus(a + dtb))
    sd = S * decay[:, None, None]
    u = beta[:, None] * (v - torch.einsum("hk,hkv->hv", k, sd))
    Sn = sd + k[:, :, None] * u[:, None, :]
    o = torch.einsum("hk,hkv->hv", q, Sn)
    o = o / torch.sqrt((o * o).mean(-1, keepdim=True) + eps) * onw
    o = o * F.silu(z.reshape(32, 128))
    return o.reshape(-1), Sn, Qn


class QL(list):
    pass


try:
    from models.demos.blackhole.drama3.tt import gdn_fused_decode as gfd  # noqa: F401  (import check)
    H, Hk, K, V = 32, 16, 128, 128
    aneg = -torch.rand(H) * 0.9 - 0.1
    dtb = torch.randn(H) * 0.3
    onw = 1.0 + torch.randn(V) * 0.1
    taps = [torch.randn(8192) * 0.3 for _ in range(4)]
    S0 = torch.randn(H, K, V) * 0.05
    Q0 = [torch.randn(8192) * 0.5 for _ in range(3)]
    W = types.SimpleNamespace(mega_fused_weight=object(), fused_conv_bias_dev=None, mega_qkv_dim=8192,
                              A_neg=up(aneg.view(1, 1, H)), dt_bias=up(dtb.view(1, 1, H)),
                              o_norm_weight=up(onw.view(1, 1, V)),
                              fused_conv_weight_taps=[up(t.view(1, 1, 8192)) for t in taps])
    qs = QL([up(q.view(1, 1, 8192)) for q in Q0])
    qs.partial_sums = True
    dn = types.SimpleNamespace(num_v_heads=H, num_heads=Hk, head_k_dim=K, head_v_dim=V, norm_eps=EPS, weights=W,
                               split_conv_state=qs, recurrent_state=up(S0.reshape(H * K, V)))
    fused = FusedGDNDecode(dn, mesh)
    out["cores"] = len(fused.cores)
    for step in range(STEPS):
        mega_t = torch.randn(1, 1, 12352) * 0.8
        mega = up(mega_t)
        # read the inputs BEFORE the call: the kernel updates the state (S, conv Q) in place
        mega_h = h(mega).flatten()[:12352]
        S_h = h(dn.recurrent_state).reshape(H, K, V)
        Q_h = [h(q).flatten()[:8192] for q in dn.split_conv_state]
        taps_h = [h(t).flatten()[:8192] for t in W.fused_conv_weight_taps]
        aneg_h = h(W.A_neg).flatten()[:H]
        dtb_h = h(W.dt_bias).flatten()[:H]
        onw_h = h(W.o_norm_weight).flatten()[:V]
        o_dev = fused(mega)
        sync()
        ref_o, ref_S, ref_Q = torch_ref(mega_h, Q_h, taps_h, S_h, aneg_h, dtb_h, onw_h, EPS)
        o_d = h(o_dev).flatten()[:H * V]
        S_d = h(dn.recurrent_state).reshape(H, K, V)
        r = dict(step=step, o_pcc=pcc(o_d, ref_o), o_maxabs=round(float((o_d - ref_o).abs().max()), 5),
                 o_ref_absmax=round(float(ref_o.abs().max()), 4), S_pcc=pcc(S_d, ref_S),
                 S_maxabs=round(float((S_d - ref_S).abs().max()), 5),
                 Q_pcc=[pcc(h(q).flatten()[:8192], rq) for q, rq in zip(dn.split_conv_state, ref_Q)])
        # reference state for the next step = device state read back (as the drama3 check does)
        print("[p2-gdn]", json.dumps(r), flush=True)
        out["steps"].append(r)
    # timing: trace of 10 decode calls (state drifts; timing only)
    fused(mega); sync()
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(10):
        fused(mega)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ts = []
    for _ in range(9):
        t0 = time.time(); ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False); sync(); ts.append(time.time() - t0)
    ttnn.release_trace(mesh, tid)
    out["us_per_call"] = round(float(np.median(ts)) / 10 * 1e6, 1)
    print("[p2-gdn] us_per_call", out["us_per_call"], flush=True)
except Exception as e:
    import traceback
    out["error"] = repr(e)[:500]
    traceback.print_exc()
finally:
    json.dump(out, open(f"/out/p2/gdn_{TAG}.json", "w"), indent=1)
    mc.close()
    print("[p2-gdn] DONE", flush=True)
