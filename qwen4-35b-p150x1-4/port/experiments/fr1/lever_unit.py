"""fr1: DF2_GDNFUSE end-to-end unit check on one card with a synthetic GDN layer.

Builds a fake module with the real op shapes (nh=8, nv=16, dk=dv=128, conv 4, H=256 in/out) and random
bf16 weights in the same layouts build_gdn_tp produces, then runs fl_gdn2.gdn_rows with the composite
(GDN_FUSE=False) and the fused op (GDN_FUSE=True) on the same x and state. Compares per-row outputs,
final state, and the fused per-token rows against the composite per-row snapshots.
"""
import torch
import ttnn

import fl_gdn2

dev = ttnn.open_device(device_id=0)

H, NH, NV, DK, DV, KS = 256, 8, 16, 128, 128, 4
QK = NH * DK          # 1024
VD = NV * DV          # 2048
QKV = 2 * QK + VD     # 4096


def dev_t(t, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev)


class NS:
    pass


def make_g(seed):
    torch.manual_seed(seed)
    g = NS()
    w = NS()
    w.qkv_proj_weight = dev_t(torch.randn(H, QKV) * 0.05)
    w.ab_proj_weight = dev_t(torch.randn(H, 2 * NV) * 0.05)
    w.g_proj_weight = dev_t(torch.randn(H, VD) * 0.05)
    w.o_proj_weight = dev_t(torch.randn(VD, H) * 0.05)
    w.A_neg = dev_t(-torch.rand(1, NV) * 0.2 - 0.02)
    w.dt_bias = dev_t(torch.randn(NV) * 0.5)
    w.o_norm_weight = dev_t(torch.randn(DV) * 0.2 + 1.0)
    w.fused_conv_weight_taps = [dev_t(torch.randn(1, 1, QKV) * 0.1) for _ in range(KS)]
    w.fused_conv_bias_dev = None
    g.weights = w
    cfg = NS()
    cfg.q_dim, cfg.k_dim = QK, QK
    g.cfg = cfg
    g.num_heads, g.num_v_heads = NH, NV
    g.head_k_dim, g.head_v_dim = DK, DV
    g.conv_kernel_size, g.norm_eps = KS, 1e-5
    g.device = dev
    g.compute_kernel_config_decode = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, packer_l1_acc=True)
    g.recurrent_state = dev_t(torch.randn(1, NV, DK, DV) * 0.05, dtype=ttnn.float32)
    g.fused_conv_state = dev_t(torch.randn(1, KS - 1, QKV) * 0.1)
    g.split_conv_state = None
    g.use_inplace_state = True
    return g


def clone_state(g):
    g.recurrent_state = dev_t(ttnn.to_torch(g.recurrent_state).clone(), dtype=g.recurrent_state.dtype)
    g.fused_conv_state = dev_t(ttnn.to_torch(g.fused_conv_state).clone())


def pcc(a, b):
    a = torch.as_tensor(a).flatten().double(); b = torch.as_tensor(b).flatten().double()
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def maxd(a, b):
    return float((torch.as_tensor(a).float() - torch.as_tensor(b).float()).abs().max())


def snaps_for(g, R):
    return [(dev_t(torch.zeros_like(ttnn.to_torch(g.recurrent_state)), dtype=g.recurrent_state.dtype),
             dev_t(torch.zeros_like(ttnn.to_torch(g.fused_conv_state))) if False else
             ttnn.zeros(list(g.fused_conv_state.shape), dtype=g.fused_conv_state.dtype,
                        layout=ttnn.TILE_LAYOUT, device=dev))
            for _ in range(R - 1)]


def run(R, seed, xseed):
    torch.manual_seed(xseed)
    x = dev_t(torch.randn(1, R, H))
    base = torch.manual_seed(1000 + seed)
    g0 = make_g(1000 + seed)
    g_c = make_g(1000 + seed)   # same random weights (seeded), independent state
    g_f = make_g(1000 + seed)
    assert pcc(ttnn.to_torch(g_c.weights.qkv_proj_weight), ttnn.to_torch(g_f.weights.qkv_proj_weight)) > 0.999
    fl_gdn2.GDN_FUSE = False
    sc = snaps_for(g_c, R)
    oc = fl_gdn2.gdn_rows(g_c, x, sc)
    fl_gdn2.GDN_FUSE = True
    sf = snaps_for(g_f, R)
    of = fl_gdn2.gdn_rows(g_f, x, sf)
    oc, of = ttnn.to_torch(oc).float(), ttnn.to_torch(of).float()
    stc = ttnn.to_torch(g_c.recurrent_state).float()
    stf = ttnn.to_torch(g_f.recurrent_state).float()
    print(f"[R={R}] o pcc={pcc(of, oc):.7f} max|d|={maxd(of, oc):.3e} | final state pcc={pcc(stf, stc):.7f} "
          f"max|d|={maxd(stf, stc):.3e} | out range {float(oc.abs().max()):.2f}", flush=True)
    if R > 1:
        fst = ttnn.to_torch(g_f._fused_states).float()          # [1,R,NV,DK,DV]
        for r in range(R - 1):
            snap = ttnn.to_torch(sc[r][0]).float()
            print(f"    row {r}: snapped state pcc={pcc(fst[:, r], snap):.7f} max|d|={maxd(fst[:, r], snap):.3e}", flush=True)
        # rollback path as flash_tp_spec.restore does it
        keep = 3
        shp = list(g_f._fused_states.shape)
        sr = ttnn.reshape(ttnn.slice(g_f._fused_states, [0, keep - 1, 0, 0, 0], [1, keep] + shp[2:]),
                          [1, NV, DK, DV])
        sr = ttnn.to_torch(sr).float()
        print(f"    restore keep={keep}: pcc={pcc(sr, ttnn.to_torch(sc[keep-1][0]).float()):.7f} "
              f"max|d|={maxd(sr, ttnn.to_torch(sc[keep-1][0]).float()):.3e}", flush=True)
    return oc, of


run(8, 1, 11)
run(1, 2, 12)
print("DONE", flush=True)
