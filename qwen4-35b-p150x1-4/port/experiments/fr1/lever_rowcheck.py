"""fr1: DF2_GDNFUSE rowcheck on the synthetic GDN layer — 64 random + 64 tie-heavy positions.

Composite (flag off) vs fused (flag on) on the same synthetic layer (real op shapes, random bf16 weights)
and the same x/state. Reports per-row output value diffs and argmax-id diffs through a fixed random
[H -> 4096] projection (a proxy for the next-token argmax; the real GSM-10 gate runs later, 2-card).
"""
import torch
import ttnn

import fl_gdn2

dev = ttnn.open_device(device_id=0)

H, NH, NV, DK, DV, KS = 256, 8, 16, 128, 128, 4
QK = NH * DK
VD = NV * DV
QKV = 2 * QK + VD
VOC = 4096
POS = 64


def dev_t(t, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev)


class NS:
    pass


torch.manual_seed(4242)
PROJ = torch.randn(H, VOC)


def make_g(seed=1000):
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
    cfg = NS(); cfg.q_dim, cfg.k_dim = QK, QK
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


def snaps_for(g, R):
    return [(ttnn.zeros(list(g.recurrent_state.shape), dtype=g.recurrent_state.dtype,
                        layout=ttnn.TILE_LAYOUT, device=dev),
             ttnn.zeros(list(g.fused_conv_state.shape), dtype=g.fused_conv_state.dtype,
                        layout=ttnn.TILE_LAYOUT, device=dev)) for _ in range(R - 1)]


def pcc(a, b):
    a = torch.as_tensor(a).flatten().double(); b = torch.as_tensor(b).flatten().double()
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def one(x_host):
    R = x_host.shape[1]
    x_c = dev_t(x_host)
    x_f = dev_t(x_host)
    g_c, g_f = make_g(), make_g()
    fl_gdn2.GDN_FUSE = False
    oc = fl_gdn2.gdn_rows(g_c, x_c, snaps_for(g_c, R))
    fl_gdn2.GDN_FUSE = True
    of = fl_gdn2.gdn_rows(g_f, x_f, snaps_for(g_f, R))
    oc, of = ttnn.to_torch(oc).float(), ttnn.to_torch(of).float()
    return oc, of


def check(tag, xs):
    ndiff, rows, md, pcs = 0, 0, 0.0, []
    for x in xs:
        oc, of = one(x)
        lg_c = oc.reshape(-1, H) @ PROJ
        lg_f = of.reshape(-1, H) @ PROJ
        ndiff += int((lg_c.argmax(-1) != lg_f.argmax(-1)).sum())
        rows += lg_c.shape[0]
        md = max(md, float((oc - of).abs().max()))
        pcs.append(pcc(of, oc))
    print(f"[{tag}] positions {rows} | argmax id diffs {ndiff}/{rows} | max|d| {md:.3e} | "
          f"mean row pcc {sum(pcs)/len(pcs):.7f}", flush=True)


torch.manual_seed(7)
rand_x = [torch.randn(1, 8, H).bfloat16() for _ in range(POS // 8)]

# tie-heavy: small-magnitude inputs, two rows per position differ only below bf16 resolution
base = torch.randn(1, 8, H) * 0.01
tie_x = []
for i in range(POS // 8):
    x = base.clone()
    x[:, :, :] += torch.randn(1, 8, H) * 1e-5
    tie_x.append(x.bfloat16())

check("random", rand_x)
check("tie-heavy", tie_x)

ttnn.close_device(dev)
print("DONE", flush=True)
