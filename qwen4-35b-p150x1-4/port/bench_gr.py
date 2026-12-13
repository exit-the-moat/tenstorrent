# flash1: Gated Residual variants: (a) current batched [1,4,1,2560] form, (b) the same with tuned matmul configs,
# (c) flat [1,1,1,10240] form with plain 2D matmuls. Device time (traced) and agreement with (a).
import os, sys, time
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_card as fc
from flash_card import GatedResidual, H, HC, PFX, CACHE, up, ckc, hf, EPS

dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=64 << 20)
L = 0
p = f"{PFX}layers.{L}.attn_hyper_connection"
sd = hf([k for k in fc.WMAP if k.startswith(p + ".")])
E4 = torch.zeros(1, HC, 32, H)
for j in range(HC):
    E4[0, j, j, :] = 1.0
E4t = up(dev, E4)
gr = GatedResidual(dev, sd, p, CACHE / "L00", E4=E4t)
torch.manual_seed(0)
hh = torch.randn(1, HC, 1, H, dtype=torch.bfloat16)
h4 = ttnn.from_torch(hh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
hflat = ttnn.from_torch(hh.reshape(1, 1, 1, HC * H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)


class GRFlat:
    def __init__(self):
        nw = sd[f"{p}.hc_norm.weight"].float() + 1.0
        self.nw = up(dev, nw.view(1, 1, 1, HC * H).to(torch.bfloat16))
        G = torch.zeros(HC * H, 32)
        for j in range(HC):
            G[j * H:(j + 1) * H, j] = 1.0 / H
        self.G = up(dev, G)                                        # mean of squares per stream
        Gt = torch.zeros(32, HC * H)
        for j in range(HC):
            Gt[j, j * H:(j + 1) * H] = 1.0
        self.Gt = up(dev, Gt)                                      # per-stream scalar -> its 2560 columns
        self.wd = up(dev, sd[f"{p}.input_mix_weight_down.weight"].T, ttnn.bfloat8_b)     # [10240, 320]
        self.wu = up(dev, sd[f"{p}.input_mix_weight_up.weight"].T, ttnn.bfloat8_b)       # [320, 10240]
        self.wi = up(dev, torch.nn.functional.pad(sd[f"{p}.block_inject_weight.weight"].T, (0, 28)), ttnn.bfloat8_b)   # [10240, 32]

    def __call__(self, h):
        c = ckc()
        ms = ttnn.matmul(ttnn.multiply(h, h), self.G, compute_kernel_config=c, dtype=ttnn.float32)     # [1,1,1,32]
        r = ttnn.rsqrt(ttnn.add(ms, EPS))
        rx = ttnn.matmul(ttnn.typecast(r, ttnn.bfloat16), self.Gt, compute_kernel_config=c)           # [1,1,1,10240]
        hn = ttnn.multiply(ttnn.multiply(h, rx), self.nw)
        z = ttnn.silu(ttnn.multiply(ttnn.matmul(hn, self.wd, compute_kernel_config=c), 1.0 / HC))
        g = ttnn.sigmoid(ttnn.matmul(z, self.wu, compute_kernel_config=c))
        prod = ttnn.multiply(g, hn)
        mixed = ttnn.slice(prod, [0, 0, 0, 0], [1, 1, 1, H])
        for j in range(1, HC):
            mixed = ttnn.add(mixed, ttnn.slice(prod, [0, 0, 0, j * H], [1, 1, 1, (j + 1) * H]))
        mixed = ttnn.multiply(mixed, 1.0 / HC)
        l = ttnn.matmul(hn, self.wi, compute_kernel_config=c)
        inj = ttnn.multiply(ttnn.sigmoid(ttnn.multiply(l, 1.0 / HC)), 2.0)
        injb = ttnn.matmul(inj, self.Gt, compute_kernel_config=c)                                     # [1,1,1,10240]
        return mixed, injb


flat = GRFlat()

def timeit(f):
    f(); ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(10):
        f()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t = time.time()
    for _ in range(5):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    ttnn.release_trace(dev, tid)
    return (time.time() - t) / 50 * 1e6

ma, ia = gr(h4)
mb, ib = flat(hflat)
ma_t, mb_t = ttnn.to_torch(ma).float().reshape(-1), ttnn.to_torch(mb).float().reshape(-1)
ia_t, ib_t = ttnn.to_torch(ia).float().reshape(-1), ttnn.to_torch(ib).float().reshape(-1)
pc = lambda a, b: torch.corrcoef(torch.stack([a, b]))[0, 1].item()
print(f"[gr] mixed pcc flat vs batched {pc(ma_t, mb_t):.6f}, inject pcc {pc(ia_t, ib_t):.6f}, inject max diff {(ia_t-ib_t).abs().max():.4f}", flush=True)
# reference in torch (fp32)
x = hh.float().reshape(HC, H)
w = sd[f"{p}.hc_norm.weight"].float().view(HC, H) + 1
hn = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w).reshape(-1).to(torch.bfloat16).float()
z = torch.nn.functional.silu(sd[f"{p}.input_mix_weight_down.weight"].float() @ hn / HC)
g = torch.sigmoid(sd[f"{p}.input_mix_weight_up.weight"].float() @ z)
mref = (g * hn).view(HC, H).mean(0)
print(f"[gr] mixed pcc vs torch: batched {pc(ma_t, mref):.6f}, flat {pc(mb_t, mref):.6f}", flush=True)
print(f"[gr] batched {timeit(lambda: gr(h4)):.1f} us", flush=True)
print(f"[gr] flat    {timeit(lambda: flat(hflat)):.1f} us", flush=True)
out = ttnn.from_torch(torch.randn(1, 1, 1, H, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
print(f"[gr] inject batched {timeit(lambda: GatedResidual.inject(h4, ia, out)):.1f} us", flush=True)
print(f"[gr] inject flat    {timeit(lambda: ttnn.add(hflat, ttnn.multiply(ib, ttnn.concat([out, out, out, out], dim=-1)))):.1f} us", flush=True)
ttnn.close_device(dev)
print("GR_DONE")
