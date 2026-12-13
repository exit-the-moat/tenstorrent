"""bsfp4 S50: PFX v3 vs the BF8 stack path (BsDec + ExpertMM) and vs an fp32 host reference of the bsfp4 weights:
rel errors and timing, gate_up and down shapes (NSL slots)."""
import os, sys, time, torch, ttnn
sys.path.insert(0, "/w/model-bsfp4")
import ink_w as W
import ink_bsfp4 as B
from ink_bsdec import BsDec
from ink_moe import ExpertMM
from ink_pfx import PfxMM
dev = ttnn.open_device(device_id=0, l1_small_size=32768)
L = int(os.environ.get("LAYER", "7"))
NSL = int(os.environ.get("NSL", "128"))
bd = BsDec(dev)
emm = ExpertMM(dev, D=4)
px = PfxMM(dev, bd)
torch.manual_seed(0)
def tm(fn, n=5):
    fn(); ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t0) / n
for which in ("gu", "dn"):
    w = B.load(dev, L, which)
    K = w.K
    sid = torch.sort(torch.randint(0, W.E, (NSL,))).values
    used = torch.unique(sid)
    pos = torch.zeros(W.E, dtype=torch.int32)
    pos[used] = torch.arange(len(used), dtype=torch.int32)
    xh = torch.randn(1, NSL, 32, K).bfloat16()
    xs = ttnn.from_torch(xh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    sp = torch.zeros(128, dtype=torch.int32); sp[:NSL] = pos[sid]
    idt = ttnn.from_torch(sp.reshape(1, 1, 1, 128), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    se = torch.zeros(128, dtype=torch.int32); se[:NSL] = sid
    ide = ttnn.from_torch(se.reshape(1, 1, 1, 128), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    stack = bd(w, used.tolist(), layer=L, which=which)
    y0 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NSL, 32, w.N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    emm(xs, stack, idt, NSL, False, out=y0, nslot_ct=128)
    y1 = px(xs, w, ide, NSL, nslot_ct=128, layer=L, which=which, ver=1)
    y3 = px(xs, w, ide, NSL, nslot_ct=128, layer=L, which=which, ver=3)
    a, b, c = (ttnn.to_torch(t).float().reshape(NSL, 32, -1) for t in (y0, y1, y3))
    # fp32 reference: the decoded BF8 stack is BF8-rounded; reference = host dequant in fp32 via the stack's source
    st = ttnn.to_torch(stack).float()   # [1, 128, K, N] BF8 weights (positions)
    ref = torch.stack([xh[0, s].float() @ st[0, int(pos[sid[s]])] for s in range(NSL)])
    rel = lambda u, v: ((u - v).norm() / v.norm()).item()  # noqa: E731
    if os.environ.get("EXACT"):   # exact fp32 bsfp4 weights (ink_w.experts)
        ex = W.experts(L, used.tolist())[0 if which == "gu" else 1]   # [u, N, K]
        rx = torch.stack([xh[0, s].float() @ ex[int(pos[sid[s]])].t() for s in range(NSL)])
        print(f"EXACT {which}: stack {rel(a, rx):.2e}  v3 {rel(c, rx):.2e}", flush=True)
    print(f"PFX3 {which}: v1 bitwise to stack {bool(torch.equal(a, b))}; rel v3 vs stack {rel(c, a):.2e}, "
          f"stack vs fp32(BF8 W) {rel(a, ref):.2e}, v3 vs fp32(BF8 W) {rel(c, ref):.2e}; finite {bool(torch.isfinite(c).all())}", flush=True)
    if os.environ.get("DBG"):
        ct = c.reshape(NSL, 32, -1, 32).transpose(1, 3).reshape(NSL, 32, -1)   # tile-wise transpose
        cc_ = lambda u, v: torch.nn.functional.cosine_similarity(u.flatten(), v.flatten(), dim=0).item()  # noqa: E731
        print(f"DBG {which}: cos(v3, stack) {cc_(c, a):.4f}, cos(v3 tile-T, stack) {cc_(ct, a):.4f}, scale v3/stack {(c.norm() / a.norm()).item():.4f}, "
              f"tile-T scale {(ct.norm()/a.norm()).item():.4f}", flush=True)
        continue
    if os.environ.get("PROF"):
        px(xs, w, ide, NSL, out=y3, nslot_ct=128, layer=L, which=which, ver=3); ttnn.synchronize_device(dev); ttnn.ReadDeviceProfiler(dev); break
    told = tm(lambda: (bd(w, used.tolist(), layer=L, which=which), emm(xs, stack, idt, NSL, False, out=y0, nslot_ct=128)))
    t1 = tm(lambda: px(xs, w, ide, NSL, out=y1, nslot_ct=128, layer=L, which=which, ver=1))
    t3 = tm(lambda: px(xs, w, ide, NSL, out=y3, nslot_ct=128, layer=L, which=which, ver=3))
    print(f"PFX3 {which} {NSL} slots ({len(used)} experts): bsdec + emm {told * 1e3:.2f} ms, v1 {t1 * 1e3:.2f} ms, v3 {t3 * 1e3:.2f} ms", flush=True)
ttnn.close_device(dev); print("PFX3_DONE")
