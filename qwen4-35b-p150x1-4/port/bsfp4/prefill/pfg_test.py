"""bsfp4 PF1 gate: PfgMM (grouped, decode once per group column) vs today's prefill expert path on the same slots:
gate_up = PfxMM v3 -> CSwiGLU (full) -> a_ref; down = PfxMM v3 -> o_ref. PCC per visit over the valid slot rows, M = 512 /
2048 tokens, routing = random top-8 (PFG_ROUTE=rand) or the real router on a real 8k prompt's hidden rows
(PFG_ROUTE=router: random rows through the layer's router; the real prompt case runs inside the prefill). Then
synced ms per phase (median of 5), layer 7 (bsfp4)."""
import os, sys, time, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
import torch
import ttnn
import ink_w as W
import ink_bsfp4 as B
from ink_bsdec import BsDec
from ink_pfx import PfxMM
from ink_cswiglu import CSwiGLU
from ink_pfg import PfgMM

dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=16 * 1024 * 1024)
L = int(os.environ.get("PFG_LAYER", "7"))
gu, dn = B.load(dev, L, "gu"), B.load(dev, L, "dn")
bd = BsDec(dev)
pfx = PfxMM(dev, bd)
csw = CSwiGLU(dev, n_cores=96, gcap=W.GCAP, ucap=W.UCAP, full=True)
pfg = PfgMM(dev, bd, gcap=W.GCAP, ucap=W.UCAP)
il = dn.K
torch.manual_seed(0)


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def slots_of(ids, M):
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    cnt = torch.bincount(flat, minlength=W.E)
    start = torch.cumsum(cnt, 0) - cnt
    rank = torch.empty_like(flat)
    rank[order] = torch.arange(flat.numel()) - start[flat[order]]
    ngrp = (cnt + 31) // 32
    gstart = torch.cumsum(ngrp, 0) - ngrp
    slot = gstart[flat] + rank // 32
    S = int(ngrp.sum())
    sid = torch.repeat_interleave(torch.arange(W.E), ngrp)
    gidx = torch.zeros(S * 32, dtype=torch.int32)
    gidx[slot * 32 + rank % 32] = (torch.arange(flat.numel()) // W.K).int()
    valid = torch.zeros(S * 32, dtype=torch.bool)
    valid[slot * 32 + rank % 32] = True
    slots_of.last = (slot, rank)
    return S, sid, gidx, valid


def timed(f, n=5):
    f(); ttnn.synchronize_device(dev)
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ttnn.synchronize_device(dev); ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


for M in [int(v) for v in os.environ.get("PFG_M", "512,2048").split(",")]:
    X = (torch.randn(M, W.H) * 0.5).bfloat16()
    if os.environ.get("PFG_ROUTE", "router") == "router":
        import ink_w as W_
        fh = W_.f()
        key = next(k for k in fh.keys() if k.startswith(f"model.llm.layers.{L}.mlp.") and ("router" in k or "gate.weight" in k) and k.endswith("weight"))
        r = fh.get_tensor(key).float()   # [E, H]
        print(f"PFG router weight {key} {tuple(r.shape)}", flush=True)
        lg = X.float() @ r.t()
        ids = torch.topk(torch.sigmoid(lg), W.K, dim=-1).indices
    else:
        ids = torch.stack([torch.randperm(W.E)[:W.K] for _ in range(M)])
    S, sid, gidx, valid = slots_of(ids, M)
    cnt = torch.bincount(ids.reshape(-1), minlength=W.E)
    xrm = ttnn.from_torch(X.reshape(M, W.H), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    gi = ttnn.from_torch(gidx.reshape(1, -1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    xs = ttnn.reshape(ttnn.embedding(gi, xrm, layout=ttnn.TILE_LAYOUT), (1, S, 32, W.H))
    sidl = sid.tolist()
    # reference: today's path (slot chunks of <= 128 slots as moe_emm)
    def ref_gu():
        outs = []
        for c0 in range(0, S, 128):
            c1 = min(S, c0 + 128)
            xsc = ttnn.slice(xs, (0, c0, 0, 0), (1, c1, 32, W.H))
            sp = torch.zeros(128, dtype=torch.int32); sp[:c1 - c0] = sid[c0:c1]
            idt = ttnn.from_torch(sp.reshape(1, 1, 1, 128), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            y = pfx(xsc, gu, idt, c1 - c0, nslot_ct=128, layer=L, which="gu")
            outs.append(csw(y))
        return outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=1)
    def ref_dn(a):
        outs = []
        for c0 in range(0, S, 128):
            c1 = min(S, c0 + 128)
            ac = ttnn.slice(a, (0, c0, 0, 0), (1, c1, 32, il))
            sp = torch.zeros(128, dtype=torch.int32); sp[:c1 - c0] = sid[c0:c1]
            idt = ttnn.from_torch(sp.reshape(1, 1, 1, 128), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            outs.append(pfx(ac, dn, idt, c1 - c0, nslot_ct=128, layer=L, which="dn"))
        return outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=1)
    a_ref = ref_gu()
    a_new = pfg(xs, gu, sidl, S, True, layer=L, which="gu")
    vr = valid.reshape(S, 32)
    ar = ttnn.to_torch(a_ref).float().reshape(S, 32, -1)[vr]
    an = ttnn.to_torch(a_new).float().reshape(S, 32, -1)[vr]
    p1 = pcc(ar, an)
    o_ref = ref_dn(a_ref)
    o_new = pfg(a_ref, dn, sidl, S, False, layer=L, which="dn")
    orf = ttnn.to_torch(o_ref).float().reshape(S, 32, -1)[vr]
    onw = ttnn.to_torch(o_new).float().reshape(S, 32, -1)[vr]
    p2 = pcc(orf, onw)
    o_chain = pfg(a_new, dn, sidl, S, False, layer=L, which="dn")
    p3 = pcc(orf, ttnn.to_torch(o_chain).float().reshape(S, 32, -1)[vr])
    print(f"PFG M={M} S={S} experts used {int((cnt > 0).sum())} max tokens/expert {int(cnt.max())}: PCC gate_up+act {p1:.6f}, "
          f"down {p2:.6f}, chain {p3:.6f}", flush=True)
    t_ref1 = timed(ref_gu)
    t_new1 = timed(lambda: pfg(xs, gu, sidl, S, True, layer=L, which="gu"))
    t_ref2 = timed(lambda: ref_dn(a_ref))
    t_new2 = timed(lambda: pfg(a_ref, dn, sidl, S, False, layer=L, which="dn"))
    th = getattr(pfg, "th", [0, 0, 1]); print(f"PFG host per call: build {th[0] / th[2] * 1e3:.2f} ms, generic_op {th[1] / th[2] * 1e3:.2f} ms", flush=True); print(f"PFG host split: jobs {pfg.tp[0] / th[2] * 1e3:.2f}, table upload {pfg.tp[1] / th[2] * 1e3:.2f}, descriptor {pfg.tp[2] / th[2] * 1e3:.2f} ms", flush=True); pfg.th = [0.0, 0.0, 0]; pfg.tp = [0.0, 0.0, 0.0]
    def tr(f, n=10):   # device time only: one capture (its job table stays fixed), n replays
        f(); ttnn.synchronize_device(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0); f(); ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        t = time.perf_counter()
        for _ in range(n):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        r_ = (time.perf_counter() - t) / n * 1e3
        ttnn.release_trace(dev, tid)
        return r_
    ob1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, S, 32, il]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    ob2 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, S, 32, W.H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    d1 = tr(lambda: pfg(xs, gu, sidl, S, True, out=ob1, layer=L, which="gu"))
    d2 = tr(lambda: pfg(a_ref, dn, sidl, S, False, out=ob2, layer=L, which="dn"))
    print(f"PFG M={M} device ms (traced): gate_up+act {d1:.2f}, down {d2:.2f}", flush=True)
    # ---- PF2: weights into the gate_up epilogue, down rows scattered k-major, the combine as a sum over k
    slot, rank = slots_of.last
    sr = slot * 32 + rank % 32                                  # slot row of each flat (t, k)
    wts = torch.rand(M, W.K)                                    # routing weights (random: the combine's math only)
    flat_w = wts.reshape(-1)
    wrow = torch.zeros(S * 32); wrow[sr] = flat_w
    wt = ttnn.from_torch(wrow.reshape(1, S * 32).contiguous(), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    tk = torch.arange(M * W.K)
    rmap = torch.full((S * 32,), -1, dtype=torch.int64); rmap[sr] = (tk % W.K) * M + tk // W.K
    rm = ttnn.from_torch(rmap.reshape(1, S * 32).to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    obt = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, W.K * M, W.H]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    # reference: today's combine math on today's down rows (bf16 rows x w, fp32 sum)
    ordn = ttnn.to_torch(o_ref).float().reshape(S * 32, -1)
    y_ref = (ordn[sr].reshape(M, W.K, -1) * wts.unsqueeze(-1)).sum(1)
    def pf2():
        aw = pfg(xs, gu, sidl, S, True, layer=L, which="gu", wt=wt)
        pfg(aw, dn, sidl, S, False, layer=L, which="dn", rowmap=rm, ob=obt)
        from ink_pfg import combine_k
        return combine_k(obt, M, W.K, W.H, ttnn.float32)
    y_new = ttnn.to_torch(pf2()).float().reshape(M, -1)
    print(f"PFG M={M} PF2 combine: PCC y vs today's combine {pcc(y_ref, y_new):.6f}", flush=True)
    dpf2 = tr(pf2)
    aw_ = pfg(xs, gu, sidl, S, True, layer=L, which="gu", wt=wt)
    d_gw = tr(lambda: pfg(xs, gu, sidl, S, True, out=ob1, layer=L, which="gu", wt=wt))
    d_sc = tr(lambda: pfg(aw_, dn, sidl, S, False, layer=L, which="dn", rowmap=rm, ob=obt))
    d_sum = tr(lambda: ttnn.sum(ttnn.reshape(obt, (1, W.K, M, W.H)), dim=1, keepdim=True))
    ob4 = ttnn.reshape(obt, (1, W.K, M, W.H))
    def addk():
        acc = ttnn.slice(ob4, (0, 0, 0, 0), (1, 1, M, W.H))
        for k in range(1, W.K):
            acc = ttnn.add(acc, ttnn.slice(ob4, (0, k, 0, 0), (1, k + 1, M, W.H)))
        return acc
    d_add = tr(addk)
    print(f"PFG M={M} PF2 parts (traced ms): gate_up+w {d_gw:.2f}, down scatter {d_sc:.2f}, ttnn.sum {d_sum:.2f}, 7 slice+add {d_add:.2f}", flush=True)
    print(f"PFG M={M} PF2 device ms (traced): gate_up+w + down scatter + k-sum {dpf2:.2f}", flush=True)
    print(f"PFG M={M} ms (synced, median of 5): gate_up+act today {t_ref1:.2f} -> {t_new1:.2f}; down today {t_ref2:.2f} -> {t_new2:.2f}", flush=True)
ttnn.close_device(dev)
print("PFG_DONE", flush=True)
