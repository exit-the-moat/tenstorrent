# flash1: DevPLE (PLE finish on the cards) vs HostPLE.finish_rows on the same inputs, two consecutive chunks
# (the second one uses the conv history of the first). rel-L2 of the delta and of the conv history.
import os, sys, json, time
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_tp as ft
from flash_tp_ple import DevPLE
from flash_card import H, HC, ckc

C = int(os.environ.get("C", "1024"))
counts = np.load("/out/ref_c1/counts.npy")
mc = ft.MeshCtx(trace_mb=64)
rep = {}
try:
    m = ft.TPModel(mc, sessions=1, max_ctx=16384, kv_fmt="fp8", chunk=C, counts=counts, slots=8)
    dp = DevPLE(m)
    ple = m.ples[0]
    torch.manual_seed(0)
    ple.reset()
    cb_host = ple.cbuf.clone()
    for it, valid in enumerate((C, C - 100)):
        toks = [int(t) for t in torch.randint(0, 200000, (valid,))]
        emb = torch.zeros(C, H); emb[:valid] = ple.embed_rows_batch(toks)
        hh = (torch.randn(1, HC, C, H) * 0.7).to(torch.bfloat16)
        h = mc.rep(hh)
        # host reference
        et = mc.rep(emb.view(1, 1, C, H).to(torch.bfloat16))
        pk = mc.host0(ttnn.matmul(et, m.ple_kp, compute_kernel_config=ckc())).float().reshape(C, -1)[:valid]
        pv = mc.host0(ttnn.matmul(et, m.ple_vp, compute_kernel_config=ckc())).float().reshape(C, -1)[:valid]
        hy = hh[0].permute(1, 0, 2).reshape(C, HC * H).float()[:valid]
        cb_dev = ple.cbuf.clone()
        ple.cbuf = cb_host
        d = ple.finish_rows(pk, pv, hy)
        ref = (hy.to(torch.bfloat16).float() + d).to(torch.bfloat16).float()
        cb_host = ple.cbuf.clone()
        ple.cbuf = cb_dev
        t0 = time.time(); hn = dp(0, emb, h, C, valid); ttnn.synchronize_device(mc.mesh); dt = time.time() - t0
        got = mc.host0(hn).float()[0].permute(1, 0, 2).reshape(C, HC * H)[:valid]
        dd = got - hy.to(torch.bfloat16).float()
        r = dict(valid=valid, delta_rel_l2=float((dd - d).norm() / d.norm()), h_rel_l2=float((got - ref).norm() / ref.norm()),
                 cbuf_rel_l2=float((ple.cbuf - cb_host).norm() / max(1e-9, cb_host.norm())), dev_s=round(dt, 3))
        rep[f"chunk{it}"] = r
        print("[pd]", r, flush=True)
    json.dump(rep, open("/out/ple_dev.json", "w"), indent=1)
finally:
    mc.close()
print("PD_DONE", flush=True)
