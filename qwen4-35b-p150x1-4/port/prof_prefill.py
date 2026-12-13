# flash1: where the TP/EP prefill time goes at the start of a prompt (8k tokens = 8 chunks of C).
# Per bucket: host dispatch time (until the Python call returns) vs the wait for the cards (synchronize afterwards).
# Plus a cProfile of the host side. Writes /out/prof_prefill_C<C>.json.
import os, sys, time, json, cProfile, pstats, io
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_tp as ft
from flash_tp_prefill import TPPrefill
from flash_tp_stream import TPPrefillS
from flash_tp_moe import TPPrefillD
from flash_tp_moe2 import TPPrefillB
from flash_tp_trace import TPPrefillT
import niah

C = int(os.environ.get("C", "1024")); N = int(os.environ.get("N", "8192"))
counts = np.load("/out/ref_c1/counts.npy")
mc = ft.MeshCtx(trace_mb=int(os.environ.get("TRACE_MB", "256")))
rep = dict(C=C, N=N)
try:
    m = ft.TPModel(mc, sessions=1, max_ctx=max(16384, N + C), kv_fmt="fp8", chunk=C, counts=counts)
    pf = TPPrefillT(m) if os.environ.get("TRACE", "0") == "1" else TPPrefillB(m) if os.environ.get("MOE2", "0") == "1" else TPPrefillD(m) if os.environ.get("DEVMOE", "0") == "1" else TPPrefillS(m) if os.environ.get("STREAM", "0") == "1" else TPPrefill(m)
    if hasattr(pf, "dm"):
        rep["moe_tm"] = pf.dm.tm; rep["moe_stats"] = pf.dm.stats
    if hasattr(pf, "ring"):
        rep["ring_R"] = pf.ring.R
        t0 = time.time(); [f.result() for f in pf.ring.prebuild(threads=1)]; rep["ring_prebuild_s"] = round(time.time() - t0, 1)
    split = {}
    SYNC = os.environ.get("PROF_SYNC", "1") == "1"

    def _t(k, t0):
        d = time.time() - t0
        if SYNC:
            ttnn.synchronize_device(mc.mesh)
        w = time.time() - t0 - d
        a = split.setdefault(k, [0.0, 0.0]); a[0] += d; a[1] += w
    pf._t = _t
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file("/models/qwen38-flash-next/tokenizer.json")
    toks = niah.build(tk, N + 2 * C, 1)[0]
    toks = toks[:N + C]
    m.reset(0)
    # warm-up chunk (program compile), not counted
    pf.prefill(0, 0, toks[:C], C); ttnn.synchronize_device(mc.mesh)
    if os.environ.get("TRACE", "0") == "1":                  # second warm-up: captures the traces
        m.reset(0); pf.prefill(0, 0, toks[:C], C); ttnn.synchronize_device(mc.mesh)
    pf.pref = None
    m.reset(0); split.clear(); pf.stats = dict(rounds=0, swaps=0)
    if hasattr(pf, "ring"):
        pf.ring.t_build = pf.ring.t_wait = pf.ring.t_write = 0.0; pf.ring.gb = 0.0
    if hasattr(pf, "dm"):
        pf.dm.tm.clear()
    pr = cProfile.Profile()
    NOPROF = os.environ.get("NOPROF", "0") == "1"
    t0 = time.time()
    if not NOPROF:
        pr.enable()
    pf.start_prefetch(0, toks[:N], C)
    for st in range(0, N, C):
        pf.prefill(0, st, toks[st:st + C], C)
    pf.pref = None
    ttnn.synchronize_device(mc.mesh)
    if not NOPROF:
        pr.disable()
    wall = time.time() - t0
    if hasattr(pf, "ring"):
        rep["ring_tm"] = dict(build_s=round(pf.ring.t_build, 2), wait_s=round(pf.ring.t_wait, 2), write_s=round(pf.ring.t_write, 2))
    rep.update(wall_s=round(wall, 2), tok_s=round(N / wall, 1), stats=pf.stats,
               split_s={k: dict(host_dispatch=round(v[0], 2), card_wait=round(v[1], 2)) for k, v in split.items()})
    if os.environ.get("DECODE", "1") == "1":
        from flash_tp_dec import TPDecoder
        dec = TPDecoder(m)
        o = [int(toks[N - 1])]; steps = []
        for _ in range(40):
            ts = time.time(); o.append(int(dec.step(0, o[-1]).argmax())); steps.append(time.time() - ts)
        rep["decode_tok_s_after"] = round(1 / float(np.median(steps[5:])), 2)
        rep["slots"] = m.slots
        rep["hit_rate_decode"] = float(m.hits[:, 0].sum() / max(1, m.hits.sum()))
    s = io.StringIO()
    if not NOPROF:
        pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(35)
    rep["profile_tottime"] = s.getvalue()[-9000:]
    print(json.dumps({k: v for k, v in rep.items() if k != "profile_tottime"}), flush=True)
    print(rep["profile_tottime"], flush=True)
    json.dump(rep, open(f"/out/prof_prefill_C{C}_N{N}{os.environ.get('TAG', '')}.json", "w"), indent=1)
finally:
    mc.close()
print("PROF_DONE", flush=True)
