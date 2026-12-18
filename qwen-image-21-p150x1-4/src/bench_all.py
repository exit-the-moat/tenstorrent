#!/usr/bin/env python3
"""Unified traced step benchmark across T2I (P=156), 1-ref (P=4209), 3-ref (P=12477), 10-ref (P=41149).
Usage: bench_all.py <tag> [steps=10] [cfg k=v ...]
"""
import json, os, sys, time
import torch, ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qi21_tt import apply_cli_cfg, QI21, Cfg, Sampler, open_dev, close_dev, model_paths, turbo_schedule

raw_args = sys.argv[1:]
model = "full"
if "--model" in raw_args:
    idx = raw_args.index("--model")
    model = raw_args[idx + 1]
    raw_args = raw_args[:idx] + raw_args[idx + 2:]
N_IMG = int(os.environ.get("QI21_N_TOKENS", "8160"))
LH = int(os.environ.get("QI21_LH", "68"))
LW = int(os.environ.get("QI21_LW", "120"))
mp = model_paths(model)
tag = raw_args[0]
n_steps = int(raw_args[1]) if len(raw_args) > 1 and raw_args[1].isdigit() else mp["steps"] if model == "turbo" else 10
kv_args = raw_args[2:] if len(raw_args) > 1 and raw_args[1].isdigit() else raw_args[1:]
cfg = apply_cli_cfg(Cfg(), [a.split("=", 1) for a in kv_args if "=" in a])

I = torch.load("/opt/ep3/qi21/ref/inputs_moat_1920x1088.pt")
N = LH * LW
cases = [
    ("t2i", int(I["emb"].shape[1])),
    ("ref1", 4209),
    ("ref3", 12477),
    ("ref10", 41149),
]
only = os.environ.get("QI21_BENCH_CASES", "")
if only:
    allow = set(only.split(","))
    cases = [c for c in cases if c[0] in allow]

dev = open_dev()
try:
    m = QI21(dev, mp["mdir"], cfg, cache_dir=mp["cache_dir"], cache_ro=mp["cache_ro"])
    smp = Sampler(m, traced=True)
    if model == "turbo":
        ts_t, sig_t = turbo_schedule(n_steps, mp["mdir"])
        smp.set_schedule(ts_t, sig_t, N)
    else:
        smp.set_schedule(I["timesteps"][:n_steps], I["sigmas"].float()[:n_steps + 1], N)
    out = {"tag": tag, "model": mp["name"], "N": N, "steps": n_steps, "cfg": cfg.__dict__, "results": {}}
    for cname, P in cases:
        # Release old trace & KV
        smp.release()
        for k_, v_ in getattr(m, "kv", []) or []:
            ttnn.deallocate(k_); ttnn.deallocate(v_)
        m.kv = []
        for pr in getattr(m, "kvb", None) or []:
            for t_ in pr: ttnn.deallocate(t_)
        m.kvb = None
        for a in ("icos", "isin"):
            if getattr(m, a, None) is not None:
                ttnn.deallocate(getattr(m, a)); setattr(m, a, None)

        if cname == "t2i":
            # Use real prompt embeddings for T2I
            res_reps = []
            for rep in range(2):
                lat_in = I["latents"] if N == 8160 else torch.randn((1, N, 64), dtype=torch.bfloat16)
                _, tm = smp.run(lat_in, I["emb"], LH, LW)
                res_reps.append(tm["s_per_step"])
            best = min(res_reps)
            out["results"][cname] = {"P": P, "reps": res_reps, "best_s_per_step": best}
            print(f"{cname} (P={P}): reps={res_reps} best={best:.4f} s/step", flush=True)
        else:
            # Build synthetic cached KV of exact length P (matching real ref1/ref3/ref10 prefix shapes)
            Pp = -(-P // 32) * 32
            m.P, m.Pp = P, Pp
            kv_dt = ttnn.bfloat8_b if (cfg.kv8 or cfg.att8 or getattr(cfg, "fa_bf8", False)) else ttnn.bfloat16
            # Allocate one template and clone per block (fast, zero host blowup)
            z = ttnn.from_torch(torch.zeros(1, 32, Pp, 128, dtype=torch.bfloat16), dtype=kv_dt, layout=ttnn.TILE_LAYOUT, device=dev)
            m.kv = [(ttnn.clone(z), ttnn.clone(z)) for _ in range(32)]
            ttnn.deallocate(z)
            m.set_image(LH, LW, frame=P)
            if cfg.kvbuf:
                m.build_kvbuf()
            lat_in = I["latents"] if N == 8160 else torch.randn((1, N, 64), dtype=torch.bfloat16)
            tmp = m.upload_lat(lat_in)
            ttnn.copy(tmp, smp.lat); ttnn.deallocate(tmp)
            ttnn.synchronize_device(dev)
            # Warmup compile
            keep = ttnn.clone(smp.lat); smp._load(0); smp._body(); ttnn.copy(keep, smp.lat); ttnn.deallocate(keep)
            ttnn.synchronize_device(dev)
            # Capture trace
            smp._load(0)
            smp.tid = ttnn.begin_trace_capture(dev, cq_id=0); smp._body(); ttnn.end_trace_capture(dev, smp.tid, cq_id=0)
            ttnn.synchronize_device(dev)
            reps = []
            for rep in range(2):
                t1 = time.time()
                for i in range(n_steps):
                    smp._load(i)
                    ttnn.execute_trace(dev, smp.tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                dt = (time.time() - t1) / n_steps
                reps.append(round(dt, 4))
            best = min(reps)
            out["results"][cname] = {"P": P, "reps": reps, "best_s_per_step": best}
            print(f"{cname} (P={P}): reps={reps} best={best:.4f} s/step", flush=True)

    print("BENCH_RESULT", json.dumps(out), flush=True)
    with open("/mnt/nvme/qi21_work/bench_all.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
finally:
    close_dev(dev)
