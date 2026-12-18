#!/usr/bin/env python3
"""loa-qi21 film runner: Qwen-Image 2.1 with REFERENCE IMAGES on one p150a (device 1), jobs json in the qis_gen.py format.
  jobs.json: {"jobs": [{"name", "images": "a.png,b.png" (server paths, up to 16), "prompt", "negative", "seed"?,
              "width"?, "height"?, "steps"?, "ref_resolution"?, "match_ref"?}]}   (a bare list of jobs works too)
Usage: gen_refs.py <tag> <jobs.json> [--seeds 0,1] [--steps 45] [--width 1344 --height 768] [--ref-resolution 1024]
                   [--skip-done] [--prep-only] [--out /mnt/nvme/qi21/edit/out] [cfg k=v ...]
Writes <out>/<tag>/<name>-s<seed>.png (RGB over white, like ComfyUI's output) + .txt (prompt, refs, model, seed, settings,
seconds) + .json; rows in /mnt/nvme/qi21_work/runs.jsonl, one RESULT line (images/hour over the card phase).
No guidance (true_cfg_scale 1.0, the model card / pipeline default): the negative prompt is NOT applied; it is recorded.
Order: host prep of every reference (vision tower + VAE encoder on the CPU, cached per file+size) -> prompt encoder for a
chunk of jobs -> (encoder unloaded when the prefixes are long) -> per job: prefix pass + traced 40-ish steps + VAE decode."""
import json, os, sys, time
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refs_tt import RefPrep, HostProj, calc_dims

args = sys.argv[1:]
tag, jobs_path = args[0], args[1]
opt = lambda k, d: args[args.index(k) + 1] if k in args else d
OUTR = opt("--out", "/mnt/nvme/qi21_work/out")
OUT = f"{OUTR}/{tag}"; os.makedirs(OUT, exist_ok=True)
MODEL_KIND = opt("--model", "full")
D_STEPS = int(opt("--steps", "8" if MODEL_KIND == "turbo" else "45")); D_W = int(opt("--width", "1344")); D_H = int(opt("--height", "768")); D_R = int(opt("--ref-resolution", "1024"))
SEEDS = [int(s) for s in opt("--seeds", "").split(",") if s != ""]
skip = "--skip-done" in args; prep_only = "--prep-only" in args
CHUNK = int(os.environ.get("QI21_ENC_CHUNK", "4")); KEEP = int(os.environ.get("QI21_KEEP_ENC_MAX_S", "16000"))
MODEL = "Qwen-Image 2.1 (Qwen/Qwen-Image-2.1 d26bb61, BF8 DiT, LoFi matmuls) on a Tenstorrent p150a (device 1), loa-qi21"
F = dict(mm="minimal", swiglu_fused=True, act8=True, fuse_qk=True, qkv_split=True, att8=True, kv8=True, ln_fused=True, mm_tuned=True, mm_fid="LoFi")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


snap32 = lambda v: max(256, min(4096, int(round(v / 32) * 32)))
J = json.load(open(jobs_path, encoding="utf-8"))
J = J["jobs"] if isinstance(J, dict) else J
base = os.path.dirname(os.path.abspath(jobs_path))
tasks = []
for j in J:
    imgs = [s.strip() for s in (j.get("images") or "").split(",") if s.strip()][:16]
    imgs = [s if os.path.isabs(s) else os.path.normpath(os.path.join(base, s)) for s in imgs]
    for s in imgs:
        assert os.path.exists(s), f"missing reference {s} (job {j['name']})"
    seeds = SEEDS or [int(j.get("seed", 0))]
    for seed in seeds:
        out = f"{OUT}/{j['name']}-s{seed}.png"
        if skip and os.path.exists(out):
            log("skip", out); continue
        tasks.append(dict(job=j, imgs=imgs, seed=seed, out=out, R=snap32(j.get("ref_resolution", D_R)), steps=int(j.get("steps", D_STEPS)),
                          W=snap32(j.get("width", D_W)), H=snap32(j.get("height", D_H)), match_ref=bool(j.get("match_ref", False)), cfg=float(j.get("cfg", 1.0))))
log(f"{len(tasks)} images to make ({len(J)} jobs) -> {OUT}")

# ---- reference prep (cached per file + size). --prep-only: on the host CPU without the card (slow: ~1 min per new
# 1024-px ref); in a card run, refs not yet cached go through the vision tower and VAE encoder on the card (~1 s each).
prep = RefPrep(log=log)


def prep_all(need_vis=True):
    t0 = time.time()
    for t in tasks:
        t["refs"] = [prep.prep(p, t["R"], need_vis=need_vis) for p in t["imgs"]]
        if t["match_ref"] and t["refs"]:
            t["W"], t["H"] = t["refs"][0]["size"]
        t["W"], t["H"] = t["W"] // 32 * 32, t["H"] // 32 * 32
    log(f"reference prep done {time.time()-t0:.1f}s")


if prep_only or not tasks:
    prep_all(need_vis=os.environ.get("QI21_PREP_VIS", "0") == "1"); print("DONE"); sys.exit(0)   # queue prep: VAE latents only

import ttnn
from qi21_tt import apply_cli_cfg, QI21, Cfg, Sampler, open_dev, close_dev, to_t, to_t_sharded, model_paths, turbo_schedule
mp = model_paths(MODEL_KIND)
from enc_tt import EncTT
from refs_tt import encode_refs
from diffusers import FlowMatchEulerDiscreteScheduler
cfg = apply_cli_cfg(Cfg(**F), [a.split("=", 1) for a in args[2:] if "=" in a and not a.startswith("--")])
sched = FlowMatchEulerDiscreteScheduler.from_pretrained(mp["mdir"], subfolder="scheduler")


def schedule(N, steps):
    if mp["name"] == "turbo":
        ts, sig = turbo_schedule(steps, mp["mdir"])
        return ts, sig, 0.0
    c = sched.config
    m = (c.max_shift - c.base_shift) / (c.max_image_seq_len - c.base_image_seq_len)
    mu = N * m + c.base_shift - m * c.base_image_seq_len
    sched.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), mu=mu)
    return sched.timesteps.clone(), sched.sigmas.clone().float(), mu


def noise(seed, lh, lw):
    g = torch.Generator("cpu").manual_seed(seed)
    n = torch.randn((1, 1, 64, lh, lw), generator=g, device="cpu", dtype=torch.bfloat16)   # diffusers randn_tensor, CPU generator
    return n.view(1, 64, lh * lw).transpose(1, 2).contiguous()


hp = HostProj()
dev = open_dev()
rows = []
try:
    tl = time.time()
    m = QI21(dev, mp["mdir"], cfg, cache_dir=mp["cache_dir"], cache_ro=mp["cache_ro"])
    enc = EncTT(dev, mp["mdir"])
    from ext.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
    from vae_tt import VaeDecTT
    tv = AutoencoderKLQwenImage21.from_pretrained(mp["mdir"], subfolder="vae", torch_dtype=torch.float32).eval()
    vae = VaeDecTT(dev, tv)
    vmean = torch.tensor(tv.config.latents_mean).view(1, 64, 1, 1); vstd = torch.tensor(tv.config.latents_std).view(1, 64, 1, 1)
    del tv
    smp = Sampler(m, traced=os.environ.get("QI21_TRACE", "1") == "1")
    log(f"card models loaded {time.time()-tl:.1f}s")
    if os.environ.get("QI21_VIS_ON_CARD", "1") == "1":     # vision tower on the card for refs not yet cached
        from vis_tt import VisTT
        prep.vis_tt = VisTT(dev, prep.vis(), log=log)
    if os.environ.get("QI21_VAE_ON_CARD", "1") == "1":     # img21 (30 Nov): s2d downsample + per-shape weights: PCC 0.9995, ~0.5 s/ref
        from vae_enc_tt import VaeEncTT
        prep.vae_enc_tt = VaeEncTT(dev, prep.vae())
    # VAE latents of uncached refs on the CPU in a background thread, task by task, overlapping the card work; the vision
    # tower (card) runs in the main thread when a task's turn comes (all device calls stay in the main thread)
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(1)
    save_pool = ThreadPoolExecutor(1); savers = []
    # img21: with the VAE encoder on the card every device call stays in the main thread (no background CPU prep)
    card_vae = getattr(prep, "vae_enc_tt", None) is not None
    futs = None if card_vae else [pool.submit(lambda t=t: [prep.prep(p, t["R"], need_vis=False) for p in t["imgs"]]) for t in tasks]
    tq = time.time()
    for c0 in range(0, len(tasks), CHUNK):
        chunk = tasks[c0:c0 + CHUNK]
        for ti, t in enumerate(chunk):
            if futs is not None: futs[c0 + ti].result()
            t["refs"] = [prep.prep(p, t["R"], need_vis=True) for p in t["imgs"]]
            if t["match_ref"] and t["refs"]:
                t["W"], t["H"] = t["refs"][0]["size"]
            t["W"], t["H"] = t["W"] // 32 * 32, t["H"] // 32 * 32
        smp.release()
        if not enc.loaded:
            log(f"encoder reloaded {enc.reload():.1f}s")
        for t in chunk:
            te = time.time()
            t["emb"], t["ipm"] = encode_refs(enc, t["job"]["prompt"], t["refs"])
            t["joint"] = hp.joint(t["emb"], t["ipm"], t["refs"])
            t["enc_s"] = round(time.time() - te, 2)
        if max(t["joint"]["S"] for t in chunk) > KEEP:
            enc.unload(); log("encoder unloaded for long prefixes")
        for t in chunk:
            j = t["job"]; tj = time.time()
            lh, lw = t["H"] // 16, t["W"] // 16
            ts, sig, mu = schedule(lh * lw, t["steps"])
            smp.release(); smp.set_schedule(ts, sig, lh * lw)
            lt, tm = smp.run(noise(t["seed"], lh, lw), None, lh, lw, joint=t["joint"])
            smp.release()
            tv_ = time.time()
            z = lt.float().transpose(1, 2).reshape(1, 64, lh, lw) * vstd + vmean
            img = vae(z)
            tvae = time.time() - tv_   # img21: decode only (the PNG encode runs in a background thread, overlapping the next job)
            a = ((img[0].permute(1, 2, 0).clamp(-1, 1) * 0.5 + 0.5) * 255).round().to(torch.uint8).numpy()
            pil = Image.fromarray(a, "RGBA" if a.shape[2] == 4 else "RGB")
            rgb = Image.new("RGB", pil.size, (255, 255, 255)); rgb.paste(pil, mask=pil.getchannel("A") if pil.mode == "RGBA" else None)
            def _save(rgb=rgb, out=t["out"]):
                rgb.save(out + ".tmp.png", format="PNG", compress_level=1); os.replace(out + ".tmp.png", out)
            savers.append(save_pool.submit(_save))
            tot = time.time() - tj + t["enc_s"]
            r = dict(tag=tag, model=mp["name"], name=j["name"], seed=t["seed"], W=t["W"], H=t["H"], steps=t["steps"], n_refs=len(t["refs"]), ref_resolution=t["R"],
                     prefix_tokens=t["joint"]["S"], mask_s=m.mask_s, prefix_compute_s=m.prefix_compute_s, upload_s=getattr(m, 'upload_s', None), enc_s=t["enc_s"], vae_s=round(tvae, 2), total_s=round(tot, 2), mu=round(mu, 4),
                     **{k: v for k, v in tm.items() if k != "steps"})
            json.dump(r, open(t["out"][:-4] + ".json", "w"), indent=1)
            with open("/mnt/nvme/qi21_work/runs.jsonl", "a") as f: f.write(json.dumps(r) + "\n")
            refs_s = ", ".join(t["imgs"]) or "-"
            neg = j.get("negative", "")
            with open(t["out"][:-4] + ".txt", "w", encoding="utf-8") as f:
                f.write(f"model: {MODEL}\nseed: {t['seed']}\nsteps: {t['steps']}  cfg: 1.0 (no guidance)  size: {t['W']}x{t['H']}  ref_resolution: {t['R']}  "
                        f"match_ref: {t['match_ref']}\nrefs: {refs_s}\nseconds: {tot:.1f} (encoder {t['enc_s']}, prefix {tm['prefix_s']} for {t['joint']['S']} tokens, "
                        f"{tm['steps']} steps {tm['denoise_s']}, VAE {tvae:.1f})\nnoise: diffusers randn_tensor (CPU generator, bf16) - not the ComfyUI noise\n\n"
                        f"prompt:\n{j['prompt']}\n\nnegative (NOT applied: no guidance at cfg 1.0):\n{neg}\n")
            if t["cfg"] > 1.0:
                log(f"WARNING {j['name']}: cfg {t['cfg']} requested, guidance not implemented on the card: ran at cfg 1.0")
            log(f"done {t['out']} {tot:.1f}s (refs {len(t['refs'])}, prefix {t['joint']['S']} tok {tm['prefix_s']}s (masks {m.mask_s}s), {tm['s_per_step']} s/step)")
            rows.append(r)
            for k in ("emb", "ipm", "joint"): t.pop(k, None)
    for f_ in savers: f_.result()
    wall = time.time() - tq
    q = dict(tag=tag, images=len(rows), wall_s=round(wall, 1), images_per_hour=round(len(rows) * 3600 / wall, 2) if rows else 0,
             mean_total_s=round(sum(r["total_s"] for r in rows) / max(1, len(rows)), 2), mean_refs=round(sum(r["n_refs"] for r in rows) / max(1, len(rows)), 2))
    log("RESULT", json.dumps(q))
    with open("/mnt/nvme/qi21_work/queue.jsonl", "a") as f: f.write(json.dumps(q) + "\n")
finally:
    close_dev(dev)
print("DONE")
