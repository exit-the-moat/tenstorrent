#!/usr/bin/env python3
"""img21: text-to-image with Qwen-Image 2.1 on one p150a: prompt encoder (Qwen3-VL text decoder), 40 denoising steps
(traced, Euler update on the card) and the VAE decoder, all on the card. Full HD = 1920x1088, crop to 1920x1080.
Usage: gen.py <tag> <prompts|all> [--seeds 0,1,2,3] [--enc card|ref] [--vae card|none] [--warm] [--queue] [cfg k=v ...]
  --seeds: offsets added to each prompt's seed (default 0); --enc ref = CPU reference embeddings (only seed offset 0)
  --queue: counted queue (warm-up per prompt first, then all jobs; wall clock -> images/hour, row in queue.jsonl)
Writes /opt/ep3/qi21/out/<tag>/<prompt>-s<seed>.png (RGBA, pipeline output), _1920x1080.png (RGB over white), .json"""
import json, os, sys, time
import numpy as np, torch, ttnn
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qi21_tt import apply_cli_cfg, QI21, Cfg, Sampler, open_dev, close_dev, to_t, to_t_sharded, model_paths, turbo_schedule

args = sys.argv[1:]
tag, names = args[0], args[1]
opt = lambda k, d: args[args.index(k) + 1] if k in args else d
model = opt("--model", "full")
mp = model_paths(model)
seeds = [int(s) for s in opt("--seeds", "0").split(",")]
enc_mode, vae_mode = opt("--enc", "card"), opt("--vae", "card")
W, H = int(opt("--width", "1920")), int(opt("--height", "1088"))
steps = int(opt("--steps", str(mp["steps"])))
warm, queue = "--warm" in args, "--queue" in args
cfg = apply_cli_cfg(Cfg(), [a.split("=", 1) for a in args[2:] if "=" in a and not a.startswith("--")])
P = json.load(open("/opt/ep3/qi21/prompts.json"))["prompts"]
names = list(P) if names == "all" else names.split(",")
OUT = f"/mnt/nvme/qi21_work/out/{tag}"; os.makedirs(OUT, exist_ok=True)
lh, lw = H // 16, W // 16
if mp["name"] == "turbo":
    _ts, _sig = turbo_schedule(steps, mp["mdir"])
    S0 = {"timesteps": _ts, "sigmas": _sig}
elif W == 1920 and H == 1088 and steps == 40:
    S0 = torch.load("/opt/ep3/qi21/ref/inputs_moat_1920x1088.pt")
else:
    from diffusers import FlowMatchEulerDiscreteScheduler
    _sc = FlowMatchEulerDiscreteScheduler.from_pretrained(mp["mdir"], subfolder="scheduler")
    _c = _sc.config
    _m = (_c.max_shift - _c.base_shift) / (_c.max_image_seq_len - _c.base_image_seq_len)
    _mu = (lh * lw) * _m + _c.base_shift - _m * _c.base_image_seq_len
    _sc.set_timesteps(sigmas=np.linspace(1.0, 1.0 / steps, steps), mu=_mu)
    S0 = {"timesteps": _sc.timesteps.clone(), "sigmas": _sc.sigmas.clone().float()}


def noise(seed):
    g = torch.Generator("cpu").manual_seed(seed)
    n = torch.randn((1, 1, 64, lh, lw), generator=g, device="cpu", dtype=torch.bfloat16)   # diffusers randn_tensor on a CPU generator
    return n.view(1, 64, lh * lw).transpose(1, 2).contiguous()


def to_png(img, base):
    a = ((img[0].permute(1, 2, 0).clamp(-1, 1) * 0.5 + 0.5) * 255).round().to(torch.uint8).numpy()
    pil = Image.fromarray(a, "RGBA" if a.shape[2] == 4 else "RGB"); pil.save(base + ".png", compress_level=1)
    rgb = Image.new("RGB", pil.size, (255, 255, 255)); rgb.paste(pil, mask=pil.getchannel("A") if pil.mode == "RGBA" else None)
    if W == 1920 and H > 1080:
        off = (H - 1080) // 2
        rgb.crop((0, off, W, off + 1080)).save(base + "_1920x1080.png", compress_level=1)


dev = open_dev()
try:
    t0 = time.time()
    m = QI21(dev, mp["mdir"], cfg, cache_dir=mp["cache_dir"], cache_ro=mp["cache_ro"])
    enc = vae = None
    if enc_mode == "card":
        from enc_tt import EncTT
        enc = EncTT(dev, mp["mdir"])
    if vae_mode == "card":
        from ext.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
        from vae_tt import VaeDecTT
        tv = AutoencoderKLQwenImage21.from_pretrained(mp["mdir"], subfolder="vae", torch_dtype=torch.float32).eval()
        vae = VaeDecTT(dev, tv)
        vmean = torch.tensor(tv.config.latents_mean).view(1, 64, 1, 1); vstd = torch.tensor(tv.config.latents_std).view(1, 64, 1, 1)
        del tv
    print(f"load {time.time()-t0:.1f}s", flush=True)
    smp = Sampler(m, traced=os.environ.get("QI21_TRACE", "1") == "1")
    smp.set_schedule(S0["timesteps"], S0["sigmas"].float(), lh * lw)
    jobs = [(n_, so) for n_ in names for so in seeds]

    def run(name, so, save=True):
        p = P[name]; seed = p["seed"] + so
        smp.release()   # never compile with a trace parked (encoder / VAE programs compile on first use)
        tj = time.time()
        if enc is not None:
            emb = enc(p["prompt"])
        else:
            emb = torch.load(f"/opt/ep3/qi21/ref/inputs_{name}_1920x1088.pt")["emb"]
        te = time.time() - tj
        lt, tm = smp.run(noise(seed), emb, lh, lw)
        smp.release()
        tv_ = time.time()
        img = None
        if vae is not None:
            z = lt.float().transpose(1, 2).reshape(1, 64, lh, lw) * vstd + vmean
            img = vae(z)
        tvae = time.time() - tv_
        tot = time.time() - tj
        r = dict(tag=tag, model=mp["name"], W=W, H=H, name=name, seed=seed, cfg=cfg.__dict__, enc=enc_mode, vae=vae_mode, enc_s=round(te, 3), vae_s=round(tvae, 3),
                 total_s=round(tot, 3), **tm)
        if save:
            base = f"{OUT}/{name}-s{seed}"
            torch.save(lt, base + ".latents.pt")
            if img is not None: to_png(img, base)
            json.dump(r, open(base + ".json", "w"), indent=1)
            with open("/mnt/nvme/qi21_work/runs.jsonl", "a") as f: f.write(json.dumps(r) + chr(10))
        print(f"{name} s{seed}: enc {te:.2f} prefix {tm['prefix_s']} denoise {tm['denoise_s']} ({tm['s_per_step']} s/step) vae {tvae:.2f} total {tot:.2f}", flush=True)
        return r

    if warm or queue:
        for name in names:
            run(name, seeds[0], save=False)
        print("warm-up done", flush=True)
    tq = time.time()
    rows = [run(n_, so) for n_, so in jobs]
    wall = time.time() - tq
    q = dict(tag=tag, jobs=len(rows), wall_s=round(wall, 2), images_per_hour=round(len(rows) * 3600 / wall, 2), cfg=cfg.__dict__, enc=enc_mode, vae=vae_mode,
             mean_total_s=round(sum(r["total_s"] for r in rows) / len(rows), 3), mean_s_per_step=round(sum(r["s_per_step"] for r in rows) / len(rows), 4),
             mean_enc_s=round(sum(r["enc_s"] for r in rows) / len(rows), 3), mean_vae_s=round(sum(r["vae_s"] for r in rows) / len(rows), 3),
             mean_prefix_s=round(sum(r["prefix_s"] for r in rows) / len(rows), 3), mean_denoise_s=round(sum(r["denoise_s"] for r in rows) / len(rows), 3))
    print("RESULT", json.dumps(q), flush=True)
    if queue:
        with open("/mnt/nvme/qi21_work/queue.jsonl", "a") as f: f.write(json.dumps(q) + chr(10))
finally:
    close_dev(dev)
print("DONE")
