"""Decode MiniMax H3 latents on the host CPU (diffusers 0.43 VAE + audio VAE) into an mp4 with stereo audio.

Usage: python h3_decode.py bundle.pt latents.pt out.mp4 [--no-audio] [--dtype bf16|fp32]
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3_common import H3_DIR  # noqa: E402


def unpatchify(rows, b):
    pt, ph, pw = 1, 2, 2
    C = 24
    nlf, lh, lw = b["num_latent_frames"], b["latent_height"], b["latent_width"]
    r = rows.reshape(-1, nlf // pt, lh // ph, lw // pw, C, pt, ph, pw).permute(0, 4, 1, 5, 2, 6, 3, 7)
    return r.reshape(-1, C, nlf, lh, lw).contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("latents")
    ap.add_argument("out")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--dtype", default="fp32")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("H3_THREADS", "8")))
    from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

    b = torch.load(a.bundle)
    L = torch.load(a.latents)
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[a.dtype]
    nc = b["num_condition_video_rows"]
    lat = unpatchify(L["latents"][nc:].float(), b)
    timing = {}
    t0 = time.time()
    vae = AutoencoderKLMiniMaxH3.from_pretrained(os.path.join(H3_DIR, "vae"), dtype=dt).eval()
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    with torch.no_grad():
        t1 = time.time()
        video = vae.decode((lat * std + mean).to(dt), return_dict=False)[0]
        timing["vae_decode_s"] = time.time() - t1
    del vae
    pm = torch.tensor((0.485, 0.456, 0.406)).view(1, -1, 1, 1, 1)
    ps = torch.tensor((0.229, 0.224, 0.225)).view(1, -1, 1, 1, 1)
    video = (video.float() * ps + pm).clamp(0, 1)  # [1, 3, F, H, W]
    frames = (video[0].permute(1, 2, 3, 0).numpy() * 255).round().astype(np.uint8)
    base = os.path.splitext(a.out)[0]
    np.save(base + "_frames.npy", frames[:: max(1, len(frames) // 8)])
    wav = None
    if not a.no_audio:
        avae = AutoencoderKLMiniMaxH3Audio.from_pretrained(os.path.join(H3_DIR, "audio_vae"), dtype=torch.float32).eval()
        na = b["num_audio_latents"]
        ar = L["audio_latents"].float().reshape(2, na, -1).permute(0, 2, 1)
        am = torch.tensor(avae.config.latents_mean).view(1, -1, 1)
        asd = torch.tensor(avae.config.latents_std).view(1, -1, 1)
        with torch.no_grad():
            t1 = time.time()
            audio = avae.decode(ar * asd + am, return_dict=False)[0]
            timing["audio_decode_s"] = time.time() - t1
        audio = audio.float().permute(1, 0, 2)[0]  # [2, samples]
        import wave
        wav = base + ".wav"
        x = (audio.clamp(-1, 1).T.numpy() * 32767).astype(np.int16)
        with wave.open(wav, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(avae.config.sampling_rate)
            w.writeframes(x.tobytes())
    F, H, W, _ = frames.shape
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "24",
           "-i", "-"]
    if wav:
        cmd += ["-i", wav, "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", a.out]
    subprocess.run(cmd, input=frames.tobytes(), check=True)
    timing["total_s"] = time.time() - t0
    timing["frames"] = F
    json.dump(timing, open(base + ".decode.json", "w"))
    print("DECODE_DONE", json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()
