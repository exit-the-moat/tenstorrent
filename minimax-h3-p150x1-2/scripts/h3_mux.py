"""Audio decode (CPU, diffusers 0.43 audio VAE) + mux the card-decoded frames into an mp4.
Usage: h3_mux.py bundle latents video.npy out.mp4"""
import json, os, subprocess, sys, time, wave
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3_common import H3_DIR
torch.set_num_threads(int(os.environ.get("H3_THREADS", "8")))
from diffusers import AutoencoderKLMiniMaxH3Audio
import imageio_ffmpeg
b = torch.load(sys.argv[1]); L = torch.load(sys.argv[2]); frames = np.load(sys.argv[3]); out = sys.argv[4]
t0 = time.time()
avae = AutoencoderKLMiniMaxH3Audio.from_pretrained(os.path.join(H3_DIR, "audio_vae"), dtype=torch.float32).eval()
na = b["num_audio_latents"]
ar = L["audio_latents"].float().reshape(2, na, -1).permute(0, 2, 1)
am = torch.tensor(avae.config.latents_mean).view(1, -1, 1); asd = torch.tensor(avae.config.latents_std).view(1, -1, 1)
with torch.no_grad():
    audio = avae.decode(ar * asd + am, return_dict=False)[0].float().permute(1, 0, 2)[0]
ta = time.time() - t0
wav = os.path.splitext(out)[0] + ".wav"
x = (audio.clamp(-1, 1).T.numpy() * 32767).astype(np.int16)
with wave.open(wav, "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(avae.config.sampling_rate); w.writeframes(x.tobytes())
F, H, W, _ = frames.shape
cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "24", "-i", "-",
       "-i", wav, "-c:a", "aac", "-b:a", "192k", "-shortest", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", out]
subprocess.run(cmd, input=frames.tobytes(), check=True)
idx = np.linspace(0, F - 1, 9).round().astype(int)
from PIL import Image
sheet = np.concatenate([np.concatenate(list(frames[idx[r*3:(r+1)*3]]), 1) for r in range(3)], 0)
Image.fromarray(sheet).resize((sheet.shape[1] // 2, sheet.shape[0] // 2)).save(os.path.splitext(out)[0] + "_sheet.jpg", quality=90)
print("MUX_DONE", json.dumps(dict(audio_decode_s=ta, mux_s=time.time() - t0 - ta, frames=F)), flush=True)
