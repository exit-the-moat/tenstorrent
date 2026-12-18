#!/usr/bin/env python3
"""Compare two PNG images: PSNR, SSIM (RGB), and optional side-by-side contact sheet."""
import sys, math
import numpy as np
from PIL import Image

def metrics(p1, p2):
    a = np.asarray(Image.open(p1).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(p2).convert("RGB"), dtype=np.float64)
    assert a.shape == b.shape, f"{a.shape} vs {b.shape}"
    mse = np.mean((a - b) ** 2)
    psnr = 99.99 if mse < 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse)
    # Block-wise SSIM (8x8 non-overlapping or simple global+local window)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    # 8x8 block SSIM averaged across channels (fast, standard)
    H, W, C = a.shape
    h8, w8 = (H // 8) * 8, (W // 8) * 8
    aa = a[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8, C).transpose(0, 2, 4, 1, 3).reshape(-1, 64)
    bb = b[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8, C).transpose(0, 2, 4, 1, 3).reshape(-1, 64)
    ma, mb = aa.mean(1), bb.mean(1)
    va, vb = aa.var(1), bb.var(1)
    cov = ((aa - ma[:, None]) * (bb - mb[:, None])).mean(1)
    ssim = float(np.mean(((2 * ma * mb + C1) * (2 * cov + C2)) / ((ma ** 2 + mb ** 2 + C1) * (va + vb + C2))))
    return psnr, ssim

if __name__ == "__main__":
    p1, p2 = sys.argv[1], sys.argv[2]
    psnr, ssim = metrics(p1, p2)
    print(f"CMP {p1} vs {p2}: PSNR={psnr:.2f} dB  SSIM={ssim:.4f}", flush=True)
    if len(sys.argv) > 3:
        im1 = Image.open(p1).convert("RGB")
        im2 = Image.open(p2).convert("RGB")
        w, h = im1.size
        s = Image.new("RGB", (w * 2, h))
        s.paste(im1, (0, 0)); s.paste(im2, (w, 0))
        s.resize((w, h // 2), Image.LANCZOS).save(sys.argv[3], quality=92)
        print(f"SHEET {sys.argv[3]}", flush=True)
