#!/usr/bin/env python3
"""Compute PSNR and SSIM between two RGB images."""
import math, sys
import numpy as np
from PIL import Image

a = np.asarray(Image.open(sys.argv[1]).convert("RGB"), dtype=np.float64)
b = np.asarray(Image.open(sys.argv[2]).convert("RGB"), dtype=np.float64)
assert a.shape == b.shape, f"{a.shape} vs {b.shape}"
mse = np.mean((a - b) ** 2)
psnr = 100.0 if mse == 0 else 10.0 * math.log10((255.0 ** 2) / mse)
# Fast global-window SSIM approximation over 8x8 blocks
H, W, C = a.shape
h8, w8 = (H // 8) * 8, (W // 8) * 8
ab = a[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8, 3).transpose(0, 2, 4, 1, 3).reshape(-1, 64)
bb = b[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8, 3).transpose(0, 2, 4, 1, 3).reshape(-1, 64)
mu_a, mu_b = ab.mean(1), bb.mean(1)
va, vb = ab.var(1), bb.var(1)
cov = ((ab - mu_a[:, None]) * (bb - mu_b[:, None])).mean(1)
c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
ssim = float(np.mean(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))))
print(f"IMG_CMP {sys.argv[1]} vs {sys.argv[2]}: PSNR={psnr:.2f} dB  SSIM={ssim:.4f}  max_abs={np.max(np.abs(a-b)):.1f}")
