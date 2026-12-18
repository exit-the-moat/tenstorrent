#!/usr/bin/env python3
"""img21: compare two image sets (same prompt/seed file names): PSNR, SSIM on the 1920x1080 crops; side-by-side sheet
(reference | candidate | 4x abs diff). Usage: cmp.py <ref_dir> <cand_dir> <out_json>"""
import glob, json, os, sys
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim
ref, cand, out = sys.argv[1:4]
rows = []; tiles = []
for f in sorted(glob.glob(os.path.join(ref, "*_1920x1080.png"))):
    g = os.path.join(cand, os.path.basename(f))
    if not os.path.exists(g): continue
    a = np.asarray(Image.open(f).convert("RGB")).astype(np.float64); b = np.asarray(Image.open(g).convert("RGB")).astype(np.float64)
    mse = ((a - b) ** 2).mean(); psnr = 10 * np.log10(255 ** 2 / mse) if mse > 0 else 99
    s = ssim(a, b, channel_axis=2, data_range=255)
    rows.append(dict(image=os.path.basename(f), psnr=round(psnr, 2), ssim=round(float(s), 4)))
    d = np.clip(np.abs(a - b) * 4, 0, 255).astype(np.uint8)
    t = [Image.fromarray(x.astype(np.uint8)).resize((480, 270)) for x in (a, b, d)]
    row = Image.new("RGB", (1440, 270)); [row.paste(x, (i * 480, 0)) for i, x in enumerate(t)]; tiles.append(row)
sheet = Image.new("RGB", (1440, 270 * len(tiles))); [sheet.paste(t, (0, i * 270)) for i, t in enumerate(tiles)]
sheet.save(out.replace(".json", "_sheet.jpg"), quality=88)
res = dict(ref=ref, cand=cand, images=rows, mean_psnr=round(float(np.mean([r["psnr"] for r in rows])), 2), mean_ssim=round(float(np.mean([r["ssim"] for r in rows])), 4))
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res))
