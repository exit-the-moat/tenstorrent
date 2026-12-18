import json
import math
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def psnr_ssim(a_path, b_path):
    a = np.asarray(Image.open(a_path).convert('RGB'), dtype=np.float32)
    b = np.asarray(Image.open(b_path).convert('RGB'), dtype=np.float32)
    mse = float(np.mean((a - b) ** 2))
    psnr = 100.0 if mse < 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse)
    ya = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    yb = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]
    H, W = (ya.shape[0] // 8) * 8, (ya.shape[1] // 8) * 8
    ba = ya[:H, :W].reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    bb = yb[:H, :W].reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    ma, mb = ba.mean(axis=1), bb.mean(axis=1)
    va, vb = ba.var(axis=1), bb.var(axis=1)
    cov = ((ba - ma[:, None]) * (bb - mb[:, None])).mean(axis=1)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = float(np.mean(((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))))
    return psnr, ssim

OUT = '/opt/h3img/out'
os.makedirs(f'{OUT}/sheets', exist_ok=True)

# 1. Parity for clean Exit the Moat 16.8 MP Edit
edit_pairs = [
    ('Moat Edit 16MP: 1c HiFi2 vs 1c Dense v4', f'{OUT}/edit_16mp_1c_hifi2fa.png', f'{OUT}/edit_16mp_1c_v4.png'),
    ('Moat Edit 16MP: 1c HiFi2 vs SP4 Dense v4', f'{OUT}/edit_16mp_1c_hifi2fa.png', f'{OUT}/warm_v4/sp4/b_edit_4096_sp4_r0.png'),
    ('Moat Edit 16MP: 1c Dense v4 vs SP4 Dense v4', f'{OUT}/edit_16mp_1c_v4.png', f'{OUT}/warm_v4/sp4/b_edit_4096_sp4_r0.png'),
    ('Moat Edit 16MP: SP4 Dense v4 vs SP4 BF4', f'{OUT}/warm_v4/sp4/b_edit_4096_sp4_r0.png', f'{OUT}/gates/sp4_bf4/b_edit_4096_sp4_r0.png'),
    ('Moat Edit 16MP: SP4 Dense v4 vs SP4 Sparse 0.50', f'{OUT}/warm_v4/sp4/b_edit_4096_sp4_r0.png', f'{OUT}/gates/sp4_sparse_0p50/b_edit_4096_sp4_r0.png'),
    ('Moat Edit 16MP: SP4 Dense v4 vs SP4 Sparse 0.35', f'{OUT}/warm_v4/sp4/b_edit_4096_sp4_r0.png', f'{OUT}/gates/sp4_sparse_0p35/b_edit_4096_sp4_r0.png'),
]
for name, p1, p2 in edit_pairs:
    psnr, ssim = psnr_ssim(p1, p2)
    print(f'PARITY | {name:48s} | PSNR={psnr:6.2f} dB | SSIM={ssim:.4f}')

# 2. Step-vs-Step-6 convergence metrics
for bname in ['b_t2i_2048', 'b_t2i_4736x3552', 'b_edit_4096']:
    sdir = f'{OUT}/step_previews/{bname}_steps'
    meta = json.load(open(f'{sdir}/meta.json'))
    final_png = f'{sdir}/step_06.png'
    print(f'=== STEP CONVERGENCE: {bname} ({meta["size"]}) ===')
    for st in meta['steps']:
        p = st['png']
        psnr, ssim = psnr_ssim(p, final_png)
        st['psnr_vs_final'] = round(psnr, 2)
        st['ssim_vs_final'] = round(ssim, 4)
        print(f"  Step {st['step']}/6 | cum_dit={st['cum_dit_s']:5.2f}s | sigma_next={st['sigma_next']:.4f} | PSNR={psnr:6.2f} dB | SSIM={ssim:.4f}")
    with open(f'{sdir}/meta_metrics.json', 'w') as f:
        json.dump(meta, f, indent=2)

# 3. Quick 1024px preview of b_edit_4096 final + 6-step overview strip for visual inspection
Image.open(f'{OUT}/warm_v4/sp4/b_edit_4096_sp4_r0.png').convert('RGB').resize((1024, 1024), Image.LANCZOS).save(f'{OUT}/sheets/prev_moat_edit_final.jpg', quality=92)

for bname in ['b_t2i_4736x3552', 'b_edit_4096']:
    sdir = f'{OUT}/step_previews/{bname}_steps'
    meta = json.load(open(f'{sdir}/meta_metrics.json'))
    tw = 420
    im0 = Image.open(f'{sdir}/step_01.png').convert('RGB')
    th = int(round(tw * im0.size[1] / im0.size[0]))
    pad = 10
    hdr = 36
    W = pad + 6 * (tw + pad)
    H = hdr + th + pad
    can = Image.new('RGB', (W, H), (18, 20, 24))
    dr = ImageDraw.Draw(can)
    try:
        fn = ImageFont.truetype('/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf', 15)
    except Exception:
        fn = ImageFont.load_default()
    for i, st in enumerate(meta['steps'][1:]):
        x = pad + i * (tw + pad)
        im = Image.open(st['png']).convert('RGB').resize((tw, th), Image.LANCZOS)
        can.paste(im, (x, hdr))
        lbl = f"Step {st['step']}/6 | {st['cum_dit_s']:.2f}s | {st['psnr_vs_final']:.1f} dB / {st['ssim_vs_final']:.3f}"
        dr.text((x + 4, 10), lbl, fill=(230, 240, 250), font=fn)
    can.save(f'{OUT}/sheets/strip_{bname}.jpg', quality=92)
    print(f'WROTE strip_{bname}.jpg')
