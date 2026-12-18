import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def psnr_ssim(a_path, b_path):
    a = np.asarray(Image.open(a_path).convert('RGB'), dtype=np.float32)
    b = np.asarray(Image.open(b_path).convert('RGB'), dtype=np.float32)
    mse = float(np.mean((a - b) ** 2))
    psnr = 100.0 if mse < 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse)
    # 8x8 block SSIM on luminance for fast accurate parity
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

def make_sheet(items, crop_box, out_jpg, title):
    tw = 560
    imgs = [Image.open(p).convert('RGB') for _, p in items]
    w0, h0 = imgs[0].size
    th = int(round(tw * h0 / w0))
    ch = tw  # square crop box scaled to tw x tw
    pad = 12
    hdr = 44
    lbl = 34
    W = pad + len(items) * (tw + pad)
    H = hdr + lbl + th + pad + lbl + ch + pad
    canvas = Image.new('RGB', (W, H), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    try:
        font_t = ImageFont.truetype('/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf', 22)
        font_l = ImageFont.truetype('/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf', 15)
    except Exception:
        font_t = ImageFont.load_default()
        font_l = font_t
    draw.text((pad, 10), title, fill=(240, 244, 248), font=font_t)
    for idx, ((label, _), im) in enumerate(zip(items, imgs)):
        x = pad + idx * (tw + pad)
        draw.text((x + 4, hdr + 8), label, fill=(220, 230, 240), font=font_l)
        full_r = im.resize((tw, th), Image.LANCZOS)
        canvas.paste(full_r, (x, hdr + lbl))
        cx, cy, cs = crop_box
        crop = im.crop((cx, cy, cx + cs, cy + cs)).resize((tw, ch), Image.NEAREST)
        y2 = hdr + lbl + th + pad
        draw.text((x + 4, y2 + 8), f'100% crop ({cs}x{cs} @ {cx},{cy})', fill=(170, 210, 255), font=font_l)
        canvas.paste(crop, (x, y2 + lbl))
    canvas.save(out_jpg, quality=92)
    print(f'WROTE {out_jpg} ({W}x{H})')

OUT = '/opt/h3img/out'
os.makedirs('/opt/h3img/out/sheets', exist_ok=True)

# 1. Complete PSNR/SSIM parity matrix
pairs = [
    ('T2I 16MP: 1c HiFi2 vs 1c LoFi v4', f'{OUT}/t2i_16mp_1c_hifi2fa.png', f'{OUT}/warm_v4/c1/b_t2i_4736x3552_sp1_r0.png'),
    ('T2I 16MP: 1c HiFi2 vs SP2 v4', f'{OUT}/t2i_16mp_1c_hifi2fa.png', f'{OUT}/warm_v4/sp2/b_t2i_4736x3552_sp2_r0.png'),
    ('T2I 16MP: 1c HiFi2 vs SP4 Dense v4', f'{OUT}/t2i_16mp_1c_hifi2fa.png', f'{OUT}/warm_v4/sp4/b_t2i_4736x3552_sp4_r0.png'),
    ('T2I 16MP: 1c v4 vs SP4 Dense v4', f'{OUT}/warm_v4/c1/b_t2i_4736x3552_sp1_r0.png', f'{OUT}/warm_v4/sp4/b_t2i_4736x3552_sp4_r0.png'),
    ('T2I 16MP: SP4 Dense v4 vs SP4 BF4', f'{OUT}/warm_v4/sp4/b_t2i_4736x3552_sp4_r0.png', f'{OUT}/gates/sp4_bf4/b_t2i_4736x3552_sp4_r0.png'),
    ('T2I 16MP: SP4 Dense v4 vs SP4 Sparse 0.50', f'{OUT}/warm_v4/sp4/b_t2i_4736x3552_sp4_r0.png', f'{OUT}/gates/sp4_sparse_0p50/b_t2i_4736x3552_sp4_r0.png'),
    ('T2I 16MP: SP4 Dense v4 vs SP4 Sparse 0.35', f'{OUT}/warm_v4/sp4/b_t2i_4736x3552_sp4_r0.png', f'{OUT}/gates/sp4_sparse_0p35/b_t2i_4736x3552_sp4_r0.png'),
    ('T2I 16MP: 1c v4 vs 1c Sparse 0.35', f'{OUT}/warm_v4/c1/b_t2i_4736x3552_sp1_r0.png', f'{OUT}/gates/c1_sparse_0p35/b_t2i_4736x3552_sp1_r0.png'),
    ('T2I 16MP: DP4 c0 vs c1', f'{OUT}/cluster/dp4/c0/b_t2i_4736x3552_sp1_r0.png', f'{OUT}/cluster/dp4/c1/b_t2i_4736x3552_sp1_r0.png'),
    ('T2I 2048: 1c v4 vs SP4 Dense v4', f'{OUT}/warm_v4/c1/b_t2i_2048_sp1_r0.png', f'{OUT}/warm_v4/sp4/b_t2i_2048_sp4_r0.png'),
    ('T2I 2048: SP4 Dense v4 vs SP4 BF4', f'{OUT}/warm_v4/sp4/b_t2i_2048_sp4_r0.png', f'{OUT}/gates/sp4_bf4/b_t2i_2048_sp4_r0.png'),
    ('Edit 16MP: 1c HiFi2 vs SP4 Dense v4', f'{OUT}/edit_16mp_1c_hifi2fa.png', f'{OUT}/warm_v4/sp4/b_edit_4096_sp4_r0.png'),
    ('Edit 16MP: 1c LoFi vs SP4 Dense v4', f'{OUT}/edit_16mp_1c_lofi.png', f'{OUT}/warm_v4/sp4/b_edit_4096_sp4_r0.png'),
    ('Edit 16MP: SP4 Dense v4 vs SP4 BF4', f'{OUT}/warm_v4/sp4/b_edit_4096_sp4_r0.png', f'{OUT}/gates/sp4_bf4/b_edit_4096_sp4_r0.png'),
    ('Edit 16MP: SP4 Dense v4 vs SP4 Sparse 0.50', f'{OUT}/warm_v4/sp4/b_edit_4096_sp4_r0.png', f'{OUT}/gates/sp4_sparse_0p50/b_edit_4096_sp4_r0.png'),
    ('Edit 16MP: SP4 Dense v4 vs SP4 Sparse 0.35', f'{OUT}/warm_v4/sp4/b_edit_4096_sp4_r0.png', f'{OUT}/gates/sp4_sparse_0p35/b_edit_4096_sp4_r0.png'),
]
res = {}
for name, p1, p2 in pairs:
    psnr, ssim = psnr_ssim(p1, p2)
    res[name] = (psnr, ssim)
    print(f'PARITY | {name:44s} | PSNR={psnr:6.2f} dB | SSIM={ssim:.4f}')

# 2. Contact sheets
t2i_items = [
    ('1c HiFi2 Ref', f'{OUT}/t2i_16mp_1c_hifi2fa.png'),
    (f'1c Dense v4 ({res["T2I 16MP: 1c HiFi2 vs 1c LoFi v4"][0]:.1f} dB)', f'{OUT}/warm_v4/c1/b_t2i_4736x3552_sp1_r0.png'),
    (f'SP=4 Dense v4 ({res["T2I 16MP: 1c HiFi2 vs SP4 Dense v4"][0]:.1f} dB)', f'{OUT}/warm_v4/sp4/b_t2i_4736x3552_sp4_r0.png'),
    (f'SP=4 BF4 FFN ({res["T2I 16MP: SP4 Dense v4 vs SP4 BF4"][0]:.1f} dB vs SP4)', f'{OUT}/gates/sp4_bf4/b_t2i_4736x3552_sp4_r0.png'),
    (f'SP=4 Sparse 0.35 ({res["T2I 16MP: SP4 Dense v4 vs SP4 Sparse 0.35"][0]:.1f} dB)', f'{OUT}/gates/sp4_sparse_0p35/b_t2i_4736x3552_sp4_r0.png'),
]
make_sheet(t2i_items, (2000, 1450, 560), f'{OUT}/sheets/sheet_h3img_t2i_16mp.jpg',
           'MiniMax-H3-Image 16.8 MP (4736x3552) T2I — Blackhole p150a Certification Matrix')

edit_items = [
    ('1c HiFi2 Ref', f'{OUT}/edit_16mp_1c_hifi2fa.png'),
    ('1c LoFi Base', f'{OUT}/edit_16mp_1c_lofi.png'),
    (f'SP=4 Dense v4 ({res["Edit 16MP: 1c HiFi2 vs SP4 Dense v4"][0]:.1f} dB)', f'{OUT}/warm_v4/sp4/b_edit_4096_sp4_r0.png'),
    (f'SP=4 BF4 FFN ({res["Edit 16MP: SP4 Dense v4 vs SP4 BF4"][0]:.1f} dB vs SP4)', f'{OUT}/gates/sp4_bf4/b_edit_4096_sp4_r0.png'),
    (f'SP=4 Sparse 0.35 ({res["Edit 16MP: SP4 Dense v4 vs SP4 Sparse 0.35"][0]:.1f} dB)', f'{OUT}/gates/sp4_sparse_0p35/b_edit_4096_sp4_r0.png'),
]
make_sheet(edit_items, (1880, 1220, 640), f'{OUT}/sheets/sheet_h3img_edit_16mp.jpg',
           'MiniMax-H3-Image 16.8 MP (4096x4096) Multi-Ref Edit — Blackhole p150a Certification Matrix')
