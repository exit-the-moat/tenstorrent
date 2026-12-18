import os
import PIL.Image as I

os.makedirs("/tmp/h3prev_gates", exist_ok=True)
pairs = [
    ("bf4_t2i", "/opt/h3img/out/gates/sp4_bf4/b_t2i_4736x3552_sp4_r0.png"),
    ("bf4_edit", "/opt/h3img/out/gates/sp4_bf4/b_edit_4096_sp4_r0.png"),
    ("sp50_t2i", "/opt/h3img/out/gates/sp4_sparse_0p50/b_t2i_4736x3552_sp4_r0.png"),
    ("sp50_edit", "/opt/h3img/out/gates/sp4_sparse_0p50/b_edit_4096_sp4_r0.png"),
    ("sp35_t2i", "/opt/h3img/out/gates/sp4_sparse_0p35/b_t2i_4736x3552_sp4_r0.png"),
    ("sp35_edit", "/opt/h3img/out/gates/sp4_sparse_0p35/b_edit_4096_sp4_r0.png"),
]
for tag, p in pairs:
    if not os.path.exists(p):
        print("MISSING", tag, p)
        continue
    im = I.open(p)
    im.resize((1000, int(1000 * im.height / im.width))).save(f"/tmp/h3prev_gates/{tag}.jpg", quality=88)
    cx, cy = im.width // 2, im.height // 2
    im.crop((cx - 512, cy - 512, cx + 512, cy + 512)).save(f"/tmp/h3prev_gates/{tag}.crop.jpg", quality=92)
    print("OK", tag, im.size)
