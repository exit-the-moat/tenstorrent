import os
import sys
import PIL.Image as I

os.makedirs("/tmp/h3prev", exist_ok=True)
files = sys.argv[1:] or [
    "t2i_16mp_1c_hifi2fa.png",
    "t2i_16mp_1c_v2.png",
    "t2i_16mp_sp4_v2.png",
    "edit_16mp_sp4_v2.png",
]
for f in files:
    p = os.path.join("/opt/h3img/out", f)
    if not os.path.exists(p):
        continue
    im = I.open(p)
    im.resize((1200, int(1200 * im.height / im.width))).save(f"/tmp/h3prev/{f}.jpg", quality=88)
    cx, cy = im.width // 2, im.height // 2
    im.crop((cx - 512, cy - 512, cx + 512, cy + 512)).save(f"/tmp/h3prev/{f}.crop.jpg", quality=92)
    print("OK", f, im.size)
