import os
from PIL import Image

os.makedirs("/opt/h3img/out/previews", exist_ok=True)
for fn in ["t2i_2048_1c_lofi.png", "t2i_16mp_1c_lofi.png", "edit_16mp_1c_lofi.png"]:
    p = os.path.join("/opt/h3img/out", fn)
    im = Image.open(p)
    w, h = im.size
    print(f"{fn}: {w}x{h}")
    # Downscaled preview (max 1200px)
    scale = 1200.0 / max(w, h)
    prev = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    prev.save(f"/opt/h3img/out/previews/{fn[:-4]}_prev.jpg", quality=90)
    # Center 1024x1024 100% pixel crop
    cx, cy = w // 2, h // 2
    crop = im.crop((cx - 512, cy - 512, cx + 512, cy + 512))
    crop.save(f"/opt/h3img/out/previews/{fn[:-4]}_crop.jpg", quality=92)
print("PREVIEWS_DONE")
