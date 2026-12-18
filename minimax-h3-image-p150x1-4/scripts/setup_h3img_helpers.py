import inspect, os, shutil, subprocess

shutil.copy2("/mnt/nvme/h3_work/pylib_h3_turbo/h3_common.py", "/opt/h3img/pylib/h3_common.py")
src = open("/mnt/nvme/h3_work/pylib_h3_turbo/h3_venc_tt.py").read()
src = src.replace("from h3_common import StWeights", "from h3img_common import StWeights")
src = src.replace('StWeights("vae")', 'StWeights("vae_diffusers")')
open("/opt/h3img/pylib/h3img_venc_tt.py", "w").write(src)
print("OK h3_common.py + h3img_venc_tt.py")

# Check SwiGLU in /mnt/nvme/h3/venv
out = subprocess.check_output([
    "/mnt/nvme/h3/venv/bin/python", "-c",
    "import inspect; from diffusers.models.activations import SwiGLU; print(inspect.getsource(SwiGLU))"
], text=True)
print("=== SwiGLU ===")
print(out)
