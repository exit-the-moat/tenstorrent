import sys, torch, ttnn
sys.path.insert(0, "/opt/ep3/qi21/edit")
from PIL import Image
from diffusers.image_processor import VaeImageProcessor
from ext.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
from qi21_tt import open_dev
from vae_enc_tt import VaeEncTT
from refs_tt import calc_dims
ip = VaeImageProcessor(vae_scale_factor=16, vae_latent_channels=64)
vae = AutoencoderKLQwenImage21.from_pretrained("/models/qwen-image-2.1", subfolder="vae", torch_dtype=torch.float32).eval()
img = Image.open(sys.argv[2]).convert("RGBA"); R = int(sys.argv[1]); iw, ih = calc_dims(R, *img.size)
x = ip.preprocess(img, width=iw, height=ih).float()
e = vae.encoder; refd = {}
hk = lambda n: (lambda m, a, o: refd.__setitem__(n, o.detach().float().squeeze(2)))
e.conv_in.register_forward_hook(hk("conv_in"))
for i, d in enumerate(e.down_blocks): d.register_forward_hook(hk(f"down{i}"))
e.mid_block.register_forward_hook(hk("mid"))
with torch.no_grad(): vae.encode(x.unsqueeze(2))
dev = open_dev()
try:
    enc = VaeEncTT(dev, vae); enc.dbg = {}
    enc(x)
    for k in refd:
        if k in enc.dbg:
            A = enc.dbg[k][:, :refd[k].shape[1]]; B = refd[k]
            print(k, tuple(B.shape), "pcc", float(torch.corrcoef(torch.stack([A.flatten(), B.flatten()]))[0, 1]) if A.shape == B.shape else ("shape", tuple(A.shape)), flush=True)
finally:
    ttnn.close_mesh_device(dev)
