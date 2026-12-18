#!/usr/bin/env python3
"""img21: VAE decoder on the card vs diffusers (fp32, CPU, same container) on real latents.
Usage: vae_pcc.py <latents.pt> [crop_h crop_w]   (crop of the latent grid, default full 68x120)"""
import os, sys, time
import torch, ttnn
sys.path.insert(0, "/opt/ep3/qi21/model")
from ext.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
from vae_tt import VaeDecTT
from qi21_tt import open_dev
torch.set_num_threads(8)
lat = torch.load(sys.argv[1]).float()
H, W = 68, 120
ch, cw = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (H, W)
vae = AutoencoderKLQwenImage21.from_pretrained("/models/qwen-image-2.1", subfolder="vae", torch_dtype=torch.float32).eval()
z = lat.transpose(1, 2).reshape(1, 64, 1, H, W)[:, :, :, :ch, :cw]
mean = torch.tensor(vae.config.latents_mean).view(1, 64, 1, 1, 1); std = torch.tensor(vae.config.latents_std).view(1, 64, 1, 1, 1)
z = z * std + mean
refd = {}
d = vae.decoder
def hk(name):
    return lambda m, a, o: refd.__setitem__(name, (o[0] if isinstance(o, tuple) else o).detach().float().squeeze(2))
vae.post_quant_conv.register_forward_hook(hk("pq")); d.conv_in.register_forward_hook(hk("conv_in"))
for j, r in enumerate([d.mid_block.resnets[0], d.mid_block.attentions[0], d.mid_block.resnets[1]]): r.register_forward_hook(hk(f"mid{j}"))
for j, u in enumerate(d.up_blocks): u.register_forward_hook(hk(f"up{j}"))
d.mid_block.resnets[0].norm1.register_forward_hook(hk("r_n1")); d.mid_block.resnets[0].conv1.register_forward_hook(hk("r_c1"))
t0 = time.time()
with torch.no_grad():
    ref = vae.decode(z, return_dict=False)[0][:, :, 0]
tcpu = time.time() - t0
print(f"cpu decode {tcpu:.1f}s {tuple(ref.shape)}", flush=True)
dev = open_dev()
try:
    m = VaeDecTT(dev, vae, slice_div=int(os.environ.get("SDIV", "1")), noslice=int(os.environ.get("NOSLICE", "0")), fid=os.environ.get("VFID", "HiFi4")); m.dbg = {} if os.environ.get("DBG") else None
    # unit test: card silu + conv1 of mid resnet 0 on the torch norm1 output
    def P(a, b): return float(torch.corrcoef(torch.stack([a.flatten().float(), b.flatten().float()]))[0, 1])
    hh, ww = refd["r_n1"].shape[-2:]
    xin = refd["r_n1"].permute(0, 2, 3, 1).reshape(1, 1, hh * ww, -1)
    tx = ttnn.from_torch(xin.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    ts = ttnn.silu(tx)
    s_card = ttnn.to_torch(ttnn.get_device_tensors(ts)[0]).float().reshape(xin.shape)
    print("unit silu pcc", P(s_card, torch.nn.functional.silu(xin)), flush=True)
    yc = m.conv(m.mid[0]["c1"], ts, hh, ww)
    yc = ttnn.to_torch(ttnn.get_device_tensors(yc)[0]).float().reshape(1, hh, ww, -1).permute(0, 3, 1, 2)
    print("unit conv1 pcc", P(yc, refd["r_c1"]), flush=True)
    ref_c = torch.nn.functional.conv2d(torch.nn.functional.silu(refd["r_n1"]), d.mid_block.resnets[0].conv1.weight, d.mid_block.resnets[0].conv1.bias, padding=1)
    print("torch conv2d vs hook r_c1 pcc", P(ref_c, refd["r_c1"]), flush=True)
    for rep in range(3):
        m.timing = {} if rep == 2 else None
        t0 = time.time(); out = m(z[:, :, 0]); tdev = time.time() - t0
        if m.timing: print("timing", {k: round(v, 3) for k, v in m.timing.items() if k != "_t"}, flush=True)
        a, b = out.flatten(), ref.flatten()
        pcc = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
        psnr = float(10 * torch.log10(4 / ((out - ref) ** 2).mean()))
        print(f"rep {rep}: card {tdev:.2f}s pcc {pcc:.6f} psnr {psnr:.2f} dB", flush=True)
        if m.dbg and "r_s1" in m.dbg:
            sref = torch.nn.functional.silu(refd["r_n1"])
            print("  r_s1:", P(m.dbg["r_s1"], sref), " r_s1rm:", P(m.dbg["r_s1rm"], sref), flush=True)
        for k in refd:
            if m.dbg and k in m.dbg:
                A, B = m.dbg[k][:, :refd[k].shape[1]], refd[k]
                if A.shape != B.shape: print(k, "shape", tuple(A.shape), tuple(B.shape)); continue
                print(f"  {k}: pcc {float(torch.corrcoef(torch.stack([A.flatten(), B.flatten()]))[0, 1]):.5f}", flush=True)
    torch.save(dict(ref=ref, out=out), "/mnt/nvme/qi21/vae_pcc_last.pt")
finally:
    ttnn.close_mesh_device(dev)
print("DONE")
