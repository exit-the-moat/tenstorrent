# SPDX-License-Identifier: Apache-2.0
# loa-qi21: the Qwen-Image 2.1 VAE ENCODER (diffusers AutoencoderKLQwenImage21, one frame) on the p150a with ttnn, for
# the reference images. Same building blocks as vae_tt.VaeDecTT (2D convs, RMS norm, single-head mid attention).
# Structure for one frame: conv_in (4 -> 96), five residual down blocks (2 res blocks each; blocks 0-3 end in
# ZeroPad2d((0,1,0,1)) + 3x3 stride-2 conv, plus the AvgDown3D shortcut of the block input = space-to-depth and a group
# mean (factor_t 2 pads one zero frame in front, so the real frame is half of each temporal group: an exact constant
# matmul), mid (res, attention, res), RMS norm + SiLU + conv_out, quant_conv; the latent = the mean half (argmax).
import math, os, time
import torch
import ttnn
from models.tt_dit.layers.conv2d import Conv2d
from vae_tt import VaeDecTT, _c, _Slices, _pc


class VaeEncTT(VaeDecTT):
    def __init__(self, dev, vae, slice_div=2, noslice=0, fid="HiFi4"):
        self.dev = dev
        Conv2d.slice_default = _Slices(slice_div, noslice)
        Conv2d.compute_config = ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, fid), math_approx_mode=False,
                                                                fp32_dest_acc_en=True, packer_l1_acc=False)
        self.dbg = None; self.timing = None
        self.cfg_dram_all = os.environ.get("QI21_VENC_CFGDRAM", "1") == "1"   # img21: conv config tensors in DRAM (L1_SMALL fills up across input sizes)
        self.cc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                         fp32_dest_acc_en=True, packer_l1_acc=False)
        e = vae.encoder
        self.cin = e.conv_in.in_channels
        self.conv_in = _c(dev, e.conv_in, 3, 1)
        self.downs = []
        for db in e.down_blocks:
            d = dict(res=[self._res(r) for r in db.resnets], down=None, avg=None)
            if db.downsampler is not None:
                if os.environ.get("QI21_VENC_S2D", "1") == "1":
                    d["down"] = self._s2d_conv(db.downsampler.resample[1]); d["s2d"] = True
                else:
                    d["down"] = _c(dev, db.downsampler.resample[1], 3, 0)
            s = db.avg_shortcut
            if s.factor > 1 or s.in_channels != s.out_channels:
                d["avg"] = self._avg_matrix(s)
            self.downs.append(d)
        self.mid = [self._res(e.mid_block.resnets[0]), self._attn(e.mid_block.attentions[0]), self._res(e.mid_block.resnets[1])]
        self.norm_out = self._norm(e.norm_out)
        self.conv_out = _c(dev, e.conv_out, 3, 1)
        # quant_conv (1x1, 128 -> 128); only the mean half (first z_dim outputs) is needed for argmax
        q = vae.quant_conv
        z = q.out_channels // 2
        qq = torch.nn.Conv2d(q.in_channels, z, 1)
        with torch.no_grad():
            qq.weight.copy_(q.weight[:z]); qq.bias.copy_(q.bias[:z])
        self.quant = _c(dev, qq, 1, 0)
        self.z = z

    def _s2d_conv(self, conv):
        """img21: ZeroPad2d((0,1,0,1)) + 3x3 stride-2 conv == a 2x2 stride-1 conv on the space-to-depth input
        (channels (a, b, c), a/b = row/col parity) with one zero block padded at the bottom/right; exact remap of the weights."""
        W = conv.weight.detach().float(); O, C = W.shape[0], W.shape[1]
        W2 = torch.zeros(O, 4 * C, 2, 2)
        for dI in range(2):
            for dJ in range(2):
                for a in range(2):
                    for b in range(2):
                        di, dj = 2 * dI + a, 2 * dJ + b
                        if di <= 2 and dj <= 2:
                            W2[:, (a * 2 + b) * C:(a * 2 + b + 1) * C, dI, dJ] = W[:, :, di, dj]
        m = Conv2d(4 * C, O, kernel_size=2, padding=0, mesh_device=self.dev)
        m.load_torch_state_dict({"weight": W2, "bias": conv.bias.detach().float()})
        m.real_out = O; m.C = C
        return m

    def conv_down_s2d(self, m, x, h, w):
        C = m.C
        y = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        y = ttnn.reshape(y, (h // 2, 2, w // 2, 2 * C))        # [I, a, J, (b, c)]
        y = ttnn.permute(y, (0, 2, 1, 3))                       # [I, J, a, (b, c)]
        y = ttnn.reshape(y, (1, h // 2, w // 2, 4 * C))         # channels (a, b, c)
        y = ttnn.pad(y, [(0, 0), (0, 1), (0, 1), (0, 0)], value=0.0)
        y = ttnn.reshape(y, (1, 1, (h // 2 + 1) * (w // 2 + 1), 4 * C))
        out = self.conv(m, y, h // 2 + 1, w // 2 + 1)            # stride-1 path of the decoder (tuned configs)
        return out

    def _avg_matrix(self, s):
        """AvgDown3D for one frame as a matmul on the space-to-depth input (rows (i, j, c)): exact."""
        C, O, ft, fs, g = s.in_channels, s.out_channels, s.factor_t, s.factor_s, s.group_size
        M = torch.zeros(fs * fs * C, O)
        for i in range(fs):
            for j in range(fs):
                for c in range(C):
                    idx = ((c * ft + ft - 1) * fs + i) * fs + j     # the real frame is the last of the ft (zero-padded in front)
                    M[(i * fs + j) * C + c, idx // g] += 1.0 / g
        return dict(C=C, O=O, fs=fs, M=ttnn.from_torch(M.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev))

    def avgdown(self, a, x, h, w):
        C, fs = a["C"], a["fs"]
        y = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        y = ttnn.reshape(y, (h // fs, fs, w // fs, fs * C))
        y = ttnn.permute(y, (0, 2, 1, 3))
        y = ttnn.reshape(y, (1, 1, (h // fs) * (w // fs), fs * fs * C))
        y = ttnn.to_layout(y, ttnn.TILE_LAYOUT)
        return ttnn.matmul(y, a["M"], compute_kernel_config=self.cc)

    def conv_down(self, m, x, h, w):
        """ZeroPad2d((0, 1, 0, 1)) + 3x3 stride-2 conv (no padding)."""
        if x.layout != ttnn.ROW_MAJOR_LAYOUT:
            x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        c = m.in_channels
        x = ttnn.reshape(x, (1, h, w, c))
        x = ttnn.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)], value=0.0)
        x = ttnn.reshape(x, (1, 1, (h + 1) * (w + 1), c))
        ns = Conv2d.slice_default.get((h, w, m.in_channels, m.out_channels), max(1, math.ceil(w / 32)))
        cc = ttnn.Conv2dConfig(act_block_h_override=32, enable_act_double_buffer=True, enable_weights_double_buffer=True,
                               config_tensors_in_dram=(h * w > 1024 * 1024))
        y, (ho, wo), (m._prepared_weight, m._prepared_bias) = ttnn.conv2d(
            input_tensor=x, weight_tensor=m._prepared_weight or m.weight.data, bias_tensor=m._prepared_bias or m.bias.data,
            in_channels=m.in_channels, out_channels=m.out_channels, device=self.dev, kernel_size=(3, 3), stride=(2, 2),
            padding=(0, 0), batch_size=1, input_height=h + 1, input_width=w + 1, conv_config=cc, compute_config=Conv2d.compute_config,
            slice_config=ttnn.Conv2dSliceConfig(num_slices=ns, slice_type=ttnn.Conv2dDRAMSliceWidth) if ns > 1 else None,
            return_output_dim=True, return_weights_and_bias=True)
        assert (ho, wo) == (h // 2, w // 2), (ho, wo, h, w)
        return ttnn.reshape(y, (1, 1, ho * wo, m.out_channels))

    def __call__(self, x):
        """x: torch [1, 4, H, W] in [-1, 1] (RGBA, diffusers preprocess). Returns the latent mean [1, 64, H/16, W/16] (fp32)."""
        b, c, h, w = x.shape
        xp = torch.zeros(1, h, w, _pc(c)); xp[..., :c] = x[0].permute(1, 2, 0)
        t = ttnn.from_torch(xp.reshape(1, 1, h * w, -1).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
        dbg = self.dbg
        grab = (lambda k, tt, hh, ww: dbg.__setitem__(k, ttnn.to_torch(ttnn.get_device_tensors(tt)[0]).float().reshape(1, hh, ww, -1).permute(0, 3, 1, 2))) if dbg is not None else (lambda *a: None)
        t = self.conv(self.conv_in, t, h, w); grab("conv_in", t, h, w)
        for bi, d in enumerate(self.downs):
            x0 = t
            for r in d["res"]:
                t = self.resblock(r, t, h, w)
            if d["down"] is not None:
                t = self.conv_down_s2d(d["down"], t, h, w) if d.get("s2d") else self.conv_down(d["down"], t, h, w)
                hn, wn = h // 2, w // 2
            else:
                hn, wn = h, w
            if d["avg"] is not None:
                s = self.avgdown(d["avg"], x0, h, w)
                t = ttnn.add(self.tile(t), self.tile(s)); ttnn.deallocate(s)
            else:
                t = ttnn.add(self.tile(t), self.tile(x0))
            h, w = hn, wn
            grab(f"down{bi}", t, h, w)
        for j, e in enumerate(self.mid):
            t = self.attnblock(e, t, h, w) if e.get("attn") else self.resblock(e, t, h, w)
        grab("mid", t, h, w)
        t = self.rms(t, self.norm_out)
        t = self.conv(self.conv_out, t, h, w)
        t = self.conv(self.quant, t, h, w)
        out = ttnn.to_torch(ttnn.get_device_tensors(self.tile(t))[0]).float().reshape(1, h, w, -1)[..., :self.z].permute(0, 3, 1, 2)
        ttnn.deallocate(t)
        return out
