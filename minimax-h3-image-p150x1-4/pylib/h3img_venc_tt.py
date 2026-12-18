"""MiniMax H3 video-VAE ENCODER for single-frame references on one p150a (device 2).

For one frame the causal 3D CNN is a plain 2D CNN: the causal temporal pad puts 2 zero frames in front, so only the
last temporal slice of every 3x3x3 kernel touches the frame (also for the temporally strided downsamplers), and the
per-frame GroupNorm is a 2D GroupNorm. Spatial padding is REFLECT (built on the card from row/column slices);
the stride-2 downsamplers pad bottom/right by 1 (reflect) and use an exact space-to-depth + 2x2 stride-1 conv
(img21's Qwen-Image VAE trick). GroupNorm: per-group mean/var via matmuls (column sums, group indicator).
Conv weights are prepared per input shape (img21: reusing prepared weights across shapes gave PCC 0.40).

The host keeps diffusers' spatial tiling + stitching (256-px tiles) and quant_conv; this script encodes a batch of
equal-size tiles. Request: {"tiles": [N, 3, H, W] fp32}; response: {"out": [N, 48, H/16, W/16] fp32}.
Usage: python h3_venc_tt.py req.pt resp.pt
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3img_common import StWeights  # noqa: E402

import ttnn  # noqa: E402

EPS = 1e-6
G = 32
CH = (128, 256, 256, 512, 512, 1024)
SD = (2, 2, 2, 2, 1, 1)
TD = (1, 2, 2, 1, 1, 1)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _pc(c):
    return -(-c // 32) * 32


class VencTT:
    def __init__(self, dev):
        self.dev = dev
        W = StWeights("vae_diffusers")
        self.W = W
        arch = dev.arch()
        self.cc = ttnn.init_device_compute_kernel_config(arch, math_fidelity=ttnn.MathFidelity.HiFi4,
                                                         math_approx_mode=False, fp32_dest_acc_en=True,
                                                         packer_l1_acc=False)
        self.convcc = ttnn.init_device_compute_kernel_config(arch, math_fidelity=ttnn.MathFidelity.HiFi4,
                                                             math_approx_mode=False, fp32_dest_acc_en=True,
                                                             packer_l1_acc=False)
        g = lambda k: W.get("encoder." + k).float()  # noqa: E731
        self.conv_in = self._conv(g("conv_in.weight"), g("conv_in.bias"))
        self.blocks = []
        cin = CH[0]
        for i, co in enumerate(CH):
            res = []
            for j in range(2):
                p = f"down_blocks.{i}.resnets.{j}."
                ci = cin if j == 0 else co
                r = dict(n1=self._gn(g(p + "norm1.weight"), g(p + "norm1.bias"), ci),
                         c1=self._conv(g(p + "conv1.weight"), g(p + "conv1.bias")),
                         n2=self._gn(g(p + "norm2.weight"), g(p + "norm2.bias"), co),
                         c2=self._conv(g(p + "conv2.weight"), g(p + "conv2.bias")),
                         sc=None)
                if ci != co:
                    r["sc"] = self._conv(g(p + "conv_shortcut.weight"), g(p + "conv_shortcut.bias"))
                res.append(r)
            down = None
            if SD[i] * TD[i] > 1:
                p = f"down_blocks.{i}.downsamplers.0.conv."
                down = dict(s2=SD[i] == 2)
                w, b = g(p + "weight"), g(p + "bias")
                down["conv"] = self._s2d(w, b) if SD[i] == 2 else self._conv(w, b)
            self.blocks.append(dict(res=res, down=down))
            cin = co
        self.norm_out = self._gn(g("norm_out.weight"), g("norm_out.bias"), CH[-1])
        self.conv_out = self._conv(g("conv_out.weight"), g("conv_out.bias"))

    # ---- weights ----
    def _conv(self, w5, b):
        """3D causal conv weight [O, C, kt, kh, kw] -> 2D weight = last temporal slice."""
        w = w5[:, :, -1]
        O, C, kh, kw = w.shape
        Cp = _pc(C)
        if Cp != C:
            w2 = torch.zeros(O, Cp, kh, kw)
            w2[:, :C] = w
            w = w2
        return dict(w=ttnn.from_torch(w.to(torch.bfloat16), dtype=ttnn.bfloat16),
                    b=ttnn.from_torch(b.reshape(1, 1, 1, -1).to(torch.bfloat16), dtype=ttnn.bfloat16),
                    O=O, C=Cp, k=kh, prep={})

    def _s2d(self, w5, b):
        """reflect pad (0,1,0,1) + 3x3 stride-2 conv == 2x2 stride-1 conv on the space-to-depth input."""
        W = w5[:, :, -1]
        O, C = W.shape[:2]
        W2 = torch.zeros(O, 4 * C, 2, 2)
        for dI in range(2):
            for dJ in range(2):
                for a in range(2):
                    for bb in range(2):
                        di, dj = 2 * dI + a, 2 * dJ + bb
                        if di <= 2 and dj <= 2:
                            W2[:, (a * 2 + bb) * C:(a * 2 + bb + 1) * C, dI, dJ] = W[:, :, di, dj]
        return dict(w=ttnn.from_torch(W2.to(torch.bfloat16), dtype=ttnn.bfloat16),
                    b=ttnn.from_torch(b.reshape(1, 1, 1, -1).to(torch.bfloat16), dtype=ttnn.bfloat16),
                    O=O, C=4 * C, k=2, prep={}, base_C=C)

    def _gn(self, gamma, beta, C):
        Gm = torch.zeros(C, G)
        Gm[torch.arange(C), torch.arange(C) // (C // G)] = 1.0
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.dev)  # noqa
        return dict(C=C, Gm=up(Gm), GmT=up(Gm.T.contiguous()), gamma=up(gamma.reshape(1, -1)),
                    beta=up(beta.reshape(1, -1)), ones={})

    # ---- ops (activations: [1, 1, H*W, C] NHWC-flattened) ----
    def gn_silu(self, x, n, hw):
        """GroupNorm (32 groups, per frame) + SiLU, statistics in fp32."""
        C = n["C"]
        if hw not in n["ones"]:
            n["ones"][hw] = ttnn.from_torch(torch.ones(1, 1, 1, hw) / (hw * (C // G)), dtype=ttnn.float32,
                                            layout=ttnn.TILE_LAYOUT, device=self.dev)
        ones = n["ones"][hw]
        xt = ttnn.to_layout(x, ttnn.TILE_LAYOUT) if x.layout != ttnn.TILE_LAYOUT else x
        xf = ttnn.typecast(xt, ttnn.float32)
        s1 = ttnn.matmul(ones, xf, compute_kernel_config=self.cc)           # [1, C] (sum / count)
        sq = ttnn.multiply(xf, xf)
        s2 = ttnn.matmul(ones, sq, compute_kernel_config=self.cc)
        ttnn.deallocate(sq)
        mg = ttnn.matmul(s1, n["Gm"], compute_kernel_config=self.cc)        # [1, G] group mean
        eg = ttnn.matmul(s2, n["Gm"], compute_kernel_config=self.cc)        # [1, G] group E[x^2]
        vg = ttnn.subtract(eg, ttnn.multiply(mg, mg))
        rg = ttnn.rsqrt(ttnn.add(vg, EPS))
        mc = ttnn.matmul(mg, n["GmT"], compute_kernel_config=self.cc)       # [1, C]
        rc = ttnn.matmul(rg, n["GmT"], compute_kernel_config=self.cc)
        a = ttnn.multiply(rc, n["gamma"])                                   # scale per channel
        bsh = ttnn.subtract(n["beta"], ttnn.multiply(mc, a))                # shift per channel
        y = ttnn.add(ttnn.multiply(xf, a), bsh)
        for t in (s1, s2, mg, eg, vg, rg, mc, rc, a, bsh, xf):
            ttnn.deallocate(t)
        y = ttnn.silu(y)
        yb = ttnn.typecast(y, ttnn.bfloat16)
        ttnn.deallocate(y)
        return yb

    def reflect_pad(self, x, h, w, c, top, bottom, left, right):
        """x [1,1,h*w,c] -> row-major [1, h+top+bottom, w+left+right, c] with reflect padding (pads <= 1)."""
        y = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT) if x.layout != ttnn.ROW_MAJOR_LAYOUT else x
        y = ttnn.reshape(y, (1, h, w, c))
        parts = []
        if top:
            parts.append(ttnn.slice(y, [0, 1, 0, 0], [1, 2, w, c]))
        parts.append(y)
        if bottom:
            parts.append(ttnn.slice(y, [0, h - 2, 0, 0], [1, h - 1, w, c]))
        if len(parts) > 1:
            y = ttnn.concat(parts, dim=1)
        hp = h + top + bottom
        parts = []
        if left:
            parts.append(ttnn.slice(y, [0, 0, 1, 0], [1, hp, 2, c]))
        parts.append(y)
        if right:
            parts.append(ttnn.slice(y, [0, 0, w - 2, 0], [1, hp, w - 1, c]))
        if len(parts) > 1:
            y = ttnn.concat(parts, dim=2)
        return y

    def conv2d(self, m, xin_rm, hin, win, ho, wo):
        """valid conv (no padding) of m on row-major [1, hin, win, C] -> [1, 1, ho*wo, O]."""
        x = ttnn.reshape(xin_rm, (1, 1, hin * win, m["C"]))
        key = (hin, win)
        pw, pb = m["prep"].get(key, (None, None))
        cfg = ttnn.Conv2dConfig(act_block_h_override=32, enable_act_double_buffer=False,
                                enable_weights_double_buffer=False)
        y, (h2, w2), (pw, pb) = ttnn.conv2d(
            input_tensor=x, weight_tensor=pw or m["w"], bias_tensor=pb or m["b"], in_channels=m["C"],
            out_channels=m["O"], device=self.dev, kernel_size=(m["k"], m["k"]), stride=(1, 1), padding=(0, 0),
            batch_size=1, input_height=hin, input_width=win, conv_config=cfg, compute_config=self.convcc,
            return_output_dim=True, return_weights_and_bias=True)
        m["prep"][key] = (pw, pb)
        assert (h2, w2) == (ho, wo), (h2, w2, ho, wo)
        return ttnn.reshape(y, (1, 1, ho * wo, m["O"]))

    def conv3(self, m, x, h, w, c):
        """3x3, reflect pad 1, stride 1."""
        if c != m["C"]:  # channel pad (conv_in: 3 -> 32)
            xr = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT) if x.layout != ttnn.ROW_MAJOR_LAYOUT else x
            x = ttnn.pad(ttnn.reshape(xr, (1, 1, h * w, c)), [(0, 0), (0, 0), (0, 0), (0, m["C"] - c)], value=0.0)
            c = m["C"]
        if m["k"] == 1:
            xr = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT) if x.layout != ttnn.ROW_MAJOR_LAYOUT else x
            return self.conv2d(m, ttnn.reshape(xr, (1, h, w, c)), h, w, h, w)
        xp = self.reflect_pad(x, h, w, c, 1, 1, 1, 1)
        return self.conv2d(m, xp, h + 2, w + 2, h, w)

    def down_s2d(self, m, x, h, w):
        C = m["base_C"]
        xp = self.reflect_pad(x, h, w, C, 0, 1, 0, 1)                   # [1, h+1, w+1, C]
        # space-to-depth with one extra zero block at the bottom/right (exact for the 2x2 stride-1 form)
        xp = ttnn.pad(xp, [(0, 0), (0, 1), (0, 1), (0, 0)], value=0.0)  # [1, h+2, w+2, C]
        H2, W2 = (h + 2) // 2, (w + 2) // 2
        y = ttnn.reshape(xp, (H2, 2, W2, 2 * C))
        y = ttnn.permute(y, (0, 2, 1, 3))
        y = ttnn.reshape(y, (1, H2, W2, 4 * C))
        return self.conv2d(m, y, H2, W2, h // 2, w // 2)

    def add(self, a, b):
        at = ttnn.to_layout(a, ttnn.TILE_LAYOUT) if a.layout != ttnn.TILE_LAYOUT else a
        bt = ttnn.to_layout(b, ttnn.TILE_LAYOUT) if b.layout != ttnn.TILE_LAYOUT else b
        return ttnn.add(at, bt)

    def resblock(self, r, x, h, w, ci):
        hh = self.gn_silu(x, r["n1"], h * w)
        hh = self.conv3(r["c1"], hh, h, w, ci)
        co = r["c1"]["O"]
        hh = self.gn_silu(hh, r["n2"], h * w)
        hh = self.conv3(r["c2"], hh, h, w, co)
        res = x if r["sc"] is None else self.conv3(r["sc"], x, h, w, ci)
        return self.add(res, hh), co

    def encode(self, img):
        """img [3, H, W] fp32 -> [48, H/16, W/16] fp32."""
        C0, h, w = img.shape
        x = ttnn.from_torch(img.permute(1, 2, 0).reshape(1, 1, h * w, C0).contiguous().to(torch.bfloat16),
                            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
        x = self.conv3(self.conv_in, x, h, w, C0)
        c = CH[0]
        for blk in self.blocks:
            for r in blk["res"]:
                x, c = self.resblock(r, x, h, w, c)
            d = blk["down"]
            if d is not None:
                if d["s2"]:
                    x = self.down_s2d(d["conv"], x, h, w)
                    h, w = h // 2, w // 2
                else:  # temporal-only stride on one frame = plain 3x3 conv
                    x = self.conv3(d["conv"], x, h, w, c)
        x = self.gn_silu(x, self.norm_out, h * w)
        x = self.conv3(self.conv_out, x, h, w, c)
        xt = ttnn.to_layout(x, ttnn.TILE_LAYOUT) if x.layout != ttnn.TILE_LAYOUT else x
        out = ttnn.to_torch(xt).float().reshape(h, w, -1)[..., :48].permute(2, 0, 1).contiguous()
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("req")
    ap.add_argument("resp")
    a = ap.parse_args()
    R = torch.load(a.req)
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=65536)
    try:
        t0 = time.time()
        enc = VencTT(dev)
        tl = time.time() - t0
        outs = []
        t1 = time.time()
        for i in range(R["tiles"].shape[0]):
            outs.append(enc.encode(R["tiles"][i].float()))
        tr = time.time() - t1
        torch.save({"out": torch.stack(outs), "load_s": tl, "run_s": tr}, a.resp)
        log("VENC_DONE", json.dumps(dict(tiles=len(outs), shape=list(R["tiles"].shape), load_s=round(tl, 1),
                                         run_s=round(tr, 2))))
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
