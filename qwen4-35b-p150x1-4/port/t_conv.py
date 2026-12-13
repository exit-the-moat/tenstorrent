"""Isolate layer-0 conv, shift and group expansion on device."""
import sys
sys.path.insert(0, "/w/df2")
import numpy as np
import torch
import ttnn
import safetensors.torch as st

import df2_ref as R
import df2_tt as T

H, BLOCK, GROUPS = 2048, 8, 128


def cmp(name, a, b):
    a = torch.as_tensor(a).float().flatten()
    b = torch.as_tensor(b).float().flatten()
    print("%-14s pcc %.6f maxabs %.4f meanabs %.4f" % (
        name, torch.corrcoef(torch.stack([a, b]))[0, 1].item(),
        (a - b).abs().max().item(), (a - b).abs().mean().item()), flush=True)


def main():
    inp = np.load("/w/df2/df2_inputs.npz")
    embeds = torch.from_numpy(inp["embeds"]).to(torch.bfloat16)
    taps = [torch.from_numpy(inp[f"tap{i}"]).to(torch.bfloat16) for i in range(5)]
    sd = R.load(st.load_file("/models/df2/model.safetensors"))
    p = "layers.0."

    # reference h_pre (layer 0)
    h_ref = R.rmsnorm(embeds, sd[p + "input_layernorm.weight"])          # [8,2048]
    kp, abase = sd[p + "attention_conv.kernel_projection.weight"], sd[p + "attention_conv.base_kernel"]
    proj_ref = R.linear(h_ref, kp).view(BLOCK, 2, 2, GROUPS)
    conv_ref = R.grouped_conv(h_ref, proj_ref[:, 0], abase[0])

    dev = ttnn.open_device(device_id=0)
    try:
        d = T.Draft(dev, "/models/df2/model.safetensors", None)
        lay = d.layers[0]
        h = T.up(dev, embeds.view(1, 1, BLOCK, H))
        h = d.norm(h, lay["in_norm"])
        cmp("h_pre", h_ref, ttnn.to_torch(h).float().reshape(BLOCK, H))

        proj_dev = d.mm(h, lay["akp"])
        proj_tt = ttnn.to_torch(proj_dev).float().reshape(BLOCK, 512)
        cmp("proj", proj_ref.reshape(BLOCK, 512), proj_tt)

        conv_tt = ttnn.to_torch(d.grouped_conv(h, d.side(proj_dev, 0), lay["ab"][0])).float().reshape(BLOCK, H)
        cmp("conv0", conv_ref, conv_tt)

        # shift alone
        sh_ref = torch.zeros_like(h_ref)
        sh_ref[1:] = h_ref[:-1]
        sh_tt = ttnn.to_torch(d.shift_down(h)).float().reshape(BLOCK, H)
        cmp("shift", sh_ref, sh_tt)
        print("  shift tt rows0,1", sh_tt[0, :3].tolist(), sh_tt[1, :3].tolist(),
              "ref rows", sh_ref[0, :3].tolist(), sh_ref[1, :3].tolist(), flush=True)

        # expand alone
        delta = proj_ref[:, 0, :]                         # [8,2,128]
        d0 = torch.from_numpy(delta[:, 0].float().numpy()).to(torch.bfloat16)
        exp_ref = R.expand_groups(d0, None)
        exp_tt = ttnn.to_torch(d.expand(T.up(dev, d0.view(1, 1, BLOCK, GROUPS)))).float().reshape(BLOCK, H)
        cmp("expand", exp_ref, exp_tt)

        # coef = base + delta
        c0_ref = abase[0, 0].float().view(GROUPS, 16) + d0.float().unsqueeze(-1)
        c0_tt_t = ttnn.add(d.expand(T.up(dev, d0.view(1, 1, BLOCK, GROUPS))), lay["ab"][0][0])
        cmp("coef0", c0_ref.reshape(BLOCK, H), ttnn.to_torch(c0_tt_t).float().reshape(BLOCK, H))

        # term by term
        d1 = torch.from_numpy(delta[:, 1].float().numpy()).to(torch.bfloat16)
        proj_side = d.side(proj_dev, 0)
        dd0 = ttnn.slice(proj_side, [0, 0, 0, 0], [1, 1, BLOCK, GROUPS])
        dd1 = ttnn.slice(proj_side, [0, 0, 0, GROUPS], [1, 1, BLOCK, 2 * GROUPS])
        cmp("d0_slice", d0, ttnn.to_torch(dd0).float().reshape(BLOCK, GROUPS))
        cmp("d1_slice", d1, ttnn.to_torch(dd1).float().reshape(BLOCK, GROUPS))
        shift_ref = torch.zeros_like(h_ref)
        shift_ref[1:] = h_ref[:-1]
        t0_ref = (abase[0, 0].float().view(GROUPS, 16) + d0.float().unsqueeze(-1)).reshape(BLOCK, H) * h_ref.float()
        t1_ref = (abase[0, 1].float().view(GROUPS, 16) + d1.float().unsqueeze(-1)).reshape(BLOCK, H) * shift_ref.float()
        c0t = ttnn.add(d.expand(dd0), lay["ab"][0][0])
        c1t = ttnn.add(d.expand(dd1), lay["ab"][0][1])
        cmp("coef1", (abase[0, 1].float().view(GROUPS, 16) + d1.float().unsqueeze(-1)).reshape(BLOCK, H),
            ttnn.to_torch(c1t).float().reshape(BLOCK, H))
        cmp("term0", t0_ref, ttnn.to_torch(ttnn.multiply(c0t, h)).float().reshape(BLOCK, H))
        cmp("term1", t1_ref, ttnn.to_torch(ttnn.multiply(c1t, d.shift_down(h))).float().reshape(BLOCK, H))
        manual = ttnn.add(ttnn.multiply(c0t, h), ttnn.multiply(c1t, d.shift_down(h)))
        cmp("sum", t0_ref + t1_ref, ttnn.to_torch(manual).float().reshape(BLOCK, H))
        g1 = d.grouped_conv(h, proj_side, lay["ab"][0])
        cmp("g_vs_manual", ttnn.to_torch(manual).float(), ttnn.to_torch(g1).float())
        cmp("g_vs_ref", conv_ref, ttnn.to_torch(g1).float().reshape(BLOCK, H))
        c0b = ttnn.add(d.expand(ttnn.slice(proj_side, [0, 0, 0, 0], [1, 1, BLOCK, GROUPS])), lay["ab"][0][0])
        c1b = ttnn.add(d.expand(ttnn.slice(proj_side, [0, 0, 0, GROUPS], [1, 1, BLOCK, 2 * GROUPS])), lay["ab"][0][1])
        g2 = ttnn.add(ttnn.multiply(c0b, h), ttnn.multiply(c1b, d.shift_down(h)))
        cmp("g2_vs_ref", conv_ref, ttnn.to_torch(g2).float().reshape(BLOCK, H))

        # raw v_ctx projection, compared with the head-major transpose fixed
        ctx = torch.from_numpy(inp["tap0"]).to(torch.bfloat16)  # placeholder shape check
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
