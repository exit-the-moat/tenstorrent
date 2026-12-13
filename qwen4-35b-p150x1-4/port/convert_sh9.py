#!/usr/bin/env python3
"""Convert Qwen4-35B-A3B shared_expert weights (layers 0..39) into bsfp4 BsW format (1 expert per layer)
under /mnt/nvme/qwen4-cache/sh9/ (NEVER modifies /out/conv).

Writes per layer L:
  L<L>.sh.gu.codes.npy  shape (1, 32, 64, 512) uint8
  L<L>.sh.gu.scales.npy shape (1, 32, spg_gu)  uint8
  L<L>.sh.dn.codes.npy  shape (1, 64, 16, 512) uint8
  L<L>.sh.dn.scales.npy shape (1, 64, spg_dn)  uint8
  sh9.manifest.json
"""
import os
import sys
import json
import time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import convert_bsfp4 as CB

OUT = os.environ.get("Q4_SH9_DIR", "/out/sh9")
MD = os.environ.get("Q4_FP8", os.environ.get("FLASH_MODEL", "/models/qwen4"))


class DirectSrc:
    def __init__(self, md):
        self.md = md
        self.wm = json.load(open(os.path.join(md, "model.safetensors.index.json")))["weight_map"]
        self.h = {}

    def get(self, name):
        f = self.wm[name]
        if f not in self.h:
            from safetensors import safe_open
            self.h[f] = safe_open(os.path.join(self.md, f), framework="pt")
        return self.h[f].get_tensor(name)


def shared_fp32(s, layer):
    p = f"model.language_model.layers.{layer}.mlp.shared_expert."
    out = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        n = f"{p}{proj}.weight"
        t = s.get(n)
        if n + "_scale_inv" in s.wm:
            t = CB.dequant_fp8(t, s.get(n + "_scale_inv"), out_dtype=torch.float32)
        else:
            t = t.float()
        out[proj] = t
    return out


def main():
    torch.set_num_threads(2)
    c = json.load(open(os.path.join(MD, "config.json")))
    tc = c.get("text_config", c)
    NL, H, I = tc["num_hidden_layers"], tc["hidden_size"], tc["moe_intermediate_size"]
    s = DirectSrc(MD)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    man = dict(layers=NL, H=H, I=I, format="bsfp4 shared expert (slot 256, SWAP=1)", per_layer={})
    total_mis = 0
    rels_gu, rels_dn = [], []
    cos_gu, cos_dn = [], []
    total_bytes = 0

    for L in range(NL):
        W = shared_fp32(s, L)
        assert W["gate_proj"].shape == (I, H), (L, W["gate_proj"].shape)
        assert W["up_proj"].shape == (I, H), (L, W["up_proj"].shape)
        assert W["down_proj"].shape == (H, I), (L, W["down_proj"].shape)
        gu = torch.cat([W["gate_proj"], W["up_proj"]], 0).double().numpy()
        dn = W["down_proj"].double().numpy()
        a = CB.roundtrip(gu)
        b = CB.roundtrip(dn)
        mis = a["nib_mis"] + a["sb_mis"] + b["nib_mis"] + b["sb_mis"]
        assert mis == 0, f"L{L} packed mismatch: {mis}"
        total_mis += mis
        rels_gu.append(a["rel"])
        rels_dn.append(b["rel"])
        cos_gu.append(a["cos"])
        cos_dn.append(b["cos"])

        for grp, r in (("gu", a), ("dn", b)):
            for kind, arr in (("codes", r["codes"][None, ...]), ("scales", r["spage"][None, ...])):
                p = os.path.join(OUT, f"L{L}.sh.{grp}.{kind}.npy")
                total_bytes += CB.write_npy(p, arr)

        man["per_layer"][str(L)] = dict(
            rel_gu=a["rel"], cos_gu=a["cos"],
            rel_dn=b["rel"], cos_dn=b["cos"],
            g_rel_max=max(a["g_rel"], b["g_rel"]),
        )
        if L in (0, 1, 19, 39):
            print(f"[sh9-conv] L{L:2d}: gu rel={a['rel']:.4f} cos={a['cos']:.6f} | dn rel={b['rel']:.4f} cos={b['cos']:.6f}", flush=True)

    man["wall_s"] = time.time() - t0
    man["total_bytes"] = total_bytes
    man["packed_mismatches"] = total_mis
    man["rel_gu_mean"] = float(np.mean(rels_gu))
    man["rel_dn_mean"] = float(np.mean(rels_dn))
    man["cos_gu_mean"] = float(np.mean(cos_gu))
    man["cos_dn_mean"] = float(np.mean(cos_dn))
    mp = os.path.join(OUT, "sh9.manifest.json")
    with open(mp + ".tmp", "w") as f:
        json.dump(man, f, indent=2)
    os.replace(mp + ".tmp", mp)
    print(
        f"[sh9-conv] DONE {NL} layers in {man['wall_s']:.1f}s | {total_bytes/1e6:.1f} MB | mis={total_mis} | "
        f"gu rel={man['rel_gu_mean']:.4f} cos={man['cos_gu_mean']:.6f} | "
        f"dn rel={man['rel_dn_mean']:.4f} cos={man['cos_dn_mean']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
