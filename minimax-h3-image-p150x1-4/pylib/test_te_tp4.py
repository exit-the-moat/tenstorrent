# SPDX-License-Identifier: Apache-2.0
"""Test & PCC-gate 4-card TP=4 Qwen3-VL-32B Text Encoder (h3img_te_tp4.py) vs 1-card reference."""
import json
import os
import sys
import time
import torch
from transformers import AutoTokenizer, Qwen3VLConfig, Qwen3VLTextModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3img_common import H3IMG_DIR, H3_TE_DIR, StWeights, pcc, relerr  # noqa: E402
from h3img_te_tp4 import TeTP4  # noqa: E402
import ttnn  # noqa: E402
from models.tt_dit.parallel.manager import CCLManager  # noqa: E402


def build_te_inputs(prompt_file):
    tok = AutoTokenizer.from_pretrained(os.path.join(H3IMG_DIR, "tokenizer"))
    prompt = open(prompt_file, encoding="utf-8").read().strip()
    ids = torch.tensor(tok(prompt, add_special_tokens=False)["input_ids"][:4096], dtype=torch.long)
    W = StWeights("", root=H3_TE_DIR)
    emb_w = W.get("model.language_model.embed_tokens.weight")
    h = emb_w[ids].float()
    cfg = Qwen3VLConfig.from_pretrained(H3_TE_DIR).text_config
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding
    rot = Qwen3VLTextRotaryEmbedding(config=cfg)
    L = ids.shape[0]
    pos = torch.arange(L, dtype=torch.long).view(1, 1, L).expand(3, 1, L)
    cos, sin = rot(h.unsqueeze(0), pos)
    return h, cos[0], sin[0], L


def main():
    prompt_file = os.path.join(H3IMG_DIR, "examples", "revised_prompt.t2i.txt")
    bundle = torch.load("/opt/h3img/work/b_t2i_4736x3552.pt")
    ref_pe = bundle["prompt_embeds"][0].float()
    h, cos, sin, L = build_te_inputs(prompt_file)
    print(f"[test_te_tp4] prompt tokens L={L}, ref shape={tuple(ref_pe.shape)}", flush=True)

    sp = int(os.environ.get("H3_SP", "4"))
    sp_topo = os.environ.get("H3_SP_TOPOLOGY", "linear")
    sp_links = int(os.environ.get("H3_SP_LINKS", "2"))
    if sp > 1:
        fcfg = ttnn.FabricConfig.FABRIC_1D_RING if sp_topo == "ring" else ttnn.FabricConfig.FABRIC_1D
        ttnn.set_fabric_config(fcfg)
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, sp), l1_small_size=32768)
    try:
        topo = ttnn.Topology.Ring if sp_topo == "ring" else ttnn.Topology.Linear
        ccl = CCLManager(dev, num_links=sp_links, topology=topo) if sp > 1 else None
        te = TeTP4(dev, ccl, cache_dir=f"/mnt/nvme/h3img/cache/te_tp{sp}")
        print(f"[test_te_tp4] loaded TP={sp} in {te.load_s:.2f}s", flush=True)
        # Warmup + timed runs
        times = []
        out = None
        for r in range(3):
            t0 = time.time()
            out = te.run(h, cos, sin)
            dt = time.time() - t0
            times.append(round(dt, 3))
            print(f"[test_te_tp4] run {r}: {dt:.3f}s", flush=True)
        # Compare against ref_pe (note: b_t2i_4736x3552 prompt_embeds has assistant/system slice? check length!)
        if out.shape[0] == ref_pe.shape[0]:
            p = pcc(out, ref_pe)
            re = relerr(out, ref_pe)
        else:
            # Align tail (prompt_embeds in bundle strips prefix tokens!)
            n = ref_pe.shape[0]
            p = pcc(out[-n:], ref_pe)
            re = relerr(out[-n:], ref_pe)
        res = dict(tp=sp, load_s=round(te.load_s, 2), L=L, ref_L=int(ref_pe.shape[0]),
                   times_s=times, warm_s=min(times[1:]), pcc=round(p, 6), rel=round(re, 5))
        print("TE_TP4_RESULT", json.dumps(res), flush=True)
    finally:
        ttnn.close_mesh_device(dev)
        if sp > 1:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
