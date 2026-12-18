# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3-Image denoising loop & PCC/profile runner on 1/2/4 Blackhole p150a cards.

Uses precomputed fixed-timestep AdaLN cache (/opt/h3img/cache/adaln_fixed.pt -> 0.03s lookup)
and exact Euler velocity update: x_next = x_t + (sigma - sigma_next) * v (float32).

Modes:
  --mode loop        full 6-step denoising loop (default)
  --mode prof        profile first H3_PROF_BLOCKS blocks
  --mode pcc-blocks  per-block PCC vs CPU fp32 reference (--ref-dump)
  --mode pcc-step    step-0 full velocity PCC vs CPU fp32 reference (--ref-dump)
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3img_common import StWeights, pcc, relerr  # noqa: E402

import ttnn  # noqa: E402
from models.tt_dit.models.transformers.minimax_h3_image.transformer_h3_image import (  # noqa: E402
    HID, H3ImageTransformer, H3ImgRefiner,
)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class ImgLayout:
    """V = generated image rows; J = [reference image rows | text rows]."""

    def __init__(self, b):
        nc = int(b["num_reference_rows"])
        ii = b["image_indices"]
        self.v_idx = ii[nc:]
        self.j_idx = torch.cat([ii[:nc], b["text_indices"]])
        self.n_ref = nc
        self.pos = b["position_ids"]
        self.tags = b["token_tags"]  # 0=image, 1=text

    def step_keys(self, row_vidx):
        """Return (v_key, j_keys) where key = val_idx * 2 + tag (val_idx in 0..6, tag in 0..1)."""
        keys = row_vidx * 2 + self.tags
        kv = keys[self.v_idx].unique()
        assert kv.numel() == 1, f"V rows have {kv.numel()} AdaLN keys"
        return int(kv), keys[self.j_idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--adaln", default="/mnt/nvme/h3img/cache/adaln_fixed.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="loop")
    ap.add_argument("--ref-dump", default=None)
    ap.add_argument("--blocks", type=int, default=50)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--cache", default="/mnt/nvme/h3img/cache/dit_bf8")
    ap.add_argument("--dit", default="transformer_diffusers")
    a = ap.parse_args()

    b = torch.load(a.bundle)
    A = torch.load(a.adaln)
    lay = ImgLayout(b)
    # folded: [nb, 7, 2, 6, HID] -> reshape to [nb, 14, 6, HID] indexed by (val_idx * 2 + tag)
    folded = A["folded"][: a.blocks].reshape(a.blocks, 14, 6, HID)
    nout_folded = A["nout_folded"]  # [7, 2, HID]

    sp = int(os.environ.get("H3_SP", "1"))
    sp_topo = os.environ.get("H3_SP_TOPOLOGY", "linear")
    if sp > 1:
        fcfg = ttnn.FabricConfig.FABRIC_1D_RING if sp_topo == "ring" else ttnn.FabricConfig.FABRIC_1D
        ttnn.set_fabric_config(fcfg)
    trace_sz = int(os.environ.get("H3_TRACE_MB", "0")) * 1024 * 1024
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, sp), l1_small_size=32768, trace_region_size=trace_sz)
    timing = {"mode": a.mode, "sp": sp, "env": {k: v for k, v in os.environ.items() if k.startswith("H3_")}}
    try:
        t0 = time.time()
        W = StWeights(a.dit)
        model = H3ImageTransformer(dev, W, a.cache, nblocks=a.blocks, log=log)
        timing["load_s"] = time.time() - t0

        # Check if J has a single unique AdaLN row across all steps (true for all T2I!)
        j_single_mod = all(lay.step_keys(b["plan"][s])[1].unique().numel() == 1 for s in range(min(a.steps, len(b["plan"]))))
        jpos = lay.pos[lay.j_idx]
        L = jpos.shape[0]
        model.setup_request({
            "v_pos": lay.pos[lay.v_idx],
            "j_pos": jpos,
            "j_onehot": None if j_single_mod else torch.zeros(L, 32),
            "j_single_mod": j_single_mod,
        })
        log(f"[h3img] layout Nv={lay.v_idx.numel()} L={L} (ref={lay.n_ref}) j_single_mod={j_single_mod}")

        # Text refiner on card (uses cached text_emb from bundle or projects from prompt_embeds)
        t1 = time.time()
        text_emb = b.get("text_emb")
        if text_emb is None:
            cw = W.get("context_embedder.weight")
            cb = W.get("context_embedder.bias")
            text_emb = F.linear(b["prompt_embeds"][0].to(cw.dtype), cw, cb).to(torch.bfloat16)
        text_emb = H3ImgRefiner(model)(text_emb)
        timing["refiner_card_s"] = time.time() - t1
        log(f"[h3img] refiner on card: {text_emb.shape[0]} rows {timing['refiner_card_s']:.2f}s")

        cond_emb = b.get("cond_emb")
        if lay.n_ref > 0 and cond_emb is None:
            pw = W.get("proj_in.weight").float()
            pb = W.get("proj_in.bias").float()
            cond_emb = F.linear(b["latents"][: lay.n_ref].float(), pw, pb).to(torch.bfloat16)
        xj_init_host = torch.cat([cond_emb, text_emb], dim=0) if cond_emb is not None else text_emb
        xj_init_dev = model.upload_j(xj_init_host, dtype=ttnn.bfloat16)

        # Optional preload of all steps' modulation tensors (H3_PRELOAD_MODS=1) -> zero slices inside loop!
        pre_mods = {}
        if model.cfg.preload_mods and a.mode in ("loop", "prof", "pcc-step"):
            t_pm = time.time()
            n_pre = min(a.steps, len(b["plan"])) if a.mode == "loop" else 1
            step_ids = range(n_pre) if a.mode == "loop" else [int(torch.load(a.ref_dump)["step"]) if a.ref_dump else 0]
            for si in step_ids:
                kv, kj = lay.step_keys(b["plan"][si])
                tv_all = folded[:, kv]
                if j_single_mod:
                    tj_all = folded[:, int(kj.unique()[0])]
                else:
                    uk, inv = torch.unique(kj, sorted=True, return_inverse=True)
                    tj_all = folded[:, uk]
                    oh = torch.zeros(L, 32, dtype=torch.float32)
                    oh[torch.arange(L), inv] = 1.0
                    if model.j_onehot is not None:
                        model.free([model.j_onehot])
                    model.j_onehot = model.upload_j(oh, dtype=ttnn.bfloat16)
                pre_mods[si] = model.preload_step_mods(tv_all, tj_all)
            timing["preload_mods_s"] = round(time.time() - t_pm, 3)

        def run_step(step_idx, lat_v, k0=0, k1=a.blocks, xv_in=None, xj_in=None, ret_hidden=False):
            use_pre = step_idx in pre_mods
            if not use_pre:
                kv, kj = lay.step_keys(b["plan"][step_idx])
                tv_all = folded[:, kv]
                if j_single_mod:
                    tj_all = folded[:, int(kj.unique()[0])]
                else:
                    uk, inv = torch.unique(kj, sorted=True, return_inverse=True)
                    tj_all = folded[:, uk]
                    oh = torch.zeros(L, 32, dtype=torch.float32)
                    oh[torch.arange(L), inv] = 1.0
                    model.free([model.j_onehot])
                    model.j_onehot = model.upload_j(oh, dtype=ttnn.bfloat16)
                model.upload_step_mods(tv_all, tj_all)

            xv = xv_in if xv_in is not None else model.proj_in_v(lat_v)
            xj = xj_in if xj_in is not None else ttnn.clone(xj_init_dev)
            hv_pre, hj_pre = None, None
            for k in range(k0, k1):
                if use_pre:
                    mv_all, mj_src = pre_mods[step_idx]
                    mv = mv_all[k]
                    mj = mj_src[k] if j_single_mod else model.block_mods_edit_from_tj(mj_src, k)
                    mv_next = mv_all[k + 1] if (k + 1 < k1) else None
                    mj_next = (mj_src[k + 1] if (j_single_mod and k + 1 < k1) else None)
                else:
                    mv, mj = model.block_mods(k)
                    mv_next, mj_next = None, None
                if model.cfg.fuse_ffn_rms:
                    xv, xj, hv_pre, hj_pre = model.block(
                        k, xv, xj, mv, mj, hv_pre=hv_pre, hj_pre=hj_pre, mv_next=mv_next, mj_next=mj_next
                    )
                else:
                    xv, xj = model.block(k, xv, xj, mv, mj)
                if not use_pre:
                    model.free(mv + mj)
                elif not j_single_mod:
                    model.free(mj)
            if not use_pre:
                model.free_step_mods()
            if ret_hidden:
                return xv, xj
            ttnn.deallocate(xj)
            v_tidx = int(b["plan"][step_idx][lay.v_idx[0]])
            vv = model.head(xv, step_idx, nout_folded[v_tidx])
            ttnn.deallocate(xv)
            return vv

        if a.mode == "prof":
            nb = int(os.environ.get("H3_PROF_BLOCKS", "4"))
            lat = b["latents"].float()
            for rep in range(2):
                model.prof = {}
                ttnn.synchronize_device(dev)
                t1 = time.time()
                xv, xj = run_step(0, lat[lay.n_ref :], 0, nb, ret_hidden=True)
                ttnn.synchronize_device(dev)
                dt = time.time() - t1
                model.free([xv, xj])
                per = {k: round(v / nb, 4) for k, v in sorted(model.prof.items(), key=lambda x: -x[1])}
                log("PROF", json.dumps(dict(rep=rep, blocks=nb, wall_s=round(dt, 3), per_block_s=per,
                                            sum_per_block=round(sum(per.values()), 4))))
            timing["prof"] = per
        elif a.mode == "pcc-blocks":
            R = torch.load(a.ref_dump)
            res = []
            for k in sorted(int(x[2:]) for x in R if x.startswith("in")):
                if k >= a.blocks:
                    continue
                h = R[f"in{k}"][0]
                hv_pt = h[lay.v_idx]
                if model.sp > 1 and model.Nv_total_pad > hv_pt.shape[0]:
                    hp = torch.zeros(model.Nv_total_pad, HID, dtype=hv_pt.dtype)
                    hp[: hv_pt.shape[0]] = hv_pt
                    hv_pt = hp
                xv = model._from_torch_shard_v(hv_pt.view(1, 1, -1, HID), dtype=ttnn.bfloat16)
                xj = model.upload_j(h[lay.j_idx], dtype=ttnn.bfloat16)
                t1 = time.time()
                ov, oj = run_step(R["step"], None, k, k + 1, xv, xj, ret_hidden=True)
                dt = time.time() - t1
                tv = model._to_torch_shard_v(ov).reshape(-1, HID)[: lay.v_idx.numel()].float()
                tj = model.to_torch_j(oj).reshape(-1, HID)[:L].float()
                ref = R[f"out{k}"][0].float()
                r = dict(block=k, pcc_v=round(pcc(tv, ref[lay.v_idx]), 6), pcc_j=round(pcc(tj, ref[lay.j_idx]), 6),
                         rel_v=round(relerr(tv, ref[lay.v_idx]), 5), rel_j=round(relerr(tj, ref[lay.j_idx]), 5), s=round(dt, 3))
                log("PCC_BLOCK", json.dumps(r))
                res.append(r)
                model.free([ov, oj])
            timing["pcc_blocks"] = res
        elif a.mode == "pcc-step":
            R = torch.load(a.ref_dump)
            i = int(R["step"])
            lat = R.get("latents", b["latents"])
            t1 = time.time()
            vv = run_step(i, lat[lay.n_ref :])
            timing["step_s"] = time.time() - t1
            rv = R["v"][lay.n_ref :]
            r = dict(step=i, pcc_v=round(pcc(vv, rv), 6), rel_v=round(relerr(vv, rv), 5), s=round(timing["step_s"], 3))
            log("PCC_STEP", json.dumps(r))
            timing["pcc_step"] = r
            torch.save({"v": vv}, a.out)
        else:
            lat = b["latents"].clone().float()
            sigmas = b["sigmas"].float()
            nsteps = min(a.steps, len(b["plan"]))
            per = []
            tl = time.time()
            for i in range(nsteps):
                t1 = time.time()
                vv = run_step(i, lat[lay.n_ref :])
                t2 = time.time()
                # Exact MiniMax-H3-Image Euler velocity update (scheduling_minimax_h3.py euler_update_form="velocity")
                ds = sigmas[i] - sigmas[i + 1]
                lat[lay.n_ref :] = lat[lay.n_ref :] + ds * vv.float()
                per.append(round(t2 - t1, 3))
                log(f"STEP {i + 1}/{nsteps} {t2 - t1:.3f}s")
            timing["steps_s"] = per
            timing["loop_s"] = round(time.time() - tl, 3)
            torch.save({"latents": lat, "steps_done": nsteps}, a.out)

        ttnn.deallocate(xj_init_dev)
        timing["total_s"] = round(time.time() - t0, 3)
        json.dump(timing, open(a.out + ".timing.json", "w"), indent=1)
        log("RUN_DONE", json.dumps({k: v for k, v in timing.items() if k.endswith("_s")}))
    finally:
        ttnn.close_mesh_device(dev)
        if sp > 1:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
