"""MiniMax H3 denoising loop on 1/2/4 Blackhole p150a cards (TT serving image + ep6/h3 + lin-sp2 overlay).

Inputs: bundle.pt (h3_prep.py) and tables.pt (h3_tables.py). Output: latents.pt (final video + audio rows) and
timing.json. Modes:
  --mode loop            full loop (default)
  --mode prof            profile first H3_PROF_BLOCKS blocks
  --mode pcc-blocks      per-block PCC against a CPU dump (--ref-dump, from h3_refdump.py)
  --mode pcc-step        one step vs the CPU reference velocity (--ref-dump)

Multi-card Sequence Parallelism (opt-in, default H3_SP=1):
  H3_SP=2                1x2 mesh (Cards 0+3, mgd_1x2_2cable.textproto, 4 links, FABRIC_1D)
  H3_SP=4                1x4 ring (Cards 0,3,1,2, mgd_1x4_ring_relaxed.textproto, 2 links, FABRIC_1D_RING)
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3_common import StWeights, pcc, relerr  # noqa: E402

import ttnn  # noqa: E402
from models.tt_dit.models.transformers.minimax_h3.transformer_h3 import HID, H3Transformer  # noqa: E402

MOD = 3  # modality count


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Layout:
    """Row bookkeeping: V = generated video rows; J = [audio | condition video | text] rows."""

    def __init__(self, b):
        nc = b["num_condition_video_rows"]
        vi = b["video_indices"]
        self.v_idx = vi[nc:]
        self.j_idx = torch.cat([b["audio_indices"], vi[:nc], b["text_indices"]])
        self.n_audio = b["audio_indices"].numel()
        self.n_cond = nc
        self.pos = b["position_ids"]
        self.tags = b["token_tags"]

    def adaln_rows(self, row_tidx, smap):
        vals_idx = smap[row_tidx]
        rows = vals_idx * MOD + self.tags
        rv = rows[self.v_idx].unique()
        assert rv.numel() == 1, f"V rows with {rv.numel()} AdaLN rows"
        return int(rv), rows[self.j_idx]


def fold(tab, n1, n2):
    """tab [6, D] (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) -> [6, D] (A1,B1,G1,A2,B2,G2)."""
    t = tab.float()
    return torch.stack([n1 * (1 + t[1]), t[0], t[2], n2 * (1 + t[4]), t[3], t[5]])


def fold_all(tab, N1, N2):
    """tab [nb, R, 6, D] -> [nb, R, 6, D] folded (A1,B1,G1,A2,B2,G2); N1/N2 [nb, D]."""
    t = tab.float()
    n1, n2 = N1[:, None], N2[:, None]
    return torch.stack([n1 * (1 + t[:, :, 1]), t[:, :, 0], t[:, :, 2], n2 * (1 + t[:, :, 4]), t[:, :, 3], t[:, :, 5]], 2)


STEP_MODS = os.environ.get("H3_STEP_MODS", "1") == "1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="loop")
    ap.add_argument("--ref-dump", default=None)
    ap.add_argument("--blocks", type=int, default=50)
    ap.add_argument("--steps", type=int, default=None, help="stop after N model evaluations")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--dit", default=None, help="transformer subfolder (default: transformer_ref for ref2va bundles)")
    a = ap.parse_args()
    b = torch.load(a.bundle)
    T = torch.load(a.tables)
    lay = Layout(b)

    sp = int(os.environ.get("H3_SP", "1"))
    sp_topo = os.environ.get("H3_SP_TOPOLOGY", "ring" if sp == 4 else "linear")
    if sp > 1:
        fcfg = ttnn.FabricConfig.FABRIC_1D_RING if sp_topo == "ring" else ttnn.FabricConfig.FABRIC_1D
        ttnn.set_fabric_config(fcfg)
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, sp), l1_small_size=32768, trace_region_size=0)
    timing = {"mode": a.mode, "sp": sp, "env": {k: v for k, v in os.environ.items() if k.startswith("H3_")}}
    try:
        t0 = time.time()
        dit = a.dit or ("transformer_ref" if b.get("workflow") == "ref2va" else "transformer")
        cache = a.cache or ("/mnt/nvme/h3/cache/dit_ref" if dit == "transformer_ref" else "/mnt/nvme/h3/cache/dit")
        timing["dit"] = dit
        W = StWeights(dit)
        model = H3Transformer(dev, W, cache, nblocks=a.blocks, log=log)
        timing["load_s"] = time.time() - t0
        jpos = lay.pos[lay.j_idx]
        L = jpos.shape[0]
        model.setup_request({"v_pos": lay.pos[lay.v_idx], "j_pos": jpos, "j_onehot": torch.zeros(L, 32)})
        text_emb, cond_emb = T["text_emb"], T["cond_emb"]
        if T.get("refiner_on_card"):
            from models.tt_dit.models.transformers.minimax_h3.transformer_h3 import H3Refiner
            t1 = time.time()
            text_emb = H3Refiner(model)(text_emb)
            timing["refiner_card_s"] = time.time() - t1
            log(f"[h3] token refiner on card: {text_emb.shape[0]} rows {timing['refiner_card_s']:.1f}s")
        n1n2 = model.host
        N1 = torch.stack([n1n2[k][0] for k in range(a.blocks)])
        N2 = torch.stack([n1n2[k][1] for k in range(a.blocks)])

        def j_hidden(audio_rows):
            ae = (audio_rows.float() @ T["apin_w"].T + T["apin_b"]).to(torch.bfloat16)
            parts = [ae] + ([cond_emb] if cond_emb is not None else []) + [text_emb]
            return torch.cat(parts, 0)

        def run_step(i, lat_v, aud, block_lo=0, block_hi=None, xv=None, xj=None, ret_hidden=False):
            ts, tidx = b["plan"][i]
            rv, rj = lay.adaln_rows(tidx, T["step_map"][i])
            uj, inv = torch.unique(rj, return_inverse=True)
            assert uj.numel() <= 32
            oh = torch.zeros(L, 32)
            oh[torch.arange(L), inv] = 1.0
            ttnn.deallocate(model.j_onehot)
            model.j_onehot = model.upload_j(oh, dtype=ttnn.bfloat16)
            if xv is None:
                xv = model.proj_in_v(lat_v)
                xj = model.upload_j(j_hidden(aud), dtype=ttnn.bfloat16)
            hi = block_hi if block_hi is not None else a.blocks
            if STEP_MODS:
                model._t()
                ad = T["adaln"][: a.blocks]
                rows = torch.cat([torch.tensor([rv]), uj])
                f = fold_all(ad[:, rows], N1, N2)  # [nb, 1+K, 6, D]
                model.upload_step_mods(f[:, 0], f[:, 1:])
                model._t("mods_upload")
                for k in range(block_lo, hi):
                    mv, mj = model.block_mods(k)
                    model._t("mods_slice")
                    xv, xj = model.block(k, xv, xj, mv, mj)
                    model.free(mv + mj)
                model.free_step_mods()
            for k in (range(block_lo, hi) if not STEP_MODS else []):
                tab = T["adaln"][k]
                n1, n2 = n1n2[k]
                tv = fold(tab[rv], n1, n2)
                tj = torch.stack([fold(tab[int(r)], n1, n2) for r in uj])
                model._t()
                mv, mj = model.upload_mods(tv, tj)
                model._t("mods_upload")
                xv, xj = model.block(k, xv, xj, mv, mj)
                model.free(mv + mj)
            if ret_hidden:
                return xv, xj
            vals_idx = T["step_map"][i][tidx]
            tv_v = int(vals_idx[lay.v_idx].unique())
            tv_a = int(vals_idx[b["audio_indices"]].unique())
            nw = model.norm_out_w
            mod_v = torch.stack([nw * (1 + T["nout_scale"][tv_v]), T["nout_shift"][tv_v]])
            mod_a = torch.stack([nw * (1 + T["nout_scale"][tv_a]), T["nout_shift"][tv_a]])
            vv, va = model.head(xv, xj, lay.n_audio, mod_v, mod_a)
            model.free([xv, xj])
            return vv, va

        if a.mode == "prof":
            nb = int(os.environ.get("H3_PROF_BLOCKS", "4"))
            lat = b["latents"].float()
            for rep in range(2):
                model.prof = {}
                ttnn.synchronize_device(dev)
                t1 = time.time()
                xv, xj = run_step(1, lat[b["num_condition_video_rows"]:], b["audio_latents"].float(), 0, nb,
                                  ret_hidden=True)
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
                ov, oj = run_step(R["step"], None, None, k, k + 1, xv, xj, ret_hidden=True)
                dt = time.time() - t1
                tv = model._to_torch_shard_v(ov).reshape(-1, HID)[: lay.v_idx.numel()].float()
                tj = model.to_torch_j(oj).reshape(-1, HID)[:L].float()
                ref = R[f"out{k}"][0].float()
                r = dict(block=k, pcc_v=pcc(tv, ref[lay.v_idx]), pcc_j=pcc(tj, ref[lay.j_idx]),
                         rel_v=relerr(tv, ref[lay.v_idx]), rel_j=relerr(tj, ref[lay.j_idx]),
                         pcc_inout=pcc(h, ref), s=dt)
                log("PCC_BLOCK", json.dumps(r))
                res.append(r)
                model.free([ov, oj])
            timing["pcc_blocks"] = res
        elif a.mode == "pcc-step":
            R = torch.load(a.ref_dump)
            i = R["step"]
            lat = R.get("latents", b["latents"])
            aud = R.get("audio_latents", b["audio_latents"])
            t1 = time.time()
            vv, va = run_step(i, lat[b["num_condition_video_rows"]:], aud)
            timing["step_s"] = time.time() - t1
            rv_, ra_ = R["v"], R["a"]
            nc = b["num_condition_video_rows"]
            r = dict(step=i, pcc_v=pcc(vv, rv_[nc:]), pcc_a=pcc(va, ra_), rel_v=relerr(vv, rv_[nc:]),
                     rel_a=relerr(va, ra_), s=timing["step_s"])
            log("PCC_STEP", json.dumps(r))
            timing["pcc_step"] = r
            torch.save({"v": vv, "a": va}, a.out)
        else:
            nc = b["num_condition_video_rows"]
            lat = b["latents"].clone().float()
            aud = b["audio_latents"].clone().float()
            vs, asg = b["video_sigmas"], b["audio_sigmas"]
            nsteps = len(b["plan"]) if a.steps is None else min(a.steps, len(b["plan"]))
            per = []
            tl = time.time()
            for i in range(nsteps):
                t1 = time.time()
                vv, va = run_step(i, lat[nc:], aud)
                t2 = time.time()
                s, sn = float(vs[i]), float(vs[i + 1])
                x = lat[nc:]
                lat[nc:] = (sn / s) * x + (1 - sn / s) * (x + s * vv)
                s, sn = float(asg[i]), float(asg[i + 1])
                aud = (sn / s) * aud + (1 - sn / s) * (aud + s * va)
                per.append(t2 - t1)
                log(f"STEP {i + 1}/{nsteps} {t2 - t1:.2f}s")
            timing["steps_s"] = per
            timing["loop_s"] = time.time() - tl
            torch.save({"latents": lat, "audio_latents": aud, "steps_done": nsteps}, a.out)
        timing["total_s"] = time.time() - t0
        json.dump(timing, open(a.out + ".timing.json", "w"), indent=1)
        log("RUN_DONE", json.dumps({k: v for k, v in timing.items() if k.endswith("_s")}))
    finally:
        ttnn.close_mesh_device(dev)
        if sp > 1:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
