#!/usr/bin/env python3
"""loa-qi21 gate: reference-image path vs the CPU diffusers reference (ref_refs.py) for the given cases.
Host stages (no card): token ids, mRoPE positions, vision tower (merged + deepstack), VAE latents of the refs.
Card stages (--card): prompt embeddings (card encoder with the card-side vision inputs), DiT step-0 velocity
(extract over [refs ; noise]) and step-1 velocity (cached prefix), each (a) on the reference inputs (isolates the DiT)
and (b) end to end on our own embeddings + latents. Rows -> /mnt/nvme/qi21_work/pcc_refs.jsonl.
Usage: pcc_refs.py <case,case> [--card] [cfg k=v ...]"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refs_tt import RefPrep, build_ids, HostProj

args = sys.argv[1:]
cases = args[0].split(","); card = "--card" in args
R = "/mnt/nvme/qi21/edit/ref"


def pcc(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


rows = []
prep = RefPrep()
D = {c: torch.load(f"{R}/{c}.pt", weights_only=False) for c in cases}
mine = {}
for c, d in D.items():
    t0 = time.time()
    res = d.get("ref_resolution") or None
    import json as _j
    C = _j.load(open("/mnt/nvme/qi21_work/src/cases.json"))[c]
    refs = [prep.prep(p, C.get("ref_resolution", 1024)) for p in C["images"]]
    ids, ipm, pos = build_ids(prep.proc.tokenizer, C["prompt"], refs)
    r = dict(case=c, n_refs=len(refs), ids_equal=bool(torch.equal(ids, d["input_ids"][0])), pos_equal=bool(torch.equal(pos, d["position_ids"][:, 0])),
             sizes_equal=[tuple(x["size"]) for x in refs] == [tuple(s) for s in d["sizes"]])
    r["vis_merged_pcc"] = min(pcc(x["merged"], y) for x, y in zip(refs, d["vis_merged"]))
    r["vis_deep_pcc"] = min(pcc(x["deep"][l], d["vis_deep"][l][i]) for i, x in enumerate(refs) for l in range(3))
    v32 = f"{R}/{c}_vis32.pt"
    if os.path.exists(v32):   # fp32 vision reference (ref venv): ours vs fp32, and the bf16 reference vs fp32
        V = torch.load(v32, weights_only=False)
        r["vis_merged_pcc_vs_fp32"] = min(pcc(x["merged"], y["merged"]) for x, y in zip(refs, V))
        r["vis_deep_pcc_vs_fp32"] = min(pcc(x["deep"][l], y["deep"][l]) for x, y in zip(refs, V) for l in range(3))
        r["refbf16_merged_pcc_vs_fp32"] = min(pcc(y["merged"], z) for y, z in zip(V, d["vis_merged"]))
    rl = torch.cat([x["lat"] for x in refs])
    r["ref_lat_pcc"] = pcc(rl, d["ref_lat"][0]); r["ref_lat_rel"] = rel(rl, d["ref_lat"][0])
    r["host_s"] = round(time.time() - t0, 1)
    print(json.dumps(r), flush=True)
    mine[c] = dict(refs=refs, ids=ids, ipm=ipm, C=C)
    rows.append(r)

if card:
    import ttnn
    from qi21_tt import apply_cli_cfg, QI21, Cfg, open_dev, close_dev, to_t, to_t_sharded
    from enc_tt import EncTT
    from refs_tt import encode_refs
    cfg = apply_cli_cfg(Cfg(), [a.split("=", 1) for a in args[1:] if "=" in a and not a.startswith("--")])
    hp = HostProj()
    dev = open_dev()
    try:
        enc = EncTT(dev, "/models/qwen-image-2.1")
        embs = {}
        for c, d in D.items():
            for rep in range(2):
                t0 = time.time(); e, ipm = encode_refs(enc, mine[c]["C"]["prompt"], mine[c]["refs"]); te = time.time() - t0
            ref = d["emb"]; m = d["image_pad_mask"][0]
            r = dict(case=c, emb_shape_ok=tuple(e.shape) == tuple(ref.shape), ipm_equal=bool(torch.equal(ipm[0], m)), enc_s=round(te, 2))
            if r["emb_shape_ok"]:
                r["emb_pcc_text"] = pcc(e[0][~m], ref[0][~m]); r["emb_rel_text"] = rel(e[0][~m], ref[0][~m])
                tok = torch.nn.functional.cosine_similarity(e[0][~m].float(), ref[0][~m].float(), dim=-1)
                r["emb_min_tok_cos"] = float(tok.min())
            embs[c] = (e, ipm)
            print(json.dumps(r), flush=True); rows.append(r)
            # the same card encoder fed with the REFERENCE vision outputs (isolates the text decoder from the vision tower)
            rv = [dict(x, merged=d["vis_merged"][i].to(torch.bfloat16), deep=[d["vis_deep"][l][i].to(torch.bfloat16) for l in range(3)])
                  for i, x in enumerate(mine[c]["refs"])]
            e2, _ = encode_refs(enc, mine[c]["C"]["prompt"], rv)
            r2 = dict(case=c, mode="refvision", emb_pcc_text=pcc(e2[0][~m], ref[0][~m]), emb_rel_text=rel(e2[0][~m], ref[0][~m]),
                      emb_min_tok_cos=float(torch.nn.functional.cosine_similarity(e2[0][~m].float(), ref[0][~m].float(), dim=-1).min()))
            print(json.dumps(r2), flush=True); rows.append(r2)
        enc.unload(); del enc
        m_ = QI21(dev, "/models/qwen-image-2.1", cfg)
        for c, d in D.items():
            lh, lw = d["H"] // 16, d["W"] // 16
            ts, sig = d["timesteps"], d["sigmas"]
            if "v0" not in d:
                print(f"{c}: no DiT reference yet (ref_refs.py still running)", flush=True); continue
            for mode in ("refinputs", "e2e"):
                if mode == "refinputs":
                    refs = [dict(size=s, lat=None) for s in d["sizes"]]
                    lat_all = d["ref_lat"][0]; o = 0
                    for rr, s in zip(refs, d["sizes"]):
                        n = (s[0] // 16) * (s[1] // 16); rr["lat"] = lat_all[o:o + n]; o += n
                    J = hp.joint(d["emb"], d["image_pad_mask"], refs)
                else:
                    e, ipm = embs[c]
                    J = hp.joint(e, ipm, mine[c]["refs"])
                t0 = time.time()
                m_.prefix_joint(J["xj"], J["pos3"], J["limit"]); m_.set_image(lh, lw, frame=J["frame"])
                ttnn.synchronize_device(dev); tp = time.time() - t0
                up = lambda x: m_.upload_lat(x)
                v0 = to_t_sharded(m_.step(up(d["latents"]), float(ts[0])), lh * lw, dim=2)[0, 0].reshape(1, -1, 64)
                v1 = to_t_sharded(m_.step(up(d["lat1"]), float(ts[1])), lh * lw, dim=2)[0, 0].reshape(1, -1, 64)
                r = dict(case=c, mode=mode, S=J["S"], frame=J["frame"], prefix_s=round(tp, 2), mask_s=m_.mask_s, pchunk=os.environ.get('QI21_PCHUNK', '1024'), dev_masks=os.environ.get('QI21_DEV_MASKS', '1'), v0_pcc=pcc(v0, d["v0"]), v0_rel=rel(v0, d["v0"]),
                         v1_pcc=pcc(v1, d["v1"]), v1_rel=rel(v1, d["v1"]))
                kp = to_t(m_.kv[0][0]).float()[0, :, :J["S"]]; kr = d["kv"][0][0][0].float().transpose(0, 1)
                r["k0_pcc"] = pcc(kp, kr)
                kp = to_t(m_.kv[31][0]).float()[0, :, :J["S"]]; kr = d["kv"][31][0][0].float().transpose(0, 1)
                r["k31_pcc"] = pcc(kp, kr)
                r["cfg"] = {k: v for k, v in cfg.__dict__.items() if k != "mm_blocks"}
                print(json.dumps(r), flush=True); rows.append(r)
                for k_, v_ in m_.kv: ttnn.deallocate(k_); ttnn.deallocate(v_)
                m_.kv = []; ttnn.deallocate(m_.icos); ttnn.deallocate(m_.isin)
    finally:
        close_dev(dev)
with open("/mnt/nvme/qi21_work/pcc_refs.jsonl", "a") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print("DONE")
