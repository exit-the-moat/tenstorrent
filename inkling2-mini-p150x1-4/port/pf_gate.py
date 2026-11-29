"""ink2 prefill gates vs the CPU golden (bf16 reference): for each golden prompt (sky 24 tokens, long_window 1623
tokens) the batched prefill with the per-visit record and all logits; reports per-visit hidden-state PCC (49 records:
48 visits + the final normed state; min / worst visit), and the top-1 agreement of the logits with the golden's
(sky: the last 16 positions = the "16/16" gate; long_window: all positions). 1 card or the mesh (INK_SCHEME=ep)."""
import os, sys
import torch, ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
import ink_w as W
from ink_open import dev_kw, pf_trace_mb
from ink_prefill import Prefill
SCHEME = os.environ.get("INK_SCHEME", "1c")
if SCHEME == "1c":
    from ink_tt import InklingTT as M_
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=pf_trace_mb() << 20, **dev_kw())
    close = ttnn.close_device
else:
    from tpopen import open_mesh, close_mesh as close
    from ink_ep import InklingEP as M_
    dev = open_mesh()
m = M_(dev)
m.capture()
ROWS_ = os.environ.get("INK_PF_ROWS", "1") == "1" and SCHEME != "1c"
if os.environ.get("PB_TRACED", "0") == "1":   # the bsfp4 PrefillT (traced), over the row split on the mesh
    import ink_pftrace as PT_
    pf = (PT_.rows_class() if ROWS_ else PT_.PrefillT)(m)
else:
    pf = (__import__("ink_pfrows").PrefillRows if ROWS_ else Prefill)(m)


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


ok = True
for name in os.environ.get("PG_SETS", "sky,long_window").split(","):
    g = torch.load(f"{os.environ.get('PG_REF', '/out/golden/bf16')}/{name}.pt")
    ids = g["ids"].tolist()
    m.reset()
    rec = []
    lg = pf(ids, record=rec, all_logits=True)
    hs = [torch.cat([r[i] for r in rec], 0) for i in range(len(rec[0]))]   # per record index: [n, H] over the chunks
    if os.environ.get("PG_SHIFT"):
        for i in (0, 1, 5, 20, 42, 47, 48):
            print(f"PGS {name} rec {i}: " + ", ".join(f"gold {j}: {pcc(hs[i], g['hidden_states'][j].float()):.4f}" for j in range(max(0, i - 2), min(49, i + 3))), flush=True)
        print(f"PGS {name} raw-logits PCC {pcc(torch.atanh((lg[:, :W.VOCAB] / W.SOFTCAP).clamp(-0.999999, 0.999999)) * W.SOFTCAP, g['logits'].float()):.5f}", flush=True)
    # golden (HF convention): [0] = the embedding, [1..47] = after visits 0..46, [48] = the final NORMED state (the
    # last visit's raw output is not in it). Record: [0..47] = after visits 0..47, [48] = the final normed state.
    pairs = [(i, i + 1) for i in range(47)] + [(48, 48)]
    if os.environ.get("PG_DEC") == "1":   # the port's own decode path as the reference (eager steps with the record)
        m.reset()
        drec = []
        for t in ids:
            r_ = []
            m.step(t, record=r_)
            drec.append(torch.stack([x.float().reshape(-1)[:W.H] for x in r_]))
        dh = torch.stack(drec, 1)   # [49, n, H]
        pd = [pcc(hs[i], dh[i]) for i in range(49)]
        wd = min(range(49), key=lambda i: pd[i])
        print(f"PG {name} vs the port's decode path: hidden PCC min {min(pd):.5f} (record {wd}), median {sorted(pd)[24]:.5f}; "
              f"decode vs golden min {min(pcc(dh[i], g['hidden_states'][j].float()) for i, j in pairs):.5f}", flush=True)
    pc = [pcc(hs[i], g["hidden_states"][j].float()) for i, j in pairs]
    worst = pairs[min(range(len(pc)), key=lambda i: pc[i])][0]
    top_g = g["logits"].float().argmax(-1)
    top_t = lg[:, :W.VOCAB].argmax(-1)
    agree_raw = (top_g == top_t)
    # Sebastian's margin rule (24 Nov): a top-1 mismatch passes when the reference's own top-2 margin there is < 1 logit
    r2 = torch.topk(g["logits"].float(), 2, dim=-1).values
    agree = agree_raw | ((r2[:, 0] - r2[:, 1]) < float(os.environ.get("PG_MARGIN", "1.0")))
    if name == "sky":
        k = int(agree[-16:].sum())
        good = k == 16
        msg = f"top-1 last 16 positions {k}/16 (margin rule), raw {int(agree_raw[-16:].sum())}/16"
    else:
        k = int(agree.sum())
        good = True   # top-1 of gsm1k / long_window: reported, not gated (Sebastian, 24 Nov)
        msg = f"top-1 {k}/{len(ids)} ({k / len(ids) * 100:.1f} %, margin rule), raw {int(agree_raw.sum())}/{len(ids)}"
    if os.environ.get("PG_REF"):   # Sebastian's gate (17.2b): the per-visit envelope vs the quantized fp32 reference
        import ink_envgate as EG
        eok, emsg = EG.check_pairs(name, pc, pairs)
        print(f"PG {name} envelope: {emsg}", flush=True)
        good = good and eok
    else:
        good = good and min(pc) >= 0.999
    bad_pos = [int(i) for i in torch.nonzero(~agree_raw).flatten().tolist()]
    if name == "sky":
        for i_ in [i for i in bad_pos if i >= len(ids) - 16]:   # the near-tie check: top-2 margin and the reference's pick
            t2 = torch.topk(lg[i_, :W.VOCAB].float(), 2)
            r2 = torch.topk(g["logits"][i_].float(), 2)
            print(f"PG sky position {i_}: ours top-2 {t2.indices.tolist()} margin {float(t2.values[0] - t2.values[1]):.4f}; "
                  f"reference top-2 {r2.indices.tolist()} margin {float(r2.values[0] - r2.values[1]):.4f}", flush=True)
    ok = ok and good
    print(f"PG {name} ({len(ids)} tokens): hidden PCC min {min(pc):.5f} (record {worst}), median {sorted(pc)[len(pc) // 2]:.5f}; "
          f"raw logits PCC {pcc(torch.atanh((lg[:, :W.VOCAB] / W.SOFTCAP).clamp(-0.999999, 0.999999)) * W.SOFTCAP, g['logits'].float()):.5f}; {msg}: {'OK' if good else 'BAD'}", flush=True)
print(f"PG_RESULT scheme={SCHEME} chunk={os.environ.get('INK_PF_CHUNK', '512')}: {'OK' if ok else 'BAD'}", flush=True)
close(dev)
os._exit(0)
