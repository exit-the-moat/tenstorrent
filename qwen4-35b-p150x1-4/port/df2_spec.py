"""D3b step 2: DFlash2 speculative loop on the 1-card target - identity gate + AL + timing.

Verify path stood up here: the target's 1-row decode forward, run SEQUENTIALLY over the block
[anchor, proposal0..proposal6] and stopped at the first mismatch (the accept rule only needs rows
up to the first rejection).  Our target decode path is batch 1; a batched 8-row verify is the next
step ("measure, do not optimize yet").  Every processed row is a real token (anchor or accepted
proposal), so its KV/GDN state is the committed state - no rollback is needed.

Per spec step at prefix L (len(tokens) == len(taps) == L, pending anchor tokens[L]):
  draft block: context taps (candidate "a") of committed positions 0..L-1 -> draft forward ->
               selector -> 7 proposals p[0..6] for positions L+1..L+7
  verify:      row r in 0..7 processes [anchor, p[0..6]][r]; pred_r = target argmax (predicts
               position L+r+1); accept while p[r] == pred_r; at the first mismatch pred_r is the
               bonus.  Rows processed = accept+1 (= commit_len); their taps are appended.
  emit:        p[0..accept-1] + [bonus];  L += accept+1

Gate: the emitted sequence equals a plain decode of the same prompt (same model, same process),
token for token, on the GSM prompts in env PROMPTS up to N tokens (stopping at EOS).

Env: PROMPTS=0,.. N=32 TAG=gsm
Writes /w/df2/df2_spec_<TAG>.json.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import ttnn
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/w/model")
sys.path.insert(0, "/w")
sys.path.insert(0, HERE)

TAPS = [int(x) for x in os.environ.get("FLASH_TAPS", "19,23,27,31,35").split(",") if x.strip()]
os.environ["FLASH_TAPS"] = ",".join(str(t) for t in TAPS)      # read in FlashModel.__init__

import flash_card as fc  # noqa: E402
import df2_tt as dt      # noqa: E402
from df2_al_draft import DraftDyn, find_shard, select  # noqa: E402
from df2_selector_tt import LANE, RANK, gather, up     # noqa: E402

BLOCK = dt.BLOCK
SLOTS = 7
EOS_IDS = (248044, 248046)


def row_tap(m):
    return np.stack([np.asarray(m.last_taps[t]["a"], np.float32) for t in TAPS])


def plain_pass(m, ids, N, tag):
    """Plain greedy decode with the target (taps off)."""
    m.reset()
    m.taps = ()
    t0 = time.time()
    lg = None
    for tok in ids:
        lg, _, _ = m.step(tok)
    out = [int(lg.argmax())]
    while len(out) < N and out[-1] not in EOS_IDS:
        lg, _, _ = m.step(out[-1])
        out.append(int(lg.argmax()))
    print("[%s] plain %d tokens %.1fs: %s" % (tag, len(out), time.time() - t0, out), flush=True)
    return out


def spec_pass(m, dr, dev, head_t, proj_t, pred_tab, succ_tab, emb, ids, N, mask_id, tag):
    m.reset()
    m.taps = tuple(TAPS)
    t0 = time.time()
    taps_a = []
    lg = None
    for tok in ids:
        lg, _, _ = m.step(tok)
        taps_a.append(row_tap(m))
    bonus = int(lg.argmax())
    tokens = list(ids) + [bonus]
    emitted = [bonus]                    # y0 is already emitted; every later bonus is appended below
    steps = []
    while len(emitted) < N and not (emitted and emitted[-1] in EOS_IDS):
        L = len(tokens) - 1
        assert len(taps_a) == L, (len(taps_a), L)
        assert m.pos == L, ("pos", m.pos, L)
        ts = time.time()
        e = emb[torch.from_numpy(np.asarray([bonus] + [mask_id] * (BLOCK - 1), np.int64))].float()
        hidden = dr.forward_ctx(e, np.stack(taps_a))          # taps_a is exactly 0..L-1
        props = select(dev, dr.ckc, head_t, proj_t, pred_tab, succ_tab, hidden[1:], bonus)
        t_d = time.time()
        row_ids = [bonus] + [int(x) for x in props]
        accept = 0
        rowtaps = []
        bonus_new = None
        for r in range(BLOCK):
            lg, _, _ = m.step(row_ids[r])
            rowtaps.append(row_tap(m))
            pred = int(lg.argmax())
            if r < SLOTS and int(props[r]) == pred:
                accept += 1
            else:
                bonus_new = pred
                break
        assert bonus_new is not None and accept + 1 == len(rowtaps)
        taps_a.extend(rowtaps)
        tokens.extend([int(x) for x in props[:accept]] + [bonus_new])
        emitted.extend([int(x) for x in props[:accept]] + [bonus_new])
        if any(x in EOS_IDS for x in emitted):          # stop at EOS like a real decode
            emitted = emitted[:next(i for i, x in enumerate(emitted) if x in EOS_IDS) + 1]
        steps.append({"L": L, "accept": accept, "proposals": [int(x) for x in props],
                      "bonus": bonus_new, "rows": len(rowtaps),
                      "draft_ms": round((t_d - ts) * 1e3, 1),
                      "step_ms": round((time.time() - ts) * 1e3, 1)})
        print("[%s] step L=%3d accept=%d rows=%d bonus=%d (%.2fs) prop=%s"
              % (tag, L, accept, len(rowtaps), bonus_new, time.time() - ts,
                 steps[-1]["proposals"]), flush=True)
        bonus = bonus_new
    al = [s["accept"] + 1 for s in steps]
    print("[%s] spec %d steps, emitted %d tokens, %.1fs" % (tag, len(steps), len(emitted),
                                                            time.time() - t0), flush=True)
    print("[%s] emitted: %s" % (tag, emitted), flush=True)
    return {
        "tag": tag, "prompt_tokens": len(ids), "steps": len(steps), "emitted_count": len(emitted),
        "al_mean": float(np.mean(al)) if al else 0.0, "al_list": al,
        "proposals_accepted": int(sum(s["accept"] for s in steps)),
        "proposals_total": SLOTS * len(steps),
        "step_ms_median": float(np.median([s["step_ms"] for s in steps])) if steps else 0.0,
        "target_rows_total": int(sum(s["rows"] for s in steps)),
        "emitted_tokens": emitted, "steps_detail": steps,
    }


def main():
    N = int(os.environ.get("N", "32"))
    which = [int(x) for x in os.environ.get("PROMPTS", "0,1,2,3,4,5,6,7,8,9").split(",") if x.strip()]
    mask_id = int(os.environ.get("DF2_MASK", "248077"))
    tag = os.environ.get("TAG", "gsm")
    prompts = json.load(open("/w/prompts_gsm60_q4.json"))

    head_path = find_shard("/models/qwen4", "lm_head.weight")
    emb_path = find_shard("/models/qwen4", "model.language_model.embed_tokens.weight")
    head = load_file(head_path)["lm_head.weight"]
    emb = load_file(emb_path)["model.language_model.embed_tokens.weight"]
    print("head+embed %s" % (tuple(head.shape),), flush=True)

    dev = ttnn.open_device(device_id=0, l1_small_size=32768)
    try:
        t0 = time.time()
        m = fc.FlashModel(dev)
        print("target loaded %.1fs" % (time.time() - t0), flush=True)
        t0 = time.time()
        dr = DraftDyn(dev, "/models/df2/model.safetensors")
        sd = dr.sd
        head_t = up(dev, head.float().T)
        proj_t = up(dev, sd["candidate_selector.hidden_projection.weight"].float().T)
        pred_tab = up(dev, sd["candidate_selector.predecessor_codebook"],
                      dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        succ_tab = up(dev, sd["candidate_selector.successor_codebook"],
                      dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        print("draft+head up %.1fs" % (time.time() - t0), flush=True)

        results = []
        for pi in which:
            ids = [int(t) for t in prompts[pi]["ids"]]
            plain = plain_pass(m, ids, N, "p%d/plain" % pi)
            sp = spec_pass(m, dr, dev, head_t, proj_t, pred_tab, succ_tab, emb, ids, N,
                           mask_id, "p%d/spec" % pi)
            n = min(len(plain), len(sp["emitted_tokens"]))
            first_bad = next((i for i in range(n) if plain[i] != sp["emitted_tokens"][i]), None)
            same = first_bad is None and len(plain) <= len(sp["emitted_tokens"])   # spec may overshoot N
            sp.update({"plain_len": len(plain), "same": bool(same),
                       "same_prefix_len": n, "first_bad": first_bad,
                       "plain": plain})
            print("[p%d] IDENTICAL %s (plain %d, spec %d, first_bad %s)"
                  % (pi, sp["same"], len(plain), len(sp["emitted_tokens"]), first_bad), flush=True)
            results.append(sp)
            with open("/w/df2/df2_spec_%s.json" % tag, "w") as f:
                json.dump({"N": N, "mask": mask_id, "taps": TAPS, "results": results}, f, indent=1)
    finally:
        ttnn.close_device(dev)

    ok = [r["same"] for r in results]
    al = [x for r in results for x in r["al_list"]]
    print("\n=== %d/%d prompts identical ===" % (sum(ok), len(ok)))
    print("AL mean %.2f over %d steps; proposals accepted %d/%d"
          % (float(np.mean(al)) if al else 0.0, len(al),
             sum(r["proposals_accepted"] for r in results),
             sum(r["proposals_total"] for r in results)))
    print("median step ms %.1f, target rows %d" % (
        float(np.median([r["step_ms_median"] for r in results])) if results else 0.0,
        sum(r["target_rows_total"] for r in results)))
    with open("/w/df2/df2_spec_%s.json" % tag, "w") as f:
        json.dump({"N": N, "mask": mask_id, "taps": TAPS, "prompts_identical": sum(ok),
                   "prompts": len(ok), "results": results}, f, indent=1)
    print("SPEC_DONE", flush=True)


if __name__ == "__main__":
    main()
