"""ink2: speculative generation for gates and GSM8K, one code path for 1 card (VerifyTT) and the EP mesh (VerifyEP).
Many prompts per process: the PROMPT goes through the verify pass itself (chunks of M = d+1 tokens accepted whole =
M plain decode steps, bitwise per the verify gates; the drafter's context K/V are written inside the same trace), so
no plain decode trace replay ever follows the verify / drafter allocations.
  python spec_run.py plain  -> /out/spec_plain_<setup>.json: plain greedy references (sky 64 + 3 code prompts x 256)
  python spec_run.py lossless  -> spec tokens of the same cases == the references (per case: first diff token)
  python spec_run.py gsm [N]   -> GSM8K-N with speculation on (stop at EOS), scored as gsm_card.py
Env: SETUP one|ep, D, VTDIR (pinned verify tree), SG_NCODE (256), SG_MAXNEW (1024)."""
import json, os, re, sys, time
import torch, ttnn

VTDIR = os.environ.get("VTDIR", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, VTDIR)
os.environ.setdefault("INK_KDIR", f"{VTDIR}/kernels")
D = int(os.environ.get("D", "5"))
M = D + 1
os.environ.setdefault("DST_MKSTEPS", str(D))
for k, v in (("DST_MK", "head"), ("DST_WDT", "bf8"), ("DST_HEADDT", "bf8"), ("DST_KV", "idx"), ("DST_KCH", "128")):
    os.environ.setdefault(k, v)
torch.set_num_threads(4)
import ink_w as W

MODE = sys.argv[1] if len(sys.argv) > 1 else "lossless"
SETUP = os.environ.get("SETUP", "one")
if SETUP == "ep":
    from tpopen import open_mesh, close_mesh
    from ink_ep import InklingEP as Model
    dev = open_mesh()
else:
    from ink_open import dev_kw
    from ink_tt import InklingTT as Model
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=int(os.environ.get("INK_TRACE_MB", "800")) << 20, **dev_kw())
    close_mesh = ttnn.close_device
m = Model(dev)
NDEV = getattr(m, "n", 1)


CASESET = os.environ.get("CASESET", "gate")   # gate: sky 64 + 3 code x 256 (effort none); c640: the code*_640 spec prompts
THINKS = {"code0_640": 190, "code1_640": 209, "code2_640": 173}


def cases():
    if CASESET == "c640":
        out = []
        for n in ("code0_640", "code1_640", "code2_640"):
            d_ = torch.load(f"/out/spec/{n}.pt")
            ids_ = d_["ids"].tolist() if hasattr(d_["ids"], "tolist") else list(d_["ids"])
            out.append((n, ids_[:d_["n_prompt"]], int(os.environ.get("SG_NGEN", "640"))))
        return out
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ["INK_MODEL"])
    cs = [("sky", torch.load("/out/golden/bf16/sky.pt")["ids"].tolist(), 64)]
    code = ["Write a Python function that parses an ISO 8601 date string and returns a datetime, with unit tests using pytest.",
            "Implement a thread-safe LRU cache class in Python with get and put methods and O(1) operations. Explain briefly.",
            "Write a C function that reverses a singly linked list in place, plus a small main() that tests it."]
    for i, c in enumerate(code):   # ink2 spec_gate's lossless set (effort none)
        ids = tok.apply_chat_template([{"role": "user", "content": c}], add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True, reasoning_effort="none").input_ids[0].tolist()
        cs.append((f"code{i}", ids, int(os.environ.get("SG_NCODE", "256"))))
    return cs


REF = os.environ.get("SRUN_REF") or f"/out/spec_plain_{SETUP}{'' if CASESET == 'gate' else '_' + CASESET}.json"
if MODE == "plain":   # references by plain traced decode (own process: no verify allocations here)
    m.capture()
    res = {}
    for name, ids, n in cases():
        m.reset()
        for t in ids[:-1]:
            m.step(t)
        g = [int(torch.as_tensor(m.step(ids[-1])).reshape(-1)[:W.VOCAB].argmax())]
        t0 = time.perf_counter()
        while len(g) < n:
            g.append(int(torch.as_tensor(m.step(g[-1])).reshape(-1)[:W.VOCAB].argmax()))
        res[name] = {"ids": ids, "ref": g, "plain_tok_s": (n - 1) / (time.perf_counter() - t0)}
        print(f"SRUN plain {name}: {len(ids)} prompt + {n} tokens, {res[name]['plain_tok_s']:.1f} tok/s", flush=True)
    json.dump(res, open(REF, "w"))
    close_mesh(dev)
    print("SRUN_DONE plain", flush=True)
    sys.exit(0)

# ---------------------------------------------------------------- speculative path
from ink_dspark import DSpark
from ink_dspark_tt import DSparkTT
emb = W.f().get_slice("model.llm.embed.weight")
dr = DSparkTT(dev, DSpark(W.get("unembed.weight").bfloat16(), emb, W.get("embed_norm.weight")))   # before the capture
m.capture()
if SETUP == "ep":
    from ink_verify_ep import VerifyEP as VCls
else:
    from ink_verify import VerifyTT as VCls
vt = VCls(m, M)
if os.environ.get("SL_KVNCMP", "0") == "1":   # ink2 S63 KVNCMP (00b9191): the K/V norm in the decode packed form (bitwise)
    from ink_kvncmp import KVNCMP
    vt.kvm = KVNCMP(dev)
    vt.kvm.cm = vt.cm
rd = (lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])) if NDEV > 1 else ttnn.to_torch  # noqa: E731


DEVAM = NDEV > 1 and os.environ.get("SR_DEVAM", "1") == "1"   # EP: per-card argmax + max on the card (in the trace)
AM = {}


def dev_argmax(lg):
    """per card: masked (pad columns -inf) argmax + max over its vocab shard; the host merges (first max wins = the
    torch argmax over the concatenated logits, the EP decode rule)."""
    if "mask" not in AM:
        V = lg.shape[-1] * NDEV
        mk = torch.zeros(1, 1, 1, V)
        mk[..., W.VOCAB:] = -1e30
        AM["mask"] = ttnn.from_torch(mk, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                                     mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=3))
    x = ttnn.add(lg if lg.dtype == ttnn.float32 else ttnn.typecast(lg, ttnn.float32), AM["mask"])
    return ttnn.argmax(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), dim=-1), ttnn.max(x, dim=-1)


def tokens(lg):
    if NDEV == 1 and hasattr(vt, "tokens"):
        return vt.tokens(lg)
    if DEVAM and "am" in AM:
        ams = [ttnn.to_torch(t).reshape(-1)[:M].long() for t in ttnn.get_device_tensors(AM["am"])]
        mxs = [ttnn.to_torch(t).float().reshape(-1)[:M] for t in ttnn.get_device_tensors(AM["mx"])]
        W1 = AM["w1"]
        out = []
        for r in range(M):
            best, bi = None, None
            for c in range(NDEV):
                v = float(mxs[c][r])
                if best is None or v > best:
                    best, bi = v, c * W1 + int(ams[c][r])
            out.append(bi)
        return out
    t = torch.cat([ttnn.to_torch(x).float().reshape(-1, ttnn.to_torch(x).shape[-1])[:M] for x in ttnn.get_device_tensors(lg)], -1)
    return t[:, :W.VOCAB].argmax(-1).tolist()


import contextlib
try:
    from ink_verify import keep_allocs
except ImportError:
    keep_allocs = None
KEEP = []
keep = (lambda: keep_allocs(KEEP)) if keep_allocs is not None else contextlib.nullcontext
Z = lambda n: torch.zeros(n, 4, W.H, dtype=torch.bfloat16)  # noqa: E731
m.reset()
vt.seed()
dr.use_ctx = True
dr._set_inputs(dr._pack_host(Z(1), 0, 0, 1))
dr._unpack(); dr._ctx_body(); dr._body()                  # drafter warm-up (compile)
vt.set_inputs([0] * M, 0, 0)
dr._set_inputs(dr._pack_host(Z(M), 0, taps=False))


def vbody():
    lg = vt.forward()
    if DEVAM:
        AM["w1"] = lg.shape[-1]
        AM["am"], AM["mx"] = dev_argmax(lg)
    taps = [ttnn.pad(t, [(0, 0), (0, 0), (0, 32 - M), (0, 0)], 0.0) for t in vt.taps_dev]
    tp = ttnn.concat([t if t.dtype == ttnn.bfloat16 else ttnn.typecast(t, ttnn.bfloat16) for t in taps], dim=1)
    dr.inp["taps"] = tp
    dr._unpack(False)
    dr._ctx_kv()
    return lg, tp


EAGER = os.environ.get("SR_EAGER", "0") == "1"   # debug: every verify / draft pass eager (no traces)
vbody()
ttnn.synchronize_device(dev)
vt.seed()
if EAGER:
    print("SRUN eager mode (no traces)", flush=True)
with (contextlib.nullcontext() if EAGER else keep()) if not EAGER else contextlib.nullcontext():
  if not EAGER:
    TV = ttnn.begin_trace_capture(dev, cq_id=0)
    LG, TP = vbody()
    ttnn.end_trace_capture(dev, TV, cq_id=0)
if EAGER:
    LG, TP = vbody()
dr.inp["taps"] = TP
dr._unpack(); dr._frnn(); dr._body()
ttnn.synchronize_device(dev)
if not EAGER:
  with keep():
    TD = ttnn.begin_trace_capture(dev, cq_id=0)
    dr._unpack(); dr._frnn(); dr._body()
    ttnn.end_trace_capture(dev, TD, cq_id=0)
ttnn.synchronize_device(dev)
print(f"SRUN setup {SETUP} ({NDEV} card(s)), d={D}: traces captured", flush=True)


PROF = os.environ.get("SR_PROF", "0") == "1"
TPROF = {}


def _tp(k, t0):
    if PROF:
        TPROF.setdefault(k, []).append(time.perf_counter() - t0)
    return time.perf_counter()


def vpass(toks, p, c_prev, p_prev):
    t = time.perf_counter()
    vt.set_inputs(toks, p, c_prev, p_prev)
    t = _tp("v.set_inputs", t)
    dr._set_inputs(dr._pack_host(Z(M), p, taps=False))
    t = _tp("v.drafter_inputs", t)
    global LG, TP
    if EAGER:
        LG, TP = vbody()
        dr.inp["taps"] = TP
    else:
        ttnn.execute_trace(dev, TV, cq_id=0, blocking=False)
    if PROF:
        ttnn.synchronize_device(dev)
    t = _tp("v.device", t)
    out = tokens(LG)
    _tp("v.tokens_read", t)
    return out


def draft(c, pos_c, anchor, p):
    t = time.perf_counter()
    dr._set_inputs(dr._pack_host(Z(c), pos_c, anchor, p, taps=False))
    t = _tp("d.inputs", t)
    if EAGER:
        dr._unpack(); dr._frnn(); dr._body()
    else:
        ttnn.execute_trace(dev, TD, cq_id=0, blocking=False)
    if PROF:
        ttnn.synchronize_device(dev)
    t = _tp("d.device", t)
    r = [int(v) for v in rd(dr.amax_all).reshape(8, 16)[:7, 1].tolist()][:D]
    _tp("d.read", t)
    return r


def generate(ids, n_new, stop_eos=False):
    """-> (generated tokens, accepted drafts per pass, decode seconds). Prompt through verify passes (c = M)."""
    m.reset()
    vt.seed()
    p, c_prev, p_prev = 0, 0, None
    while len(ids) - p > M:            # whole chunks: all M rows accepted
        vpass(ids[p:p + M], p, c_prev, p_prev)
        p_prev, c_prev = p, M
        p += M
    r = len(ids) - p                   # the last chunk: r prompt rows; row r-1 predicts the first new token
    out = vpass(ids[p:] + [0] * (M - r), p, c_prev, p_prev)
    anchor = out[r - 1]
    gen, acc = [anchor], []
    p_prev, c_prev = p, r
    p += r
    t0 = time.perf_counter()
    drafts = draft(r, p_prev, anchor, p)
    global PASSREC
    PASSREC = []
    tv_l, td_l = [], []
    while len(gen) < n_new and not (stop_eos and gen[-1] == W.EOS):
        tp0 = time.perf_counter()
        toks = [anchor] + drafts
        out = vpass(toks, p, c_prev, p_prev)
        c = 1
        while c < M and toks[c] == out[c - 1]:
            c += 1
        acc.append(c - 1)
        tp1 = time.perf_counter()
        PASSREC.append([len(gen), c, tp1 - tp0])
        tv_l.append(tp1 - tp0)
        gen += out[:c]
        anchor, p_prev, c_prev = out[c - 1], p, c
        p += c
        if stop_eos and W.EOS in out[:c]:
            break
        tq = time.perf_counter()
        drafts = draft(c, p_prev, anchor, p)
        PASSREC[-1][2] += time.perf_counter() - tq
        td_l.append(time.perf_counter() - tq)
    global PASSMS
    PASSMS = (sorted(tv_l)[len(tv_l) // 2] * 1e3 if tv_l else 0, sorted(td_l)[len(td_l) // 2] * 1e3 if td_l else 0)
    dt = time.perf_counter() - t0
    if stop_eos and W.EOS in gen:
        gen = gen[:gen.index(W.EOS) + 1]
    return (gen if stop_eos else gen[:n_new]), acc, dt


if MODE == "lossless":
    refs = json.load(open(REF))
    bad = 0
    for name, ids, n in cases():
        r = refs[name]
        assert r["ids"] == ids
        got, acc, dt = generate(ids, n)
        first = next((i for i, (a, b) in enumerate(zip(got, r["ref"])) if a != b), None)
        bad += int(first is not None)
        th = THINKS.get(name, 0)
        ans = [r_ for r_ in PASSREC if r_[0] >= th]
        tps_ans = sum(r_[1] for r_ in ans) / max(1e-9, sum(r_[2] for r_ in ans)) if ans else 0
        acc_ans = sum(r_[1] for r_ in ans) / max(1, len(ans))
        print(f"SRUN {name}: d={D} tokens/pass {1 + sum(acc) / max(1, len(acc)):.2f} (answer part {acc_ans:.2f}), verify {PASSMS[0]:.2f} ms, "
              f"draft {PASSMS[1]:.2f} ms, tok/s after thinking {tps_ans:.1f}", flush=True)
        print(f"SRUN {name}: {n} tokens, {len(acc)} passes, mean accepted {sum(acc) / max(1, len(acc)):.2f} of {D}: "
              f"{'IDENTICAL' if first is None else f'DIFF at token {first}'}; spec {n / dt:.1f} tok/s vs plain {r['plain_tok_s']:.1f}",
              flush=True)
    if PROF:
        import statistics as st_
        print("SRUN prof medians ms: " + ", ".join(f"{k} {st_.median(v) * 1e3:.2f}" for k, v in TPROF.items()), flush=True)
    print(f"SPEC_LOSSLESS setup={SETUP} d={D}: {len(cases()) - bad}/{len(cases())} identical -> {'OK' if bad == 0 else 'BAD'}", flush=True)
else:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{W.MD}/tokenizer.json")
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    qs = json.load(open(os.environ.get("SG_GSM", "/out/gsm60_ids.json")))[:N]

    def last_number(s):
        mm = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", s) or re.findall(r"(-?[\d,]*\.?\d+)", s)
        return mm[-1].replace(",", "").rstrip(".") if mm else None
    ok, accs, ntok, tdec = 0, [], 0, 0.0
    for q in qs:
        gen, acc, dt = generate(q["ids"], int(os.environ.get("SG_MAXNEW", "1024")), stop_eos=True)
        accs += acc; ntok += len(gen); tdec += dt
        text = tok.decode(gen, skip_special_tokens=False)
        ans = text.split("<|content_text|>")[-1] if "<|content_text|>" in text else text
        pred = last_number(ans)
        try:
            good = pred is not None and abs(float(pred) - float(q["answer"].replace(",", ""))) < 1e-6
        except ValueError:
            good = False
        ok += int(good)
        print(f"{q['name']}: {'OK ' if good else 'BAD'} pred {pred} gold {q['answer']}  {len(gen)} tok, {len(acc)} passes, "
              f"mean accepted {sum(acc) / max(1, len(acc)):.2f}, {len(gen) / dt:.1f} tok/s", flush=True)
    print(f"GSM_SPEC_SCORE {ok}/{len(qs)} setup={SETUP} d={D} mean accepted {sum(accs) / max(1, len(accs)):.2f}, "
          f"decode {ntok / tdec:.1f} tok/s", flush=True)
close_mesh(dev)
print("SRUN_DONE", MODE, flush=True)
