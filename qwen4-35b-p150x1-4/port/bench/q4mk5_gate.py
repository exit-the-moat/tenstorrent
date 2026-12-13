# G4c gate driver (from q4trace_g4a.py). Q4T_EAGER=1: eager decode (optionally Q4T_PCC=1: layer PCC 0-2 over the
# whole prompt vs golden.pt, eager). Otherwise traced decode. Prefill: full prompt (Q4T_PREFILL=0 -> len(ids)).
# Writes /out/trace/<NAME>/meta_<MODE>.json with tokens, per-step wall ms, PCC.
import os, sys, time, json, collections
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/mk5")
import flash_tp as ft
from flash_tp_dec import TPDecoder

MODE = os.environ.get("Q4T_MODE", "time")
NAME = os.environ.get("Q4T_NAME", "x")
OUTD = f"/out/trace/{NAME}"
os.makedirs(OUTD, exist_ok=True)
NPRE = int(os.environ.get("Q4T_PREFILL", "0"))
NSTEP = int(os.environ.get("Q4T_STEPS", "3"))
EAGER = os.environ.get("Q4T_EAGER", "0") == "1"
PCC = os.environ.get("Q4T_PCC", "0") == "1" and EAGER
NLAY = int(os.environ.get("Q4T_NLAY", "3"))


def log(*a):
    print("[q4g4d]", *a, flush=True)


ARGMAX_ON = os.environ.get("Q4_ARGMAX", "0") == "1"    # mk5 lever 2: step() returns [token] when the card does the argmax
def TOKEN(lg):
    return int(lg.reshape(-1)[0]) if ARGMAX_ON else int(torch.argmax(lg[:248077].float()))

P = json.load(open("/w/prompts_gsm60_q4.json"))[0]
ids = P["ids"]
NPRE = NPRE or len(ids)
G = torch.load(os.environ.get("Q4T_GOLDEN", "/out/golden/golden.pt"), weights_only=False) if PCC else None
if PCC:
    assert ids == G["ids"].tolist()[:len(ids)], "prompt differs from golden"
CAP = [False]; DEPTH = [0]; SEG = [None]; TRACE_OPS = {}; MEAS = [False]
BYTES = collections.Counter(); EXE = []
SKIP = ("create", "get_", "set_", "open_", "close_", "enable_", "disable_", "from_", "to_", "copy_", "dealloc",
        "synchronize", "read_", "write_", "is_", "dump_", "load_", "deallocate", "reallocate", "allocate",
        "Read", "Get", "tracy", "start_", "stop_", "_", "begin_trace", "end_trace", "execute_trace", "release_trace")
MODFILES = ("flash", "fl_", "ink", "drama", "ple", "tp_", "gdn", "moe")


def part_of():
    f = sys._getframe(2)
    while f is not None:
        fn = f.f_code.co_filename
        if "/w/" in fn and any(k in os.path.basename(fn) for k in MODFILES):
            return f"{os.path.basename(fn)}:{f.f_code.co_name}:{f.f_lineno}"
        f = f.f_back
    return "?"


def wrap(obj, attr, label):
    fn = getattr(obj, attr)

    def w(*a, **k):
        if not CAP[0] or DEPTH[0] > 0 or SEG[0] is None:
            return fn(*a, **k)
        DEPTH[0] += 1
        try:
            SEG[0].append([label, part_of()])
            return fn(*a, **k)
        finally:
            DEPTH[0] -= 1
    setattr(obj, attr, w)


def tbytes(t):
    try:
        if isinstance(t, torch.Tensor):
            return t.numel() * t.element_size()
        n = 1
        for s in t.shape:
            n *= int(s)
        return n * 2
    except Exception:
        return 0


def diskstat():
    return 0, 0


class Rec(TPDecoder):
    def __init__(self, m):
        super().__init__(m); self.rec = {}

    def _run(self, ops, s, o):
        for op in ops:
            super()._run([op], s, o)
            if op[0] == "B" and op[1] < NLAY:
                self.rec[op[1]] = self.mc.host0(o["h"]).float().reshape(-1).clone()


def pcc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


mc = ft.MeshCtx(trace_mb=256)
m = ft.TPModel(mc, sessions=1, max_ctx=4096, kv_fmt="bf16", counts=None)
dec = Rec(m) if PCC else TPDecoder(m)
m.reset(0)

if not EAGER:
    n_wrapped = 0
    for mod, prefix in ((ttnn, "ttnn"), (ttnn.experimental, "ttnn.experimental")):
        for name in dir(mod):
            if name.startswith(SKIP) or name[0].isupper():
                continue
            obj = getattr(mod, name)
            if isinstance(obj, (type, type(os))) or not callable(obj):
                continue
            try:
                wrap(mod, name, f"{prefix}.{name}")
                n_wrapped += 1
            except Exception as e:
                log("cannot wrap", name, e)
    log("wrapped", n_wrapped)
    _begin = ttnn.begin_trace_capture; _end = ttnn.end_trace_capture; _exe = ttnn.execute_trace
    _c2d = ttnn.copy_host_to_device_tensor; _from = ttnn.from_torch; _to = ttnn.to_torch

    def begin(*a, **k):
        tid = _begin(*a, **k); SEG[0] = []; TRACE_OPS[int(tid)] = SEG[0]; CAP[0] = True
        return tid

    def end(*a, **k):
        r = _end(*a, **k); CAP[0] = False; SEG[0] = None
        return r

    def exe(mesh, tid, cq_id=0, blocking=False):
        t0 = time.perf_counter(); _exe(mesh, tid, cq_id=cq_id, blocking=blocking); t1 = time.perf_counter()
        if MEAS[0]:
            EXE.append([int(tid), t0, t1, t1, t1])
        return None

    def c2d(h, d, *a, **k):
        if MEAS[0]:
            BYTES["h2d_copy"] += tbytes(h)
        return _c2d(h, d, *a, **k)

    def frm(t, *a, **k):
        return _from(t, *a, **k)

    def tot(t, *a, **k):
        r = _to(t, *a, **k)
        if MEAS[0]:
            BYTES["d2h_to_torch"] += tbytes(r)
        return r

    ttnn.begin_trace_capture = begin; ttnn.end_trace_capture = end; ttnn.execute_trace = exe
    ttnn.copy_host_to_device_tensor = c2d; ttnn.from_torch = frm; ttnn.to_torch = tot

log("flash_tp from", ft.__file__, "EAGER", EAGER, "PCC", PCC, "NPRE", NPRE)
pcc_t = {L: [] for L in range(NLAY)}
t0 = time.time()
for t, tk in enumerate(ids[:NPRE]):
    lg = dec.step(0, tk, trace=False)
    if PCC:
        for L in range(NLAY):
            if L not in dec.rec:
                log("DIAG no rec for layer", L, "keys", sorted(dec.rec.keys()), "NLAY", NLAY, "plans", [ (sg.get("end"), [o[0] for o in sg["ops"]][:3]) for sg in dec.plans[False]][:3] if hasattr(dec,"plans") else None)
                continue
            pcc_t[L].append(pcc(dec.rec[L], G["layers"][L][t].reshape(-1).float()))
prefill_s = time.time() - t0
log(f"prefill eager {NPRE} tokens {prefill_s:.1f}s")
cur = TOKEN(lg)
nseg = 0
PRE = []   # G4d: the two warm-up outputs of the traced run (eager toks[0:2]) are recorded too
if not EAGER:
    lg = dec.step(0, cur, trace=True)
    keys = list(dec.traces.keys())
    assert keys, "no trace captured (FLASH_TRACE must be 1)"
    nseg = len(dec.traces[keys[0]][0])
    log(f"captured: segments {nseg}, trace ids {len(TRACE_OPS)}")
    cur = TOKEN(lg); PRE.append(cur)
    lg = dec.step(0, cur, trace=True)           # traced warm-up (not measured)
    cur = TOKEN(lg); PRE.append(cur)

steps = []; toks = []
for r in range(NSTEP):
    dec.tm = {}; BYTES.clear(); EXE.clear()
    MEAS[0] = True
    t1 = time.perf_counter()
    lg = dec.step(0, cur, trace=not EAGER)
    wall = time.perf_counter() - t1
    MEAS[0] = False
    cur = TOKEN(lg)
    toks.append(cur)
    steps.append({"r": r, "wall_ms": 1e3 * wall, "tm_ms": {k: 1e3 * v for k, v in dec.tm.items()},
                  "bytes": dict(BYTES), "exe": len(EXE)})
    if r % 32 == 0 or r == NSTEP - 1:
        log(f"step r{r}: {1e3*wall:.2f} ms wall")
res = {"mode": MODE, "eager": EAGER, "nseg": nseg, "steps": steps, "tokens": PRE + toks, "prefill_tokens": NPRE,
       "prefill_s": round(prefill_s, 2)}
if PCC:
    res["pcc_mean"] = {L: round(float(np.mean(pcc_t[L])), 5) for L in pcc_t}
    res["pcc_min"] = {L: round(float(min(pcc_t[L])), 5) for L in pcc_t}
    res["pcc_layers_mean_all"] = round(float(np.mean([np.mean(pcc_t[L]) for L in pcc_t])), 5)
json.dump(res, open(f"{OUTD}/meta_{MODE}.json", "w"))
log("wrote", f"{OUTD}/meta_{MODE}.json", "PCC", res.get("pcc_mean"))
mc.close()
log("Q4T_DONE")
