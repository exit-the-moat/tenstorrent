"""ink2: multi-stream speculative scheduler, v2 = ONE batched verify pass per tick (VerifyMS, S x R rows); derived from v1 (Phase C, section 16.10), 1 card.
S slots; every per-stream state is its own tensor set, allocated before the first capture:
  target: K / V caches per visit, the conv histories (m.conv), VerifyTT's conv row buffers (vt.E);
  drafter: its context K / V caches (dr.ck / dr.cv), its packed inputs (dr.inp) and f_rnn (dr.mixf_dev).
A slot is bound by rebinding those attributes; each slot has its own verify trace (TV_s: verify + the drafter's
context K/V of the pass) and draft trace (TD_s), captured with the slot bound. v1 runs the slots' passes one after the
other (the batched pass, shared weights over S x R rows, comes with ink2's rows-in-tile ops); the scheduler logic is the
final one:
  - admission: a request takes a free slot; its prompt goes through that slot's verify passes (whole chunks of M rows
    accepted), at most MS_PCH chunks per tick, so live streams keep decoding;
  - every tick: one verify pass + accept + draft per live stream;
  - finish: EOS (stop_eos) or n_new tokens: the slot is freed at the tick boundary, the next request takes it.
Gate (lossless): every stream's tokens == its plain greedy reference (/out/spec_plain_one.json, spec_run plain).
usage: MS_S=2 D=3 python ms_run.py lossless | gsm N"""
import json, os, sys, time, contextlib
import traceback as _tb


def _die(t, e, tb):   # an exception with the decode prefetcher running hangs at exit: print and leave hard
    _tb.print_exception(t, e, tb)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(1)


sys.excepthook = _die
import torch, ttnn

TREE = os.environ.get("MS_TREE", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TREE)
os.environ.setdefault("INK_KDIR", f"{TREE}/kernels")
D = int(os.environ.get("D", "3"))
M = D + 1
S = int(os.environ.get("MS_S", "2"))
PCH = int(os.environ.get("MS_PCH", "2"))
os.environ.setdefault("DST_MKSTEPS", str(D))
for k, v in (("DST_MK", "head"), ("DST_WDT", "bf8"), ("DST_HEADDT", "bf8"), ("DST_KV", "idx"), ("DST_KCH", "128")):
    os.environ.setdefault(k, v)
torch.set_num_threads(4)
if int(os.environ.get("MS_EP", "0")):   # before any model import: ink_w reads INK_SCHEME / INK_TP at import (without
    os.environ["INK_TP"] = os.environ["MS_EP"]   # them the mesh model is built in the 1-card configuration: wrong rows)
    os.environ.setdefault("INK_SCHEME", "ep")
import ink_w as W
from ink_open import dev_kw
from ink_tt import InklingTT, Conv
from ink_verify import keep_allocs
from ink_verify_ms import VerifyMS
from ink_dspark_ms import DraftMS
NODR = os.environ.get("MS_NODR", "0") == "1"   # debug: no drafter at all (verify-only scheduler, drafts = 0)
if NODR:
    os.environ["MS_DB"] = "0"; os.environ["MS_DPAGE"] = "0"; os.environ["MS_NOCTX"] = "1"; os.environ["MS_NODRAFT"] = "1"
DB = os.environ.get("MS_DB", "1") == "1"   # the batched drafter (one trace per tick)
from ink_dspark import DSpark
from ink_dspark_tt import DSparkTT, _ft, BF16, TILE

MODE = sys.argv[1] if len(sys.argv) > 1 else "lossless"
EP = int(os.environ.get("MS_EP", "0"))   # mesh step 2+: the EP mesh of EP cards (VerifyEPMS), the drafter replicated
if EP:
    os.environ["INK_TP"] = str(EP)
    os.environ.setdefault("INK_SCHEME", "ep")
    os.environ.setdefault("INK_TRACE_MB", "1000")
    from tpopen import open_mesh, close_mesh
    from ink_ep import InklingEP
    from ink_verify_epms import VerifyEPMS
    dev = open_mesh()
    m = InklingEP(dev)
else:
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=int(os.environ.get("INK_TRACE_MB", "1000")) << 20, **dev_kw())
    m = InklingTT(dev)
    close_mesh = ttnn.close_device
emb = W.f().get_slice("model.llm.embed.weight")
DREF = DSpark(W.get("unembed.weight").bfloat16(), emb, W.get("embed_norm.weight"))
dr = DSparkTT(dev, DREF)
m.capture()
PFADMIT = os.environ.get("MS_PFADMIT", "0") == "1"   # prefill goal: admission by the batched prefill (ink_prefill)
PFMIN = int(os.environ.get("MS_PFMIN", "64"))          # prompts shorter than this keep the verify-chunk path
if PFADMIT:
    os.environ["INK_PF_RECAP"] = "0"   # no plain-decode trace re-capture after a prefill (the scheduler never replays it)
    from ink_prefill import Prefill
    PF = Prefill(m)
    _t0 = time.time()
    m.reset()
    PF(list(range(1000, 1000 + int(os.environ.get("MS_PFWARM", "1100")))))   # compiles + the prefill's lazily built tensors
    m.reset()
    print(f"MS2 prefill admission on: warm prefill {time.time() - _t0:.1f} s", flush=True)
if EP and os.environ.get("MS_EPWARM", "0") == "1":   # debug: a few plain EP decode steps first (as epms_probe)
    m.reset()
    for t_ in torch.load("/out/golden/bf16/sky.pt")["ids"].tolist()[:8]:
        m.step(t_)
    m.reset()
KEEP = []
keep = lambda: keep_allocs(KEEP)  # noqa: E731
Z = lambda n: torch.zeros(n, 4, W.H, dtype=torch.bfloat16)  # noqa: E731


class Slot:
    pass


slots = []
for s in range(S):
    sl = Slot()
    sl.i = s
    if s == 0:
        sl.K, sl.V, sl.conv = m.K, m.V, m.conv
        sl.dck, sl.dcv = dr.ck, dr.cv
    else:
        sl.K = [ttnn.clone(t) for t in m.K]
        sl.V = [ttnn.clone(t) for t in m.V]
        sl.conv = [{c: Conv(m.d, st.C) for c, st in cv.items()} for cv in m.conv]
        sl.dck = [ttnn.clone(t) for t in dr.ck]
        sl.dcv = [ttnn.clone(t) for t in dr.cv]
    sl.dinp, sl.mixf = None, None
    slots.append(sl)
vt = (VerifyEPMS if EP else VerifyMS)(m, M, S, slots)
K0, V0, C0 = m.K, m.V, m.conv


def bind_model(sl):
    m.K, m.V, m.conv = sl.K, sl.V, sl.conv


def bind_dr(sl):
    dr.ck, dr.cv, dr.inp = sl.dck, sl.dcv, sl.dinp
    if sl.mixf is not None:
        dr.mixf_dev = sl.mixf


def unbind_dr(sl):
    sl.dinp = dr.inp
    if getattr(dr, "mixf_dev", None) is not None:
        sl.mixf = dr.mixf_dev


DPAGE = os.environ.get("MS_DPAGE", "1") == "1"   # the drafter inputs of all slots as one copy per key per tick


class DrPage:
    """host mirrors of every slot's packed drafter inputs; per tick one host -> device copy per key (all slots stacked),
    unpacked into the slot tensors inside the traces (verify: the context keys; draft: all keys)."""
    KEYS = ("ints", "cidxu", "widxu", "trigr", "cselr", "x0r")

    def __init__(self):
        self.mir = [dict() for _ in slots]
        self.pk = {}

    def put(self, sl, hi):
        for k, v in hi.items():
            if k in self.KEYS:
                self.mir[sl.i][k] = v

    def _stack(self, k):
        ts = [self.mir[i][k][0] for i in range(S)]
        return torch.cat(ts, dim=0 if ts[0].dim() == 2 else 2)

    def alloc(self):
        """the device page tensors (before any capture)."""
        for k in self.KEYS:
            t, dt, lay = self.mir[0][k]
            self.pk[k] = ttnn.from_torch(self._stack(k), dtype=dt, layout=lay, device=dev)

    def upload(self, keys=KEYS):
        for k in keys:
            t, dt, lay = self.mir[0][k]
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._stack(k), dtype=dt, layout=lay), self.pk[k])

    def unpack(self, keys=KEYS):
        """inside a trace: slot rows of every page tensor -> the slot's own input tensor."""
        for sl in slots:
            for k in keys:
                dst = sl.dinp[k]
                src = self.pk[k]
                if len(src.shape) == 2:
                    r = dst.shape[0]
                    v = ttnn.slice(src, (sl.i * r, 0), ((sl.i + 1) * r, src.shape[-1]))
                else:
                    r = dst.shape[-2]
                    v = ttnn.slice(src, (0, 0, sl.i * r, 0), (1, 1, (sl.i + 1) * r, src.shape[-1]))
                ttnn.copy(v, dst)


def vbody():
    lg = vt.forward()
    if os.environ.get("MS_NOCTX", "0") == "1":   # debug: no drafter ops in the verify trace
        return lg, [None] * S
    if DPAGE and globals().get("DP") is not None and DP.pk:   # after the verify (a page unpack in front of the decode
        DP.unpack(("ints", "cidxu", "trigr", "cselr"))           # prefetch request hung the 64-row kv2 pass)
    tps = []
    for sl in slots:
        taps = [ttnn.pad(vt.rows_of(t, sl.i), [(0, 0), (0, 0), (0, 32 - M), (0, 0)], 0.0) for t in vt.taps_dev]
        tp = ttnn.concat([t if t.dtype == ttnn.bfloat16 else ttnn.typecast(t, ttnn.bfloat16) for t in taps], dim=1)
        bind_dr(sl)
        dr.inp["taps"] = tp
        dr._unpack(False)
        dr._ctx_kv()
        unbind_dr(sl)
        tps.append(tp)
    return lg, tps


# phase 1: every slot's tensors and lazily built per-call buffers (eager), before any capture
dr.use_ctx = True
for sl in slots:
    bind_model(sl)
    m.reset()
    vt.seed_slot(sl.i)
    if NODR:
        continue
    bind_dr(sl)
    dr._set_inputs(dr._pack_host(Z(1), 0, 0, 1))
    dr._unpack(); dr._ctx_body(); dr._body()
    dr._set_inputs(dr._pack_host(Z(M), 0, taps=False))
    unbind_dr(sl)
bind_model(slots[0])
vt.set_inputs_ms([([0] * M, 0, 0, None)] * S)
vbody()
ttnn.synchronize_device(dev)
DSPLIT = EP and os.environ.get("MS_DSPLIT", "1") == "1"   # the drafter's LM head + Markov steps split over the cards
if DSPLIT and DB:
    from ink_dspark_epms import DraftMSEP
    dm = DraftMSEP(dr, slots, D, DREF)
else:
    dm = DraftMS(dr, slots, D) if DB else None   # before any capture (its constants are persistent)
DP = None
if DPAGE:
    DP = DrPage()
    for sl in slots:
        DP.put(sl, dr._pack_host(Z(1), 0, 0, 1))
        DP.put(sl, dr._pack_host(Z(M), 0, taps=False))
    DP.alloc()
    DP.unpack()   # eager once: the slice / copy programs compiled before any capture
    ttnn.synchronize_device(dev)
# phase 2: ONE verify trace for all slots, a draft trace per slot
for sl in slots:
    vt.seed_slot(sl.i)
with keep():
    TV = ttnn.begin_trace_capture(dev, cq_id=0)
    LG, TPS = vbody()
    ttnn.end_trace_capture(dev, TV, cq_id=0)
for sl in (slots if TPS[0] is not None else []):
    bind_dr(sl)
    dr.inp["taps"] = TPS[sl.i]
    dr._unpack(); dr._frnn(); dr._body()
    ttnn.synchronize_device(dev)
    with keep():
        sl.TD = ttnn.begin_trace_capture(dev, cq_id=0)
        dr._unpack(); dr._frnn(); dr._body()
        ttnn.end_trace_capture(dev, sl.TD, cq_id=0)
    ttnn.synchronize_device(dev)
    unbind_dr(sl)
if DB and DPAGE:
    _dmb = dm.body

    def _body_page():
        DP.unpack()
        _dmb()
    dm.body = _body_page
if DB:
    for sl in slots:
        bind_dr(sl)
        dr.inp["taps"] = TPS[sl.i]
        unbind_dr(sl)
    dm.body()
    ttnn.synchronize_device(dev)
    with keep():
        TDB = ttnn.begin_trace_capture(dev, cq_id=0)
        dm.body()
        ttnn.end_trace_capture(dev, TDB, cq_id=0)
    ttnn.synchronize_device(dev)
print(f"MS2 setup 1 card, S={S} slots, d={D} (M={M}, {S * M} rows per pass): traces captured", flush=True)


PROF = os.environ.get("MS_PROF", "0") == "1"
TP = {}


def _t(k, t0):
    if PROF:
        TP[k] = TP.get(k, 0.0) + time.perf_counter() - t0
    return time.perf_counter()


def vpass_all(per):
    """per: S tuples (tokens, p, c_prev, p_prev) -> S lists of M tokens (one replay)."""
    t = time.perf_counter()
    vt.set_inputs_ms(per)
    t = _t("host: verify inputs", t)
    if DPAGE:
        for sl, (_, p, _, _) in zip(slots, per):
            DP.put(sl, dr._pack_host(Z(M), p, taps=False))
        DP.upload(("ints", "cidxu", "trigr", "cselr"))
    else:
        for sl, (_, p, _, _) in (zip(slots, per) if not NODR else []):
            bind_dr(sl)
            dr._set_inputs(dr._pack_host(Z(M), p, taps=False))
            unbind_dr(sl)
    t = _t("host: drafter-context inputs", t)
    ttnn.execute_trace(dev, TV, cq_id=0, blocking=False)
    if PROF:
        ttnn.synchronize_device(dev)
    t = _t("device: verify replay", t)
    out = vt.tokens_ms()
    _t("host: token read", t)
    if os.environ.get("MS_TRACEIO") and globals().setdefault("_nio", [0])[0] < 10:
        _nio[0] += 1
        print(f"MSIO in {per[0]} out {out[0]}", flush=True)
    return out


def draft(sl, c, pos_c, anchor, p):
    bind_dr(sl)
    dr._set_inputs(dr._pack_host(Z(c), pos_c, anchor, p, taps=False))
    ttnn.execute_trace(dev, sl.TD, cq_id=0, blocking=False)
    if EP:   # card-0 reads are not ordered after a non-blocking mesh replay
        ttnn.synchronize_device(dev)
    r = [int(v) for v in ttnn.to_torch(dr.amax_all).reshape(8, 16)[:7, 1].tolist()][:D]
    unbind_dr(sl)
    return r


class Stream:
    def __init__(self, name, ids, n_new, stop_eos):
        self.name, self.ids, self.n_new, self.stop = name, ids, n_new, stop_eos
        self.p, self.c_prev, self.p_prev = 0, 0, None
        self.gen, self.acc, self.phase = [], [], "prefill"
        self.t_first = self.t_done = None


def start(st, sl):
    st.t_start = time.perf_counter()
    bind_model(sl)
    m.reset()
    st.slot = sl
    if PFADMIT and len(st.ids) - 1 >= PFMIN:
        if PFCH:   # the chunk scheduler: one prefill chunk per tick (run loop), the slot idles meanwhile
            st.phase, st.pf_pos = "pfq", 0
            PFQ.append(st)
            return
        admit_prefill(st, sl)
        return
    vt.seed_slot(sl.i)


PFCH = os.environ.get("MS_PFCHUNK", "0") == "1"   # off: a reused slot diverges with the chunk scheduler on the final tree (8 live, 9 requests, 17.0k)
PFQ = []


def pf_tick():
    """the chunk scheduler: one prefill chunk of the oldest queued prompt (the others wait), its drafter context rows;
    when the prompt is done the stream goes to 'prefill' at p = n0 (its last token in this tick's verify pass)."""
    if not PFQ:
        return
    st = PFQ[0]
    sl, n0, C = st.slot, len(st.ids) - 1, int(os.environ.get("INK_PF_CHUNK", "512"))
    t = time.perf_counter()
    bind_model(sl)
    if st.pf_pos == 0:   # Prefill.__call__'s per-prompt setup
        PF._qcols, PF._zblk = {}, None
        PF._pdev, PF._ks, PF._e16 = {}, {}, None
        PF._t0 = time.time()
    m.pos = st.pf_pos
    PF.tap_out = []
    a, b = st.pf_pos, min(n0, st.pf_pos + C)
    PF.chunk(st.ids[a:b])
    F = torch.cat(PF.tap_out, 0)
    PF.tap_out = None
    ttnn.synchronize_device(dev)
    t1 = time.perf_counter()
    bind_dr(sl)
    for r in range(0, b - a, 32):
        dr._set_inputs(dr._pack_host(F[r:r + 32], a + r, taps=True))
        dr._unpack(False)
        dr._ctx_kv()
    ttnn.synchronize_device(dev)
    unbind_dr(sl)
    st.pf_pos = b
    if b >= n0:   # Prefill.__call__'s per-prompt cleanup
        PF._qcols, PF._zblk, PF.idx, PF._shm = {}, None, None, None
        PF._pdev, PF._ks, PF._e16 = {}, {}, None
        PF._rc, PF._keep, PF._stk, PF._rf = {}, [], {}, {}
        vt.seed_slot(sl.i)
        st.p, st.c_prev, st.p_prev, st.phase = n0, 0, None, "prefill"
        PFQ.pop(0)
    TP["host: admit prefill"] = TP.get("host: admit prefill", 0.0) + t1 - t
    TP["host: admit drafter ctx"] = TP.get("host: admit drafter ctx", 0.0) + time.perf_counter() - t1


def admit_prefill(st, sl):
    """the prompt but its last token by the batched prefill into the slot's caches / conv histories, the drafter
    context of those rows from the prefill's taps (32 rows per eager context step), then the last token through the
    slot's verify pass ('last', nothing pending: c_prev = 0)."""
    n0 = len(st.ids) - 1
    t = time.perf_counter()
    PF.tap_out = []
    PF(st.ids[:n0])
    PF.tap_out, F = None, torch.cat(PF.tap_out, 0)            # [n0, 4, H] bf16
    vt.seed_slot(sl.i)                                           # VerifyMS conv row buffers from the prefilled histories
    ttnn.synchronize_device(dev)
    t1 = time.perf_counter()
    bind_dr(sl)
    for a in range(0, n0, 32):
        dr._set_inputs(dr._pack_host(F[a:a + 32], a, taps=True))
        dr._unpack(False)
        dr._ctx_kv()
    ttnn.synchronize_device(dev)
    unbind_dr(sl)
    TP["host: admit prefill"] = TP.get("host: admit prefill", 0.0) + t1 - t
    TP["host: admit drafter ctx"] = TP.get("host: admit drafter ctx", 0.0) + time.perf_counter() - t1
    st.p, st.c_prev, st.p_prev = n0, 0, None


def plan(st):
    """this tick's rows of a live stream: (tokens, p, c_prev, p_prev, kind)."""
    ids = st.ids
    if st.phase == "prefill":
        if len(ids) - st.p > M:
            return (ids[st.p:st.p + M], st.p, st.c_prev, st.p_prev), "chunk"
        r = len(ids) - st.p
        return (ids[st.p:] + [0] * (M - r), st.p, st.c_prev, st.p_prev), "last"
    return ([st.anchor] + st.drafts, st.p, st.c_prev, st.p_prev), "decode"


def after(st, kind, inp, out):
    toks, p, _, _ = inp
    if kind == "chunk":
        st.p_prev, st.c_prev = p, M
        st.p += M
        return
    if kind == "last":
        r = len(st.ids) - p
        st.anchor = out[r - 1]
        st.gen = [st.anchor]
        st.p_prev, st.c_prev = p, r
        st.p += r
        want_draft(st, r)
        st.phase = "decode"
        st.t_first = time.perf_counter()
        return
    c = 1
    while c < M and toks[c] == out[c - 1]:
        c += 1
    st.acc.append(c - 1)
    st.gen += out[:c]
    st.emit = getattr(st, "emit", []) + [(time.perf_counter(), c)]
    st.anchor, st.p_prev, st.c_prev = out[c - 1], p, c
    st.p += c
    if len(st.gen) >= st.n_new or (st.stop and W.EOS in out[:c]):
        st.phase = "done"
        st.t_done = time.perf_counter()
        st.gen = st.gen[:st.gen.index(W.EOS) + 1] if (st.stop and W.EOS in st.gen) else st.gen[:st.n_new]
        return
    want_draft(st, c)


def want_draft(st, c):
    if os.environ.get("MS_NODRAFT", "0") == "1":   # debug: no drafter replays (drafts = 0)
        st.drafts = [0] * D
        return
    if DB:
        st.pend = c
    else:
        st.drafts = draft(st.slot, c, st.p_prev, st.anchor, st.p)


def drafts_batched(pending):
    """one replay drafts every slot; the slots with a pending draft get their inputs first."""
    t = time.perf_counter()
    if DPAGE:
        for st in pending:
            DP.put(st.slot, dr._pack_host(Z(st.pend), st.p_prev, st.anchor, st.p, taps=False))
        DP.upload()
    else:
        for st in pending:
            bind_dr(st.slot)
            dr._set_inputs(dr._pack_host(Z(st.pend), st.p_prev, st.anchor, st.p, taps=False))
            unbind_dr(st.slot)
    t = _t("host: draft inputs", t)
    ttnn.execute_trace(dev, TDB, cq_id=0, blocking=False)
    if PROF:
        ttnn.synchronize_device(dev)
    if EP and not PROF:
        ttnn.synchronize_device(dev)
    t = _t("device: draft replay", t)
    res = dm.read()
    _t("host: draft read", t)
    for st in pending:
        st.drafts = res[st.slot.i]
        st.pend = None


def run(reqs):
    queue = list(reqs)
    free = list(slots)
    live, done = [], []
    t0 = time.perf_counter()
    ticks = 0
    while queue or live:
        while free and queue:        # admission at the tick boundary
            st = queue.pop(0)
            start(st, free.pop(0))
            live.append(st)
        pf_tick()
        by_slot = {st.slot.i: st for st in live}
        per, kinds = [], {}
        for sl in slots:
            st = by_slot.get(sl.i)
            if st is None:           # a free slot: dummy rows on its own (reset-on-admission) state
                per.append(([0] * M, 0, 0, None))
                continue
            if st.phase == "pfq":    # a prompt in the chunk scheduler: dummy rows at its next chunk's positions (the
                per.append(([0] * M, st.pf_pos, 0, None))   # chunk overwrites them; c_prev 0: nothing committed)
                continue
            inp, kind = plan(st)
            per.append(inp)
            kinds[sl.i] = (kind, inp)
        if os.environ.get("MS_TICKLOG") and ticks < 12:
            print(f"MSTICK {ticks} verify kinds {[k for k, _ in kinds.values()]}", flush=True)
        if os.environ.get("MS_TICKPOS") and (ticks % 16 == 0 or max([st.p for st in live] + [0]) >= 760):
            print(f"MSPOS tick {ticks}: positions {[st.p for st in live]}", flush=True)
        outs = vpass_all(per)
        if os.environ.get("MS_TICKLOG") and ticks < 12:
            print(f"MSTICK {ticks} verify done", flush=True)
        for i, (kind, inp) in kinds.items():
            after(by_slot[i], kind, inp, outs[i])
        if DB:
            pend = [st for st in live if getattr(st, "pend", None) is not None]
            if pend:
                for st in live:   # prefilling slots: their draft block rows go to their next positions (rewritten by the
                    if st.phase in ("prefill", "pfq") and getattr(st, "pend", None) is None:   # verify context before any read)
                        p_ = st.p if st.phase == "prefill" else st.pf_pos   # pfq: the next prefill chunk rewrites them
                        if DPAGE:
                            DP.put(st.slot, dr._pack_host(Z(1), max(p_ - 1, 0), 0, p_, taps=False))
                        else:
                            bind_dr(st.slot)
                            dr._set_inputs(dr._pack_host(Z(1), max(p_ - 1, 0), 0, p_, taps=False))
                            unbind_dr(st.slot)
                if os.environ.get("MS_TICKLOG") and ticks < 12:
                    print(f"MSTICK {ticks} draft {len(pend)}", flush=True)
                drafts_batched(pend)
                if os.environ.get("MS_TICKLOG") and ticks < 12:
                    print(f"MSTICK {ticks} draft done", flush=True)
        for st in list(live):        # finish at the tick boundary: the slot goes back
            if st.phase == "done":
                live.remove(st)
                free.append(st.slot)
                done.append(st)
        ticks += 1
    return done, time.perf_counter() - t0, ticks


def cases():
    if os.environ.get("MS_CASES"):   # the cases of a refs file: (name, prompt ids, len(ref))
        rf = json.load(open(os.environ["MS_CASES"]))
        return [(k, v["ids"], len(v["ref"])) for k, v in rf.items()]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ["INK_MODEL"])
    cs = [("sky", torch.load("/out/golden/bf16/sky.pt")["ids"].tolist(), 64)]
    code = ["Write a Python function that parses an ISO 8601 date string and returns a datetime, with unit tests using pytest.",
            "Implement a thread-safe LRU cache class in Python with get and put methods and O(1) operations. Explain briefly.",
            "Write a C function that reverses a singly linked list in place, plus a small main() that tests it."]
    for i, c in enumerate(code):
        ids = tok.apply_chat_template([{"role": "user", "content": c}], add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True, reasoning_effort="none").input_ids[0].tolist()
        cs.append((f"code{i}", ids, int(os.environ.get("SG_NCODE", "256"))))
    return cs


if MODE == "admit":   # prefill step 0.1: the admission path (prompt through the batched verify passes, M rows per tick)
    P = int(os.environ.get("MS_PN", "1024"))
    N = int(sys.argv[2]) if len(sys.argv) > 2 else S
    torch.manual_seed(0)
    for rd in range(2):
        reqs = [Stream(f"p{i}", torch.randint(1000, 150000, (P,)).tolist(), 8, False) for i in range(N)]
        done, wall, ticks = run(reqs)
        tt_ = sorted(st.t_first - st.t_start for st in done)
        print(f"MS_ADMIT round {rd}: N={N} {S}x{M} prompts {P}: TTFT {[round(x, 2) for x in tt_]} s; prefill rate "
              f"{N * P / max(tt_):.0f} tok/s all streams ({P / tt_[0]:.0f} per stream), {ticks} ticks", flush=True)
if MODE == "steady":
    # the goal's counted Phase C metric (Qwen steady.py definition): N live streams of the code prompts, 512 tokens each
    import statistics as _st
    refs = json.load(open(os.environ.get("MS_REF", "/out/spec_plain_one512.json")))
    N = int(sys.argv[2]) if len(sys.argv) > 2 else S
    NT = int(os.environ.get("MS_NTOK", "512"))
    ROUNDS = int(os.environ.get("MS_ROUNDS", "3"))
    codes = [c for c in cases() if c[0].startswith("code")]
    rs = []
    for rd in range(ROUNDS + 1):   # round 0 = warm-up (not counted)
        reqs = [Stream(f"{codes[i % 3][0]}#{i}", codes[i % 3][1], NT, False) for i in range(N)]
        t0 = time.perf_counter()
        done, wall, ticks = run(reqs)
        ws = max(st.t_first for st in done)
        we = min(st.t_done for st in done)
        win = we - ws
        tok_w = sum(sum(c for (t, c) in st.emit if ws < t <= we) for st in done)
        ntok = sum(len(st.gen) for st in done)
        bad = 0
        for st in done:
            ref = refs[st.name.split("#")[0]]["ref"][:NT]
            first = next((i for i, (a, b) in enumerate(zip(st.gen, ref)) if a != b), None if len(st.gen) == len(ref) else min(len(st.gen), len(ref)))
            bad += int(first is not None)
        acc = [1 + sum(st.acc) / max(1, len(st.acc)) for st in done]
        per = [len(st.gen) / (st.t_done - st.t_first) for st in done]
        r = dict(N=N, steady=tok_w / win if win > 0.5 else None, window_s=win, aggregate=ntok / wall, ticks=ticks,
                 per_stream=per, tokens_per_pass=acc, identical=len(done) - bad)
        print(f"MS_STEADY round {rd}{' (warm-up)' if rd == 0 else ''}: N={N} {S}x{M} d={D}: steady {r['steady'] and round(r['steady'], 1)} tok/s "
              f"(window {win:.2f} s), aggregate {r['aggregate']:.1f} tok/s, per stream {[round(x, 1) for x in per]}, "
              f"tokens/pass {[round(x, 2) for x in acc]}, identical {r['identical']}/{len(done)}", flush=True)
        if rd > 0:
            rs.append(r)
    st_ = [r["steady"] for r in rs if r["steady"]]
    print(f"MS_STEADY_SUMMARY N={N} shape {S}x{M} d={D}: steady median {_st.median(st_) if st_ else None:.1f} {[round(x, 1) for x in st_]}; "
          f"aggregate {[round(r['aggregate'], 1) for r in rs]}; per-stream median {_st.median([x for r in rs for x in r['per_stream']]):.1f}; "
          f"tokens/pass median {_st.median([x for r in rs for x in r['tokens_per_pass']]):.2f}; identical {sum(r['identical'] for r in rs)}/{N * len(rs)}", flush=True)
if MODE == "gsm":   # GSM8K on the batched path: S slots = S workers, greedy, EOS stop (spec_run's scoring)
    import re
    from tokenizers import Tokenizer
    tok_ = Tokenizer.from_file(f"{W.MD}/tokenizer.json")
    NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    qs = json.load(open(os.environ.get("SG_GSM", "/out/gsm60_ids.json")))[:NQ]

    def last_number(s_):
        mm = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", s_) or re.findall(r"(-?[\d,]*\.?\d+)", s_)
        return mm[-1].replace(",", "").rstrip(".") if mm else None
    reqs = [Stream(q["name"], q["ids"], int(os.environ.get("SG_MAXNEW", "1024")), True) for q in qs]
    done, wall, ticks = run(reqs)
    gold = {q["name"]: q["answer"] for q in qs}
    ok, ntok, accs = 0, 0, []
    for st in sorted(done, key=lambda x: x.name):
        text = tok_.decode(st.gen, skip_special_tokens=False)
        ans = text.split("<|content_text|>")[-1] if "<|content_text|>" in text else text
        pred = last_number(ans)
        try:
            good = pred is not None and abs(float(pred) - float(gold[st.name].replace(",", ""))) < 1e-6
        except ValueError:
            good = False
        ok += int(good); ntok += len(st.gen); accs += st.acc
        print(f"MSG {st.name}: {'OK ' if good else 'BAD'} pred {pred} gold {gold[st.name]} {len(st.gen)} tok", flush=True)
    print(f"MS_GSM_SCORE {ok}/{len(qs)} S={S} d={D} EP={EP or 1}: mean accepted {sum(accs) / max(1, len(accs)):.2f}, "
          f"{ntok} tokens in {wall:.1f} s = {ntok / wall:.1f} tok/s aggregate, {ticks} ticks", flush=True)
if MODE == "lossless":
    refs = json.load(open(os.environ.get("MS_REF", "/out/spec_plain_one.json")))
    only = [x for x in os.environ.get("MS_ONLY", "").split(",") if x]
    reqs = [Stream(n, ids, k, False) for n, ids, k in cases() if not only or n in only]
    rep = int(os.environ.get("MS_REP", "1"))
    reqs = [Stream(f"{r.name}#{j}", r.ids, r.n_new, False) for j in range(rep) for r in reqs]
    done, wall, ticks = run(reqs)
    bad = 0
    for st in sorted(done, key=lambda x: x.name):
        ref = refs[st.name.split("#")[0]]["ref"][:st.n_new]
        first = next((i for i, (a, b) in enumerate(zip(st.gen, ref)) if a != b), None if len(st.gen) == len(ref) else min(len(st.gen), len(ref)))
        bad += int(first is not None)
        dt = st.t_done - st.t_first
        print(f"MS {st.name}: slot {st.slot.i}, {len(st.gen)} tokens, {len(st.acc)} passes, mean accepted "
              f"{sum(st.acc) / max(1, len(st.acc)):.2f} of {D}, {len(st.gen) / dt:.1f} tok/s while live: "
              f"{'IDENTICAL' if first is None else f'DIFF at token {first}: got {st.gen[max(0, first - 2):first + 6]} ref {ref[max(0, first - 2):first + 6]}'}", flush=True)
    ntok = sum(len(st.gen) for st in done)
    if PROF:
        print("MS_PROF per tick ms: " + ", ".join(f"{k} {v / ticks * 1e3:.2f}" for k, v in TP.items()) +
              f"; wall {wall / ticks * 1e3:.2f}", flush=True)
    print(f"MS2_LOSSLESS S={S} d={D}: {len(done) - bad}/{len(done)} identical -> {'OK' if bad == 0 else 'BAD'}; "
          f"{ntok} tokens in {wall:.2f} s wall incl. prompts = {ntok / wall:.1f} tok/s aggregate, {ticks} ticks", flush=True)
ttnn.release_trace(dev, TV)
if DB:
    ttnn.release_trace(dev, TDB)
for sl in slots:
    if hasattr(sl, "TD"):
        ttnn.release_trace(dev, sl.TD)
close_mesh(dev)
print("MS_DONE", flush=True)
