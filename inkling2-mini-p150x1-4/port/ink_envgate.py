"""ink2 S119: the approved prefill gate (Sebastian, 24 Nov), as a check for pf_gate.py / cmp_cpuref.py.
Per visit and quantity, the device vs the quantized fp32 reference (/out/golden/qfp32) must reach
  PCC >= envelope - margin (0.01), envelope = the CPU bf16-vs-fp32 PCC at that visit (cpu_envelope.py, envelope_<name>.json);
sky (no envelope file): PCC >= 0.997 everywhere. Quantities: hidden (visits 0..46; 47 has no CPU record), final (the final
norm row), K, V, k, v, attn, mlp (conv histories)."""
import json, os

REF = os.environ.get("PG_REF", "/out/golden/qfp32")
FLOOR = {"sky": 0.997}
# Sebastian, 24 Nov (narrowed): the envelope GATES only hidden / K / V on gsm1k; everything else (conv histories, final,
# long_window, sky per visit) is REPORTED, not gated. Hard gates elsewhere: per kernel bitwise or >= 0.999 vs the op
# chain; sky 16/16, GSM8K-60 >= 57, NIAH 20/20. Override with ENVGATE="<prompt>:<q>,<q>;..." if ever needed.
GATED = {"gsm1k": {"hidden", "K", "V"}}
if os.environ.get("ENVGATE"):
    GATED = {k: set(v.split(",")) for k, v in (x.split(":") for x in os.environ["ENVGATE"].split(";") if x)}


def gated(name, q):
    return q in GATED.get(name, set())


def envelope(name):
    p = os.path.join(REF, f"envelope_{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def limits(name, q, nvis=48):
    """per-visit lower limits for quantity q (None where not gated)."""
    e = envelope(name)
    if e is None:
        f = FLOOR.get(name, 0.999)
        return [f] * nvis if q != "final" else f
    m = e.get("margin", 0.01)
    if q == "final":
        return e["final"] - m
    return [None if x is None else x - m for x in e[q]]


def check(name, q, pccs):
    """pccs: per-visit PCC list (index = visit; None / nan skipped) or a float for 'final'. Returns (ok, message)."""
    lim = limits(name, q, len(pccs) if isinstance(pccs, list) else 48)
    tag = "" if gated(name, q) else " [reported, not gated]"
    if q == "final":
        ok = pccs >= lim
        return ok or not gated(name, q), f"{q} {pccs:.4f} >= {lim:.4f}: {'OK' if ok else 'BELOW'}{tag}"
    bad = [(v, p, l) for v, (p, l) in enumerate(zip(pccs, lim)) if l is not None and p is not None and p == p and p < l]
    worst = min(((p - l, v, p, l) for v, (p, l) in enumerate(zip(pccs, lim)) if l is not None and p is not None and p == p),
                default=None)
    msg = f"{q}: {len(bad)} visits below the envelope" + (f" (first visit {bad[0][0]}: {bad[0][1]:.4f} < {bad[0][2]:.4f})" if bad else "")
    if worst is not None:
        msg += f"; closest visit {worst[1]}: {worst[2]:.4f} vs limit {worst[3]:.4f}"
    return (not bad) or not gated(name, q), msg + tag


def check_pairs(name, pc, pairs):
    """pf_gate.py form: pc[i] = PCC of record pairs[i] = (record, golden index); record r < 47 = visit r, (48, 48) = final."""
    hid = [None] * 48
    fin = None
    for p, (r, _) in zip(pc, pairs):
        if r < 47:
            hid[r] = p
        elif r == 48:
            fin = p
    ok1, m1 = check(name, "hidden", hid)
    ok2, m2 = (True, "final: not given") if fin is None else check(name, "final", fin)
    return ok1 and ok2, m1 + "; " + m2
