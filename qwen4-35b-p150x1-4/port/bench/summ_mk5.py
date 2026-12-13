# mk5 summary: median wall ms (128 traced steps, halves), phase medians, token stream, optional compare to another run.
# usage: python3 summ_mk5.py <name> [<ref name>]
import json, sys, statistics as st
R = "/mnt/nvme/qwen4-cache/trace/"
def load(n):
    for f in ("meta_traced.json", "meta_eager.json"):
        try:
            return json.load(open(R + n + "/" + f)), f
        except FileNotFoundError:
            pass
    raise SystemExit(f"no meta for {n}")
def summ(n):
    d, f = load(n)
    w = [s["wall_ms"] for s in d["steps"]]
    h = len(w) // 2
    ph = {}
    for s in d["steps"]:
        for k, v in s.get("tm_ms", {}).items():
            ph.setdefault(k, []).append(v)
    print(f"== {n} ({f}): steps {len(w)}, median {st.median(w):.2f} ms (halves {st.median(w[:h]):.2f} / {st.median(w[h:]):.2f}), "
          f"efficiency {6.51/st.median(w)*100:.1f} %")
    print("   phases (median ms): " + ", ".join(f"{k} {st.median(v):.2f}" for k, v in sorted(ph.items())))
    for k in ("pcc", "PCC", "pcc_mean", "gsm", "tokens_eager"):
        if k in d:
            print(f"   {k}: {str(d[k])[:200]}")
    return d
d = summ(sys.argv[1])
print("   tokens[:16]", d["tokens"][:16])
if len(sys.argv) > 2:
    r, _ = load(sys.argv[2])
    a, b = d["tokens"], r["tokens"]
    for off in (0, 2):
        m = sum(1 for i in range(min(len(a), len(b) - off)) if a[i] == b[i + off])
        print(f"   vs {sys.argv[2]} offset {off}: {m}/{min(len(a), len(b)-off)} identical")
