# stk gate compare (host, numpy only). Usage: python3 stk_gate_compare.py <CFG_A> <CFG_B>  (names as in stk_gate.py)
# Reads /out/stk_gate/<name>_eager.npz and _traced.npz. Reports: layer PCC (B vs A, per decode step and layer, from
# the eager runs), first token divergence (B vs A), and eager vs traced token identity for each config present.
import os, sys
import numpy as np

D = "/out/stk_gate"


def load(name, mode):
    p = f"{D}/{name}_{mode}.npz"
    if not os.path.exists(p):
        return None
    return np.load(p)


def pcc(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-30))


def first_div(x, y):
    n = min(len(x), len(y))
    for i in range(n):
        if x[i] != y[i]:
            return i
    return None if len(x) == len(y) else n


def main():
    A, B = sys.argv[1], sys.argv[2]
    ea, eb = load(A, "eager"), load(B, "eager")
    if ea is None or eb is None:
        print("missing eager npz:", A, ea is not None, B, eb is not None)
        return
    ta, tb = ea["tokens"], eb["tokens"]
    d = first_div(ta.tolist(), tb.tolist())
    print(f"tokens {A} vs {B}: {len(ta)} steps, first divergence = {'none' if d is None else d}")
    HA, HB = ea["H"], eb["H"]
    n = min(len(HA), len(HB))
    P = np.array([[pcc(HB[s, L], HA[s, L]) for L in range(HA.shape[1])] for s in range(n)])
    print(f"layer PCC {B} vs {A} over {n} steps x {P.shape[1]} layers: min {P.min():.6f}, mean {P.mean():.6f}")
    print("  worst steps (step, min over layers):", [(int(s), round(float(P[s].min()), 6)) for s in np.argsort(P.min(1))[:5]])
    print("  worst layers (layer, min over steps):", [(int(L), round(float(P[:, L].min()), 6))
                                                     for L in np.argsort(P.min(0))[:5]])
    print("  step 0 per layer:", [round(float(x), 5) for x in P[0]])
    for name in (A, B):
        tr = load(name, "traced")
        if tr is not None:
            e = load(name, "eager")
            d2 = first_div(e["tokens"].tolist(), tr["tokens"].tolist())
            print(f"eager vs traced {name}: first divergence = {'none' if d2 is None else d2}")


if __name__ == "__main__":
    main()
