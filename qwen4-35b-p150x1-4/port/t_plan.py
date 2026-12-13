# flash1: host block plan of BlockMoE, old vs counting-sort version: identical outputs + time per layer (no card).
import time
import numpy as np
E, K, ND, BLK, PIECE, C, S = 512, 10, 2, 64, 32, 8192, 162


def plan_old(idx, w, slot_of, rpos):
    t_all = np.repeat(np.arange(C), K); e_all = idx.reshape(-1); r_all = np.tile(np.arange(K), C); w_all = w.reshape(-1)
    own = e_all % ND
    lay = []
    for c in range(ND):
        m_ = own == c
        t_, e_, r_, w_ = t_all[m_], e_all[m_], r_all[m_], w_all[m_]
        sl = slot_of[c, e_]; res = sl >= 0
        key = np.where(res, sl, S + rpos[c, e_])
        o = np.argsort(key, kind="stable")
        t_, key, r_, w_, res = t_[o], key[o], r_[o], w_[o], res[o]
        uk, first, cnt = np.unique(key, return_index=True, return_counts=True)
        nb = (cnt + BLK - 1) // BLK
        lay.append((t_, key, r_, w_, res, uk, first, cnt, nb))
    rup = lambda v: -(-v // PIECE) * PIECE
    B0 = rup(max(int(l[8][l[5] < S].sum()) for l in lay)); B1 = rup(max(int(l[8][l[5] >= S].sum()) for l in lay)); NB = B0 + B1
    out = []
    for c, (t_, key, r_, w_, res, uk, first, cnt, nb) in enumerate(lay):
        gi = np.full(NB * BLK, C, np.int64)
        isr = uk < S
        bstart = np.zeros(len(uk), np.int64)
        if isr.any():
            bstart[isr] = np.concatenate([[0], np.cumsum(nb[isr])[:-1]])
        if (~isr).any():
            bstart[~isr] = B0 + np.concatenate([[0], np.cumsum(nb[~isr])[:-1]])
        ge = np.repeat(np.arange(len(uk)), cnt)
        row = bstart[ge] * BLK + (np.arange(len(t_)) - first[ge])
        gi[row] = t_
        a = np.zeros(max(B0, 1), np.int64); g = np.zeros(max(B1, 1), np.int64)
        if isr.any():
            a[: int(nb[isr].sum())] = np.repeat(uk[isr], nb[isr])
        if (~isr).any():
            g[: int(nb[~isr].sum())] = np.repeat(uk[~isr] - S, nb[~isr])
        back = np.full((K, C), NB * BLK, np.int64); back[r_, t_] = row
        wk = np.zeros((C, K), np.float32); wk[t_, r_] = w_
        out.append((gi.astype(np.int32), a.astype(np.int32), g.astype(np.int32), back.astype(np.int32), wk))
    return B0, B1, out


def plan_new(idx, w, slot_of, rpos):
    """Counting sort over the (< 512) keys: same stable order, no argsort / unique."""
    NKEY = E // ND + 32
    e_all = idx.reshape(-1); w_all = w.reshape(-1)
    pair = np.arange(C * K, dtype=np.int64)
    own = e_all & 1
    lay = []
    for c in range(ND):
        sel = np.flatnonzero(own == c)
        e_ = e_all[sel]
        sl = slot_of[c, e_]
        key = np.where(sl >= 0, sl, S + rpos[c, e_])
        cnt = np.bincount(key, minlength=NKEY)
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        o = np.argsort(key, kind="stable") if False else None
        # stable counting sort: position = start[key] + rank among equal keys (in pair order)
        order = np.empty(len(key), np.int64)
        # rank among equal keys: argsort stable is the reference; for speed use lexsort-free approach via cumcount
        srt = np.argsort(key, kind="stable")
        order = srt
        lay.append((sel[order], key[order], cnt, start))
    raise NotImplementedError


def plan_fast(idx, w, slot_of, rpos):
    """Same outputs as plan_old; argsort on int32 keys, cumulative counts instead of np.unique, int32 throughout."""
    e_all = idx.reshape(-1).astype(np.int32); w_all = w.reshape(-1)
    own = e_all & 1
    lay = []
    for c in range(ND):
        sel = np.flatnonzero(own == c).astype(np.int32)                  # pair ids p = t * K + r
        e_ = e_all[sel]
        sl = slot_of[c, e_]
        key = np.where(sl >= 0, sl, S + rpos[c, e_]).astype(np.int32)
        o = np.argsort(key, kind="stable")
        p = sel[o]; key = key[o]
        cnt = np.bincount(key, minlength=E)
        uk = np.flatnonzero(cnt).astype(np.int32)
        cu = cnt[uk]
        first = np.concatenate([[0], np.cumsum(cu)[:-1]])
        nb = (cu + BLK - 1) // BLK
        lay.append((p, uk, cu, first, nb))
    rup = lambda v: -(-v // PIECE) * PIECE
    B0 = rup(max(int(l[4][l[1] < S].sum()) for l in lay)); B1 = rup(max(int(l[4][l[1] >= S].sum()) for l in lay)); NB = B0 + B1
    out = []
    for c, (p, uk, cu, first, nb) in enumerate(lay):
        isr = uk < S
        nbr, nbg = nb[isr], nb[~isr]
        bstart = np.empty(len(uk), np.int64)
        bstart[isr] = np.cumsum(nbr) - nbr
        bstart[~isr] = B0 + np.cumsum(nbg) - nbg
        ge = np.repeat(np.arange(len(uk)), cu)
        row = (bstart[ge] * BLK + (np.arange(len(p)) - first[ge])).astype(np.int32)
        t_ = p // K; r_ = p - t_ * K
        gi = np.full(NB * BLK, C, np.int32); gi[row] = t_
        a = np.zeros(max(B0, 1), np.int32); g = np.zeros(max(B1, 1), np.int32)
        a[: int(nbr.sum())] = np.repeat(uk[isr], nbr)
        g[: int(nbg.sum())] = np.repeat(uk[~isr] - S, nbg)
        back = np.full((K, C), NB * BLK, np.int32); back[r_, t_] = row
        wk = np.zeros((C, K), np.float32); wk[t_, r_] = w_all[p]
        out.append((gi, a, g, back, wk))
    return B0, B1, out


rng = np.random.default_rng(0)
pop = rng.random(E) ** 3 + 0.01; pop /= pop.sum()
idx = np.stack([rng.choice(E, K, replace=False, p=pop) for _ in range(C)])
w = rng.random((C, K)).astype(np.float32)
slot_of = np.full((ND, E), -1, np.int64); rpos = np.full((ND, E), -1, np.int64)
for c in range(ND):
    own = np.arange(c, E, ND); perm = rng.permutation(own)
    slot_of[c, perm[:S]] = np.arange(S); rpos[c, perm[S:]] = np.arange(len(own) - S)
A = plan_old(idx, w, slot_of, rpos); B = plan_fast(idx, w, slot_of, rpos)
same = A[0] == B[0] and A[1] == B[1] and all(all(np.array_equal(x, y) for x, y in zip(a, b)) for a, b in zip(A[2], B[2]))
print("identical:", same)
for f in (plan_old, plan_fast):
    t0 = time.time()
    for _ in range(10):
        f(idx, w, slot_of, rpos)
    print(f.__name__, f"{(time.time() - t0) / 10 * 1e3:.1f} ms per layer")
print("PLAN_DONE")
