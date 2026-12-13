"""bsfp4 ("block-scale FP4"): Inkling-2-Mini NVFP4 experts kept in DRAM as the checkpoint's 4-bit E2M1 codes + E4M3
block scales (+ the per-expert tensor scale), decoded on the card (ExpertMM4, kernels/emm4_*).

Layout per layer and projection (gate_up: K = H, N = 2I de-interleaved like ink_w.experts; down: K = I, N = H):
  codes : uint32 rows of BT*512 bytes, row = (e * NT + n) * NB + block; a 512-byte tile = E2M1 codes of K rows
          32kt..32kt+31 x N cols 32n..32n+31 in the Bfp4 mantissa layout (face-major, low nibble first), -0 -> +0
  scales: uint32 rows of SPG bytes, row = e * NT + n: the FP8 scale tile image (octet o: row = group within the 16 K
          tiles, col = n) up to the last used byte, then g = amax / denom as bf16 hi | bf16 lo << 16 at byte GOFF.
Env: INK_BSFP4_CORES (rect "11x10"), INK_BSFP4_BT (4), INK_BSFP4_D (2), INK_BSFP4_RB (16), INK_BSFP4_ROWACT (1).
"""
import os
from dataclasses import dataclass
import numpy as np
import torch
import ttnn

import ink_w as W

KDIR = os.environ.get("INK_BSFP4_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels"))
CACHE = os.environ.get("INK_BSFP4_CACHE", "/out/cache_bsfp4")
BT = int(os.environ.get("INK_BSFP4_BT", "4"))
# bsfp4 S21: decoded E2M1 tiles packed as Bfp8_b (exact: E2M1 values are multiples of 0.5 up to 6, i.e. 3 mantissa bits
# under any shared exponent >= the block max), half the pack / unpack bytes; bitwise vs separate but no speed-up (96.1 vs 96.5 us): off, INK_BSFP4_DEC=bf8 = on
DECF, DECB = (ttnn.bfloat16, 2048) if os.environ.get("INK_BSFP4_DEC", "bf16") == "bf16" else (ttnn.bfloat8_b, 1088)
SLOTSYNC = os.environ.get("INK_BSFP4_SLOTSYNC", "")   # ink-ep: fused experts without the global barrier (per-slot counters, balanced); default on for 1 card, =1 forces it on a mesh, =0 off
NOCACHE = os.environ.get("INK_BSFP4_NOCACHE", "0") == "1"   # bsfp4: pack without writing the tensor cache (e.g. SWAP=0 trials, NVMe at 89 %)
SWAP = os.environ.get("INK_BSFP4_SWAP", "1") == "1"  # transposed code/scale tiles: activations in srcA, exact at HiFi2


@dataclass
class BsW:
    codes: object
    scales: object
    K: int
    N: int
    spg: int
    goff: int

    @property
    def KT(self):
        return self.K // 32

    @property
    def NT(self):
        return self.N // 32


def s_layout(KT, swap=None):
    """scale page = [used prefix of the FP8 scale tile image, rounded up to 64 B][g block: the word bf16 hi | lo << 16
    32 times = rows 0-3 of face 0 of the job's g tile, read by NOC straight into it].
    returns (prefix bytes, g offset, page bytes)."""
    swap = SWAP if swap is None else swap
    NSO = (KT + 15) // 16
    used = 2 * (KT - 16 * (NSO - 1))                # groups in the last scale tile
    if swap:   # transposed: groups are columns (faces 0 / 2 hold columns 0-15)
        last = 768 if used <= 16 else 1024
    else:
        last = 256 + used * 16 if used <= 16 else 768 + (used - 16) * 16
    ext = ((NSO - 1) * 1024 + last + 63) // 64 * 64
    return ext, ext, ext + 128


def _face(t):  # [..., 32, 32] -> [..., 1024] face-major
    s = t.shape[:-2]
    return t.reshape(*s, 2, 16, 2, 16).swapaxes(-3, -2).reshape(*s, 1024)


def is_nvfp4(layer):
    return (f"model.llm.layers.{layer}.mlp.experts.w13_weight_amax") in W.f().keys()


def pack(layer, which, e0=0, e1=None, nsel=None, ksel=None):
    """numpy (codes [E', NT, KT, 512] uint8, scales [E', NT, SPG] uint8) for experts e0..e1 of `which` (gu | dn).
    nsel: output rows (after the gate/up de-interleave), ksel: input columns (multiples of 16 blocks); -1 = zero pad."""
    p = f"model.llm.layers.{layer}.mlp.experts." + ("w13" if which == "gu" else "w2")
    fh = W.f()
    e1 = W.E if e1 is None else e1
    w = fh.get_slice(p + "_weight")[e0:e1].numpy()                        # [E', rows, K/2] uint8
    sc = fh.get_slice(p + "_weight_scale")[e0:e1].view(torch.uint8).numpy()  # [E', rows, K/16] E4M3 bytes
    am = fh.get_tensor(p + "_weight_amax")[e0:e1].float()
    dn = fh.get_tensor(p + "_weight_outer_scale_denominator").float()
    g = (am / dn).float()
    E_, R, KB = w.shape
    K = KB * 2
    N = R
    if which == "gu":   # de-interleave: our n < I = gate row 2n, n >= I = up row 2(n - I) + 1
        I = R // 2
        rowmap = np.concatenate([np.arange(I) * 2, np.arange(I) * 2 + 1])
        w = w[:, rowmap]; sc = sc[:, rowmap]
    if nsel is not None or ksel is not None:  # shard / pad: one zero row / block appended, indexed by -1
        nsel = np.arange(N) if nsel is None else np.asarray(nsel)
        ksel = np.arange(K) if ksel is None else np.asarray(ksel)
        kb = ksel[::16]
        assert np.all((kb == -1) | (kb % 16 == 0)) and len(ksel) % 128 == 0
        w = np.concatenate([w, np.zeros((E_, 1, KB), np.uint8)], 1)[:, nsel]
        sc = np.concatenate([sc, np.zeros((E_, 1, sc.shape[2]), np.uint8)], 1)[:, nsel]
        bsel = np.where(kb >= 0, kb // 16, sc.shape[2])
        sc = np.concatenate([sc, np.zeros((E_, sc.shape[1], 1), np.uint8)], 2)[:, :, bsel]
        wsel = np.repeat(np.where(kb >= 0, kb // 2, KB), 8) + np.tile(np.arange(8), len(kb)) * (kb >= 0).repeat(8)
        w = np.concatenate([w, np.zeros((E_, w.shape[1], 8), np.uint8)], 2)[:, :, np.where(np.repeat(kb, 8) >= 0, wsel, KB)]
        N, K = len(nsel), len(ksel)
        KB = K // 2
    KT, NT = K // 32, N // 32
    nib = np.empty((E_, N, K), np.uint8)
    nib[..., 0::2] = w & 15
    nib[..., 1::2] = w >> 4
    nib[nib == 8] = 0                                                      # -0 -> +0 (the Bfp4 unpacker reads -0 as -inf)
    t = nib.reshape(E_, NT, 32, KT, 32).transpose(0, 1, 3, 2, 4) if SWAP else nib.reshape(E_, NT, 32, KT, 32).transpose(0, 1, 3, 4, 2)  # [E', NT, KT, n, k] / [.., k, n]
    fo = _face(np.ascontiguousarray(t))                                    # [E', NT, KT, 1024]
    codes = (fo[..., 0::2] | (fo[..., 1::2] << 4)).astype(np.uint8)
    NSO = (KT + 15) // 16
    ext, goff, spg = s_layout(KT)
    simg = np.zeros((E_, NT, NSO * 32, 32), np.uint8)
    simg[:, :, :2 * KT] = sc.reshape(E_, NT, 32, 2 * KT).transpose(0, 1, 3, 2)
    simg = simg.reshape(E_, NT, NSO, 32, 32)
    if SWAP:
        simg = np.ascontiguousarray(simg.swapaxes(-1, -2))
    simg = _face(simg).reshape(E_, NT, NSO * 1024)
    scales = np.zeros((E_, NT, spg), np.uint8)
    scales[..., :ext] = simg[..., :ext]
    ghi = g.bfloat16()
    glo = (g - ghi.float()).bfloat16()
    gw = (ghi.view(torch.int16).numpy().astype(np.uint32) & 0xFFFF) | ((glo.view(torch.int16).numpy().astype(np.uint32) & 0xFFFF) << 16)
    scales[..., goff:goff + 128] = np.repeat(gw.astype(np.uint32).reshape(E_, 1, 1), 32, axis=2).view(np.uint8).reshape(E_, 1, 128)
    return codes, scales, K, N


def load_tp(mesh, n, layer, which, IL, ILP, KP):
    """BsW sharded over n cards along the expert intermediate dim (ink_tp layout): card c holds gate cols
    c*IL..(c+1)*IL padded to ILP, then the up cols likewise (gate_up), or down input rows c*IL.. padded to KP."""
    os.makedirs(CACHE, exist_ok=True)
    if which == "gu":
        K, N = W.H, 2 * ILP
    else:
        K, N = KP, W.H
    KT, NT = K // 32, N // 32
    NB = KT // BT
    ext, goff, spg = s_layout(KT)
    sw = ".t" if SWAP else ""
    tag = f"tp{n}.{ILP}.{KP}"
    fc, fs = f"{CACHE}/l{layer}.{which}{sw}.{tag}.bt{BT}.codes", f"{CACHE}/l{layer}.{which}{sw}.{tag}.g128.scales"
    mapper = ttnn.ShardTensorToMesh(mesh, dim=0)
    have = all(os.path.exists(f"{f}_dtype_UINT32_layout_ROW_MAJOR.tensorbin") for f in (fc, fs))
    if have:
        ct = ttnn.as_tensor(torch.zeros(1, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG, cache_file_name=fc, mesh_mapper=mapper)
        st = ttnn.as_tensor(torch.zeros(1, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG, cache_file_name=fs, mesh_mapper=mapper)
        return BsW(ct, st, K, N, spg, goff)
    cparts, sparts = [], []
    for c in range(n):
        pad = lambda v, m: np.concatenate([v, -np.ones(m - len(v), np.int64)])  # noqa: E731
        if which == "gu":
            nsel = np.concatenate([pad(np.arange(c * IL, (c + 1) * IL), ILP), pad(W.I + np.arange(c * IL, (c + 1) * IL), ILP)])
            ksel = None
        else:
            nsel, ksel = None, pad(np.arange(c * IL, (c + 1) * IL), KP)
        cs, ss = [], []
        for e0 in range(0, W.E, 16):
            cc, sc, K_, N_ = pack(layer, which, e0, e0 + 16, nsel, ksel)
            assert (K_, N_) == (K, N), (K_, N_, K, N)
            cs.append(cc); ss.append(sc)
        cparts.append(np.concatenate(cs).reshape(1, W.E * NT * NB, BT * 512))
        sparts.append(np.concatenate(ss).reshape(1, W.E * NT, spg))
    ctt = torch.from_numpy(np.ascontiguousarray(np.concatenate(cparts)).view(np.int32).reshape(n, 1, W.E * NT * NB, BT * 128))
    stt = torch.from_numpy(np.ascontiguousarray(np.concatenate(sparts)).view(np.int32).reshape(n, 1, W.E * NT, spg // 4))
    ct = ttnn.as_tensor(ctt, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        cache_file_name=(None if NOCACHE else fc), mesh_mapper=mapper)
    st = ttnn.as_tensor(stt, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        cache_file_name=(None if NOCACHE else fs), mesh_mapper=mapper)
    return BsW(ct, st, K, N, spg, goff)


def load(dev, layer, which):
    """BsW for a layer's projection, through the tensor cache in CACHE."""
    os.makedirs(CACHE, exist_ok=True)
    K, N = (W.H, 2 * W.I) if which == "gu" else (W.I, W.H)
    KT, NT = K // 32, N // 32
    NB = KT // BT
    ext, goff, spg = s_layout(KT)
    sw = ".t" if SWAP else ""
    fc, fs = f"{CACHE}/l{layer}.{which}{sw}.bt{BT}.codes", f"{CACHE}/l{layer}.{which}{sw}.g128.scales"
    have = all(os.path.exists(f"{f}_dtype_UINT32_layout_ROW_MAJOR.tensorbin") for f in (fc, fs))
    if have:
        ct = ttnn.as_tensor(torch.zeros(1, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG, cache_file_name=fc)
        st = ttnn.as_tensor(torch.zeros(1, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG, cache_file_name=fs)
    else:
        cs, ss = [], []
        for e0 in range(0, W.E, 16):
            c, s, K_, N_ = pack(layer, which, e0, e0 + 16)
            assert (K_, N_) == (K, N)
            cs.append(c); ss.append(s)
        codes = np.concatenate(cs); scales = np.concatenate(ss)
        ctt = torch.from_numpy(np.ascontiguousarray(codes).view(np.int32).reshape(1, 1, W.E * NT * NB, BT * 128))
        stt = torch.from_numpy(np.ascontiguousarray(scales).view(np.int32).reshape(1, 1, W.E * NT, spg // 4))
        ct = ttnn.as_tensor(ctt, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            cache_file_name=(None if NOCACHE else fc))
        st = ttnn.as_tensor(stt, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            cache_file_name=(None if NOCACHE else fs))
    return BsW(ct, st, K, N, spg, goff)


class ExpertMM4:
    """out[j] = A_j @ W[ids[j]] for the k routed slots, W a BsW (ids uint16 ROW_MAJOR [1,1,1,k] on the card)."""

    def __init__(self, mesh, rect=None, D=None, RB=None):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        r = rect or os.environ.get("INK_BSFP4_CORES", f"{g.x}x{g.y}")
        self.w, self.h = (int(v) for v in r.split("x"))
        self.cores = [ttnn.CoreCoord(i % self.w, i // self.w) for i in range(self.w * self.h)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.w - 1, self.h - 1))])
        self.D = D or int(os.environ.get("INK_BSFP4_D", "2"))
        self.RB = RB or int(os.environ.get("INK_BSFP4_RB", "16"))   # ink-ep: 16 (was 8): -0.14 ms/token with BS_ROWACT
        self.defs = [((d.split("=") + ["1"])[0], (d.split("=") + ["1"])[1]) for d in os.environ.get("INK_BSFP4_DEFS", "BS_SILU=1").replace("+", ",").split(",") if d]
        if os.environ.get("INK_BSFP4_ROWACT", "1") == "1" and not any(k == "BS_ROWACT" for k, _ in self.defs):
            self.defs.append(("BS_ROWACT", "1"))   # ink-ep: act on row 0 only, bitwise identical (=0 for the full-tile act)
        if DECF == ttnn.bfloat8_b and not any(k == "BS_DEC8" for k, _ in self.defs):
            self.defs.append(("BS_DEC8", "1"))   # bsfp4 S21: decoded tiles as Bfp8_b (exact)
        self.fid = getattr(ttnn.MathFidelity, os.environ.get("INK_BSFP4_FID", "HiFi2" if SWAP else "HiFi3"))

    def fused(self, x, gu, dn, ids, nslot, tail=None, tail_cores=24, slots=None, mid=None, out=None, q4_tail=None):
        """tail = (w, hist (h1, h2, h3), taps (T0..T3), resid): also the MoE tail (ink_tail math) as a third phase after a
        second global barrier, on the first tail_cores cores -> returns the new hidden row bf16 [1,1,1,H].
        q4_tail = (v, sh, h, injm) or (v, sh, h, injm, hnew): Qwen4 Phase-3 tail (CombineFused + GatedResidual.inject)
        fused into the same ProgramDescriptor on 64 cores (1 tile/core) -> returns hnew [1,4,1,H] bf16 DRAM.
        slots = (s0, s1): only the jobs of slots s0..s1-1 in both phases (EP per card; with shared mid / out tensors);
        launched through self._run like __call__."""
        s0, s1 = slots if slots is not None else (0, nslot)
        assert (tail is None and q4_tail is None) or (s0, s1) == (0, nslot), "the tail needs every slot"
        assert not (tail is not None and q4_tail is not None), "cannot pass both tail and q4_tail"
        """gate_up (+ fused act) and down in ONE program (kernels/emm4x_*: two templated phases, a global semaphore
        barrier between, CB pointers rewound at the boundary). x [1,1,1,H] bf16 (L1) -> [1,nslot,1,H] bf16."""
        D, RB = self.D, self.RB
        nc = len(self.cores)
        if mid is None:
            mid = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nslot, 1, gu.NT * 16]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                 self.mesh, ttnn.L1_MEMORY_CONFIG)
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nslot, 1, dn.NT * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                 self.mesh, ttnn.L1_MEMORY_CONFIG)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        phases = []
        for (w, a, o, shared, od) in ((gu, x, mid, 1, 2), (dn, mid, out, 0, 1)):
            KT, NT = w.KT, w.NT
            assert KT % BT == 0 and NT % od == 0
            per, extra = divmod((s1 - s0) * NT // od, nc)
            js, j0, mx = [], s0 * NT, 0
            for i in range(nc):
                nj = (per + (1 if i < extra else 0)) * od
                js.append((j0, nj)); j0 += nj; mx = max(mx, nj // od)
            a_l1 = int(a.memory_config().buffer_type == ttnn.BufferType.L1)
            kta = min(KT, a.shape[-1] // 32)
            ct = [KT, NT, nslot, shared, D, RB, BT, w.spg, w.goff, a_l1, kta] + acc(w.codes, w.scales, a, ids, o)
            phases.append(dict(w=w, a=a, o=o, KT=KT, NT=NT, shared=shared, js=js, mx=mx, ct=ct))
        _mk = os.environ.get("Q4_MOESKEL", "0") == "1"
        _flag = lambda k, d_mk="1": os.environ.get(k, d_mk if _mk else "0") == "1"  # noqa: E731
        q4t = q4_tail is not None
        _slim_req = _flag("Q4_MOESKEL_RTA") or q4t
        nd = self.mesh.get_num_devices() if hasattr(self.mesh, "get_num_devices") else 1
        ss = (SLOTSYNC == "1" or (SLOTSYNC == "" and nd == 1)) and nslot <= (10 if _slim_req else 9)
        if ss:   # ink-ep BS_SLOTSYNC: phase 1 pairs strided over the cores, phase 2 jobs weighted against each core's phase 1
            p1, p2 = phases
            npair = (s1 - s0) * p1["NT"] // 2
            cnt = [len(range(i, npair, nc)) for i in range(nc)]
            p1["js"] = [(2 * (s0 * p1["NT"] // 2 + i), 2 * cnt[i]) for i in range(nc)]
            p1["mx"] = max(cnt)
            n2 = (s1 - s0) * p2["NT"]
            r = float(os.environ.get("INK_BSFP4_SS_R", "1.2"))   # cost of a down tile vs a gate_up tile (per-job overheads); bsfp4 S24: 1.5 -> 1.2 with BS_Q0DEEP (1.1-1.3 flat, 1.0 overloads the DRAM mid-call)
            t1 = [2 * c * p1["KT"] for c in cnt]
            tgt = (sum(t1) + n2 * p2["KT"] * r) / nc
            raw = [max(0.0, (tgt - t) / (p2["KT"] * r)) for t in t1]
            sc = n2 / sum(raw)
            raw = [r * sc for r in raw]
            k = [int(r) for r in raw]
            for i in sorted(range(nc), key=lambda i: raw[i] - k[i], reverse=True)[:n2 - sum(k)]:
                k[i] += 1
            # contiguous job ranges, the least-loaded phase 1 cores first: they take the early slots (ready first)
            js2, j = [None] * nc, s0 * p2["NT"]
            for i in sorted(range(nc), key=lambda i: (t1[i], i)):
                js2[i] = (j, k[i]); j += k[i]
            p2["js"], p2["mx"] = js2, max(k)
        p1, p2 = phases
        # bsfp4 S31 K-split (few slots per card): units x K parts, contiguous task ranges (see mk_ksplit.py)
        _k1 = os.environ.get("INK_BSFP4_KS1", "0")
        ks1 = (2 if s1 - s0 == 4 else 1) if _k1 == "auto" else (int(_k1) or 1)   # auto: K halves at 4 slots per card (EP=2) only (S31 timing)
        ks2 = 1   # phase-2 K-split: wrong results with the round-robin layout (open bug), disabled
        if ss or (s1 - s0) * p1["NT"] // 2 * ks1 > 255 * nc:
            ks1 = ks2 = 1
        if ks1 > 1 or ks2 > 1:
            pass
            nsl = 0
            for ph, ks, sub, units in ((p1, ks1, 2, (s1 - s0) * p1["NT"] // 2), (p2, ks2, 1, (s1 - s0) * p2["NT"])):
                assert ph["KT"] // BT >= ks, (ph["KT"], ks)
                nv = units * ks
                per, ex = divmod(nv, nc)
                if ks > 1:   # round-robin: task v on core v % nc (a unit's parts run side by side on neighbouring cores)
                    js = [(i, len(range(i, nv, nc))) for i in range(nc)]
                    own = [sum(1 for v_ in range(i, nv, nc) if v_ % ks == ks - 1) for i in range(nc)]
                else:
                    js, v, own = [], 0, []
                    for i in range(nc):
                        n_ = per + (1 if i < ex else 0)
                        js.append((v, n_))
                        own.append(n_)
                        v += n_
                ph["js"], ph["ks"], ph["kper"], ph["kex"] = js, ks, per, ex
                ph["kst"] = nc if ks > 1 else 0
                if ks == 1:   # KS = 1 in this phase: the kernel takes absolute job ranges
                    ph["js"] = [(s0 * ph["NT"] + v_ * sub, n_ * sub) for v_, n_ in js]
                ph["kjb"] = s0 * ph["NT"]
                ph["mx"] = max(own)
                nsl = max(nsl, max(own) * sub)
                ph["zr"] = max(own) * sub * (ks - 1)
            assert 4 + nsl <= 16, nsl
            self._ks = (ks1, ks2, nsl, max(p1["zr"], p2["zr"]))
        else:
            for ph in phases:
                ph["kper"] = ph["kex"] = ph["kjb"] = ph["kst"] = 0
            self._ks = None
        slimrt = _slim_req and ss and (self._ks is None) and (tail is None)
        p1in0 = _flag("Q4_MOESKEL_IN0") and slimrt
        rowsilu = _flag("Q4_MOESKEL_ROWSILU")
        bsza = _flag("Q4_MOESKEL_ZA")
        forceon = _flag("Q4_MOESKEL_FORCEON") and (DECF == ttnn.bfloat16)
        q4t_row0 = os.environ.get("Q4_MOETAIL_ROW0", "1") == "1" if q4t else False
        nocs = [v for c in self.cores for v in (lambda n: (n.x, n.y))(self.mesh.worker_core_from_logical_core(c))]
        TAIL = 2 if q4t else int(tail is not None)
        H = dn.NT * 32
        HT = H // 32
        has_sh = 0
        io_tail = []
        if q4t:
            assert slimrt and nc >= HT, (slimrt, nc, HT)
            if len(q4_tail) == 5:
                tv, tsh, th, tinj, hnew = q4_tail
            else:
                tv, tsh, th, tinj = q4_tail
                hnew = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 4, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                      self.mesh, ttnn.DRAM_MEMORY_CONFIG)
            has_sh = int(tsh is not None)
            nv = min(nslot, int(tv.shape[-1]))
            tnc, tper = HT, 1
            tins = [out, tv, tsh if has_sh else out, th, tinj]
            io_tail = [tv] + ([tsh] if has_sh else []) + [th, tinj]
            ctr = [nslot, HT, has_sh, nv] + acc(*tins)
            ctw = acc(hnew)
        elif TAIL == 1:
            tw, (h1, h2, h3), taps, resid = tail
            tnc = min(tail_cores, HT, nc)
            while HT % tnc:
                tnc -= 1
            tper = HT // tnc
            hnew = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                                  ttnn.DRAM_MEMORY_CONFIG)
            tins = [out, tw, h1, h2, h3] + list(taps) + [resid]
            io_tail = tins[1:]
            ctr = [nslot, HT] + acc(*tins)
            ctw = acc(hnew, h1, h2, h3)
        else:
            tnc, tper, ctr, ctw, tins, hnew = 0, 0, [], [], [], None
        if slimrt:
            hdr = [nc, 0, 0, self.w, 0, 0, TAIL, nocs[0], nocs[1]]
            if q4t:
                hdr += [min(nocs[0::2]), min(nocs[1::2]), max(nocs[0::2]), max(nocs[1::2])]
            P1 = len(hdr)
            P2 = P1 + len(p1["ct"])
            PTR = P2 + len(p2["ct"]) + 1
            PTW = PTR + len(ctr)
            hdr[1], hdr[2], hdr[4], hdr[5] = P1, P2, PTR, PTW
            ctd = hdr + p1["ct"] + p2["ct"] + ctr + ctw
            crta = [
                p1["w"].codes.buffer_address(), p1["w"].scales.buffer_address(),
                p1["a"].buffer_address(), ids.buffer_address(), p1["o"].buffer_address(),
                p2["w"].codes.buffer_address(), p2["w"].scales.buffer_address(),
                p2["o"].buffer_address(),
            ]
            if q4t:
                crta += [tv.buffer_address(), (tsh if has_sh else out).buffer_address(), th.buffer_address(),
                         tinj.buffer_address(), hnew.buffer_address()]
        else:
            P1 = 7                       # phase args start at index 8 (their index 0 = the slot before)
            P2 = P1 + len(p1["ct"])
            PTR = P2 + len(p2["ct"]) + 1
            PTW = PTR + len(ctr)
            ctd = [nc, P1, P2, self.w, PTR, PTW, TAIL] + p1["ct"] + p2["ct"] + ctr + ctw
            crta = []
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores):
            tn = tper if i < tnc else 0
            if slimrt:
                j01, nj1 = p1["js"][i]
                j02, nj2 = p2["js"][i]
                args = [j01, nj1, j02, nj2] + ([i if i < HT else 255] if q4t else [])
                rr[c.x][c.y] = args
                rw[c.x][c.y] = args
                rc[c.x][c.y] = [nj1, j01, nj2, j02] + ([1 if i < HT else 0] if q4t else [])
            else:
                args = [nocs[0], nocs[1], i] + nocs
                for ph in phases:
                    j0, nj = ph["js"][i]
                    args += [ph["w"].codes.buffer_address(), ph["w"].scales.buffer_address(), ph["a"].buffer_address(),
                             ids.buffer_address(), ph["o"].buffer_address(), j0, nj, ph["kper"], ph["kex"], ph["kjb"]]
                if TAIL == 1:
                    args += [tn, i * tper, tper] + [t.buffer_address() for t in tins]
                    args += [i * tper, tper] + [t.buffer_address() for t in (hnew, h1, h2, h3)]
                rr[c.x][c.y] = args
                rw[c.x][c.y] = args
                rc[c.x][c.y] = [p1["js"][i][1], p1["js"][i][0], p1["kjb"], p1["kst"], p2["js"][i][1], p2["js"][i][0], p2["kjb"], p2["kst"], tn]
        ksd = [("BS_KS1", str(self._ks[0])), ("BS_KS2", str(self._ks[1]))] if self._ks else []
        srd = [("BS_SLIMRT", "1")] if slimrt else []
        c_extra = (srd + ([("BS_ROW_SILU", "1")] if rowsilu else [])
                   + ([("BS_ZA", "1")] if bsza else [])
                   + ([("BS_FORCEON", "1")] if forceon else [])
                   + ([("BS_Q4TAIL", "1")] if q4t else [])
                   + ([("BS_Q4TAIL_ROW0", "1")] if q4t_row0 else []))
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=cta, runtime_args=rt, config=cfg, defines=self.defs + ksd + c_extra)
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, fp32_dest_acc_en=True, math_approx_mode=False)
        if TAIL == 1 or self._ks:
            utd = [ttnn.UnpackToDestMode.Default] * 64
            if TAIL == 1:
                utd[17] = ttnn.UnpackToDestMode.UnpackToDestFp32   # tail: h1..h3, taps, resid rows (exact fp32 into DEST)
            if self._ks:
                utd[28] = ttnn.UnpackToDestMode.UnpackToDestFp32   # S31: the helpers' fp32 Z partials
            ccfg.unpack_to_dest_mode = utd
        ss9 = ss and (not slimrt) and (nslot == 9)
        dmd = (self.defs + ksd + srd + ([("BS_SLOTSYNC", "1")] if ss else [])
               + ([("BS_SS9", "1")] if ss9 else [])
               + ([("BS_P1IN0", "1")] if p1in0 else [])
               + ([("BS_Q4TAIL", "1")] if q4t else [])
               + ([("BS_Q4TAIL_ROW0", "1")] if q4t_row0 else []))
        mq0 = nd == 1 or os.environ.get("INK_BSFP4_MESHQ0", "0") == "1"   # ink-ep: Q0DEEP / IN0SPLIT on a mesh too
        q0m = mq0 or os.environ.get("INK_BSFP4_Q0DEEP_MESH", "0") == "1"   # bsfp4 8748bff: Q0DEEP alone on a mesh
        if q0m and os.environ.get("INK_BSFP4_Q0DEEP", "1") == "1" and not any(k == "BS_Q0DEEP" for k, _ in dmd):
            dmd = dmd + [("BS_Q0DEEP", "1")]   # bsfp4 S24: job 0 code reads before builds / slot waits (1 card; untested on a mesh)
        k2a = min(phases[1]["KT"], phases[1]["a"].shape[-1] // 32)
        all1 = min(nj for _, nj in phases[0]["js"]) > 0   # bsfp4 S30: REUSEZ needs phase 1 build on every core (EP=4: 2 slots per card leave cores idle)
        if os.environ.get("INK_BSFP4_REUSEZ", "1") == "1" and phases[1]["KT"] <= phases[0]["KT"] and all1 and k2a == phases[1]["KT"]:
            dmd = dmd + [("BS_REUSEZ", "1")]   # bsfp4 S22: phase 2's first activation build reuses phase 1's zeros
            if ss and mq0 and os.environ.get("INK_BSFP4_IN0SPLIT", "1") == "1":   # 1 card only: 13+ are the exchange semaphores on a mesh
                dmd = dmd + [("BS_IN0SPLIT", "1")]   # bsfp4 S22: that build's rows split between the RISCs (semaphores 13, 14)
        kdd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=cta, runtime_args=rt, common_runtime_args=crta, config=cfg, defines=dmd)
        kernels = [
            kdd("emm4x_dm.cpp", [0] + ctd, rr, ttnn.ReaderConfigDescriptor()),
            kdd("emm4x_dm.cpp", [1] + ctd, rw, ttnn.WriterConfigDescriptor()),
            kd("emm4x_compute.cpp", [p1["KT"], p1["NT"], 1, BT, int(SWAP), p2["KT"], p2["NT"], 0, BT, int(SWAP), TAIL, nslot if q4t else 0, has_sh], rc,
               ccfg),
        ]
        import math
        KTM = max(p1["KT"], p2["KT"])
        n1, n2 = (p1["KT"] + 15) // 16, (p2["KT"] + 15) // 16
        NSO = max(n1, n2)
        LC = n1 * n2 // math.gcd(n1, n2)          # per-job pushes of n1 / n2 pages must never straddle the CB end
        SB, SS = LC * -(-2 * NSO // LC), LC * -(-3 * NSO // LC)
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [
            cb(0, BT * RB, ttnn.bfloat4_b, 512), cb(4, BT * RB, ttnn.bfloat4_b, 512),
            cb(1, SS, ttnn.DataType.FP8_E4M3, 1024),
            cb(2, max(p1["KT"], 2 * p2["KT"]), ttnn.bfloat16, 2048),
            cb(3, 3, ttnn.bfloat16, 2048),
            cb(26, 1, ttnn.bfloat16, 2048), cb(6, 1, ttnn.uint16, 64), cb(7, 1, ttnn.uint16, 64), cb(8, 1, ttnn.bfloat16, 128 * KTM),
            cb(9, 1, ttnn.uint32, 128), cb(10, 1, ttnn.uint32, 32), cb(11, 1, ttnn.uint32, 32),
            cb(16, max(1, p1["mx"], p2["mx"]), ttnn.bfloat16, 2048),
            cb(24, p1["KT"], DECF, DECB), cb(27, p2["KT"], DECF, DECB),
            cb(25, SB, ttnn.bfloat16, 2048),
        ]
        if self._ks:
            cbs += [cb(28, max(1, self._ks[3]), ttnn.float32, 4096), cb(29, 2, ttnn.float32, 4096)]
        if TAIL == 2:
            B16 = ttnn.bfloat16
            cbs += [cb(12, nslot + has_sh, B16, 2048), cb(13, 1, B16, 2048), cb(14, nslot, B16, 2048),
                    cb(15, 4, B16, 2048), cb(17, 4, B16, 2048), cb(18, 1, B16, 2048),
                    cb(19, 1, B16, 2048), cb(20, 4, B16, 2048)]
        elif TAIL == 1:
            F32, B16 = ttnn.float32, ttnn.bfloat16
            cbs += [cb(12, tper, B16, 2048), cb(13, 1, F32, 4096), cb(14, 1, F32, 4096), cb(15, 1, B16, tper * nslot * 128),
                    cb(17, 8 * tper, F32, 4096), cb(18, 1, B16, 2048), cb(19, 1, B16, 2048), cb(20, tper, B16, 2048),
                    cb(21, tper, F32, 4096), cb(22, 1, F32, 256 * tper)]
        nsem = ((16 if ss9 else 15) if mq0 else (14 if ss9 else 13)) if ss else (4 + self._ks[2] if self._ks else 4)
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(nsem)]
        io = [x, gu.codes, gu.scales, dn.codes, dn.scales, ids, mid] + io_tail + [out] + ([hnew] if TAIL else [])
        self._run(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return hnew if TAIL else out

    def __call__(self, a, w, ids, nslot, shared_a, out=None, act=False, jlo=0, jhi=None, nrow=1, bt=None):
        """act: out = tanh(g/4) sigmoid(g) tanh(u/25) of the gate | up halves (fused capped SwiGLU), [1,S,1,NT*16].
        nrow > 1 (AROW): one call for nrow A rows -- gate_up A [1,1,nrow,K] (slot k of row r is tile row r), ids
        [1,1,1,nrow*nslot] in (row, slot) order, job order (row, slot, n-tile); the SHARED A is rebuilt per row. The
        down call takes A [1,nrow*nslot,1,K] (one row per slot, as a plain nslot=nrow*nslot call) and nslot = slots per
        row for the row key of the gate_up call only. Output [1, nrow*nslot, 1, ...]."""
        bt = bt or getattr(w, "bt", BT)
        KT, NT, D = w.KT, w.NT, self.D
        RB = max(self.RB * BT // bt, (KT // bt + 1) // 2)
        OD = 2 if act else 1
        assert NT % OD == 0
        NSO = (KT + 15) // 16
        assert KT % bt == 0 and bt % 4 == 0
        nsl_total = nrow * nslot
        if out is None:
            # nrow > 1: the tiled output pads dim -2 to 32, so nrow*K slots cost nrow*K pages x NT tiles (2 MB gu / 8 MB dn
            # at nrow 8) -- DRAM; the down phase then reads its A from DRAM (build_in0's stg path, ~+35 us/call)
            ocfg = ttnn.L1_MEMORY_CONFIG if nrow == 1 else ttnn.DRAM_MEMORY_CONFIG
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nsl_total, 1, NT * 32 // OD]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                 self.mesh, ocfg)
        jhi = nsl_total * NT if jhi is None else jhi     # job range (EP: this card's slots); act: pairs, so even bounds
        assert jlo % OD == 0 and jhi % OD == 0
        jobs, nc = jhi - jlo, len(self.cores)
        per, extra = divmod(jobs // OD, nc)
        acc = lambda *ts: [x for t in ts for x in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        fast = (os.environ.get("Q4_GQB_FAST", "0") == "1" and nrow == 1 and not act
                and getattr(self, "dbg", None) is None)
        crta_dm = [w.codes.buffer_address(), w.scales.buffer_address(), a.buffer_address(),
                   ids.buffer_address(), out.buffer_address(), int(nrow)] if fast else []
        crta_c = [int(nslot)] if fast else []
        j0, mx = jlo, 0
        for i, c in enumerate(self.cores):
            nj = (per + (1 if i < extra else 0)) * OD
            if fast:
                rr[c.x][c.y] = [j0, nj, i]
                rw[c.x][c.y] = [j0, nj, i]
                rc[c.x][c.y] = [nj, j0]
            else:
                args = [w.codes.buffer_address(), w.scales.buffer_address(), a.buffer_address(), ids.buffer_address(),
                        out.buffer_address(), j0, nj, int(nrow)]
                if getattr(self, "dbg", None) is not None:
                    args = args + [self.dbg.buffer_address(), i]
                rr[c.x][c.y] = args
                rw[c.x][c.y] = args
                rc[c.x][c.y] = [nj, j0, int(nslot)]
            j0 += nj
            mx = max(mx, nj)
        a_l1 = int(a.memory_config().buffer_type == ttnn.BufferType.L1)
        kta = min(KT, a.shape[-1] // 32)
        ct = [KT, NT, nslot, int(shared_a), D, RB, bt, w.spg, w.goff, a_l1, kta] + acc(w.codes, w.scales, a, ids, out)
        if getattr(self, "dbg", None) is not None:
            ct = ct + acc(self.dbg)
        base_defs = (self.defs
                     + ([("BS_DUMP", "1")] if getattr(self, "dbg", None) is not None else [])
                     + ([("BS_ACT", "1")] if act else [])
                     + ([("BS_JOBALT", "1")] if (KT // bt < int(os.environ.get("INK_BSFP4_JOBALT_NB", "0")) and not act) else []))
        dm_defs = base_defs + (([("BS_SLIMRT", "1"), ("BS_Q0DEEP", "1"), ("BS_P1IN0", "1")]
                                + ([("BS_E1", "1")] if (nslot == 1 and shared_a) else [])) if fast else [])
        c_defs = base_defs + ([("BS_SLIMRT", "1"), ("BS_FORCEON", "1"), ("BS_ZA", "1")] if fast else [])
        kd = lambda src, cta, rt, cfg, dfs, cr: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=cta, runtime_args=rt, common_runtime_args=cr, config=cfg, defines=dfs)
        kernels = [
            kd("emm4_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor(), dm_defs, crta_dm),
            kd("emm4_dm.cpp", [1] + ct, rw, ttnn.WriterConfigDescriptor(), dm_defs, crta_dm),
            kd("emm4_compute.cpp", [KT, NT, int(shared_a), bt, int(SWAP)], rc,
               ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, fp32_dest_acc_en=True, math_approx_mode=False),
               c_defs, crta_c),
        ]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [
            cb(0, bt * RB, ttnn.bfloat4_b, 512), cb(4, bt * RB, ttnn.bfloat4_b, 512),
            cb(1, 3 * NSO, ttnn.DataType.FP8_E4M3, 1024),  # 3: the reader prefetches job q+1 while job q-1 may still hold its pages
            cb(2, KT if shared_a else 2 * KT, ttnn.bfloat16, 2048),
            cb(3, 3, ttnn.bfloat16, 2048),  # 3: g tiles are prefetched one job ahead like the scales
            cb(26, 1, ttnn.bfloat16, 2048), cb(6, 1, ttnn.uint16, max(64, 2 * nslot * nrow)), cb(7, 1, ttnn.uint16, max(64, 2 * nslot * nrow)), cb(8, 1, ttnn.bfloat16, 128 * KT), cb(9, 1, ttnn.uint32, 128), cb(10, 1, ttnn.uint32, 32), cb(11, 1, ttnn.uint32, 32),
            cb(16, max(1, mx), ttnn.bfloat16, 2048),
            cb(24, KT, DECF, DECB),
            cb(25, 2 * NSO, ttnn.bfloat16, 2048),
        ]
        io = [a, w.codes, w.scales, ids, out] + ([self.dbg] if getattr(self, "dbg", None) is not None else [])
        self._run(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out

    def _run(self, io, pd):
        """launch hook (ink_ep.ExpertMM4EP collects one descriptor per card into a MeshProgramDescriptor)."""
        ttnn.generic_op(io, pd)
