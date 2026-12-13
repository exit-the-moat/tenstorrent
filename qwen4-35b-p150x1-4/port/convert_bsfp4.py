#!/usr/bin/env python3
"""P2-conv: Qwen4-35B-A3B routed experts, FP8 checkpoint -> bsfp4 (Inkling's block-scale FP4 device layout). CPU only.

Per expert and projection group (gu = [gate; up] rows, K = H; dn = down rows, K = I):
  W      = FP8 * 128x128 block scale (wload.dequant_fp8, fp32)
  g      = max|W| / (6 * 448)  per expert and group, stored as bf16 hi + bf16 lo (the g page)
  s_b    = E4M3(max|W_block16| / (6 g))  per 16 K values (block scale, E4M3 byte)
  code   = nearest E2M1 of W / (s_b * g), two codes per byte, low nibble = even element, -0 -> +0
Decoded value = E2M1 * s_b * g, the same NVFP4 dequant as Inkling's inkling_ref.dequant / ink_w._dequant.
Device image: the SWAP=1 path of Inkling's ink_bsfp4.pack (copied, on arrays instead of a checkpoint; s_layout copied).
Verification (every expert in convert and check): the packed image is unpacked again (inverse of _face / transposes)
and must equal the checkpoint-level codes and scales exactly; the g page must decode to the stored g.

Subcommands:
  selftest                       synthetic round trip of quantise / pack / unpack (no weights needed)
  check --layer L [--workers 8]  per-expert relative error and cosine of the bsfp4 decode vs the fp32 FP8 dequant
                                 (all 256 experts), plus a synthetic SwiGLU forward through 8 experts (PCC vs fp32)
  convert --layers 0,1,mtp|all [--workers 8] [--force]   writes OUT/L<tag>.{gu,dn}.{codes,scales}.npy + L<tag>.bsfp4.manifest.json
Env: Q4_FP8 (FP8 folder), Q4_CONV (output folder, default /opt/qwen4/cache/conv = NVMe).
Only complete shards are read (size == /opt/llm/hf/qwen4-35b-a3b-fp8-tree.json); a partial shard is an error.
"""
import os
import sys
import json
import time
import hashlib
import argparse
import multiprocessing as mp

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from wload import dequant_fp8  # our FP8 loader (not card code)

MD = os.environ.get("Q4_FP8", "/opt/llm/hf/qwen4-35b-a3b-fp8")
OUT = os.environ.get("Q4_CONV", "/opt/qwen4/cache/conv")
TREE = os.environ.get("Q4_TREE", "/opt/llm/hf/qwen4-35b-a3b-fp8-tree.json")
IDX = os.path.join(MD, "model.safetensors.index.json")
if not os.path.exists(IDX):
    IDX = "/opt/qwen4/ref/model.safetensors.index.json"

E2M1_MAG = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float64)
E2M1_SIGNED = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float64)
MIDS = (E2M1_MAG[:-1] + E2M1_MAG[1:]) / 2
E4M3_MAX = 448.0
DENOM = 6.0 * E4M3_MAX
SWAP = True  # the transposed tile layout of ink_bsfp4 (its default, INK_BSFP4_SWAP=1)

_SRC = None


def cfg():
    c = json.load(open(os.path.join(MD, "config.json")))
    t = c.get("text_config", c)
    return dict(E=t["num_experts"], H=t["hidden_size"], I=t["moe_intermediate_size"], NL=t["num_hidden_layers"])


def prefix_of(tag):
    return "mtp.layers.0.mlp.experts." if tag == "mtp" else f"model.language_model.layers.{tag}.mlp.experts."


class Src:
    def __init__(self):
        self.wm = json.load(open(IDX))["weight_map"]
        self.tree = {e["path"]: e["size"] for e in json.load(open(TREE))}
        self.h, self.ok = {}, set()

    def get(self, name):
        f = self.wm[name]
        p = os.path.join(MD, f)
        if f not in self.ok:
            if not os.path.exists(p) or os.path.getsize(p) != self.tree[f]:
                raise RuntimeError(f"incomplete shard {f} (needed for {name})")
            self.ok.add(f)
        if f not in self.h:
            from safetensors import safe_open
            self.h[f] = safe_open(p, framework="pt")
        return self.h[f].get_tensor(name)


def src():
    global _SRC
    if _SRC is None:
        _SRC = Src()
    return _SRC


def expert_fp32(prefix, e):
    """fp32 dequant of one expert: gate, up, down (torch, [out, in])."""
    out = {}
    for p in ("gate_proj", "up_proj", "down_proj"):
        n = f"{prefix}{e}.{p}.weight"
        out[p] = dequant_fp8(src().get(n), src().get(n + "_scale_inv"), out_dtype=torch.float32)
    return out


def gu_dn(prefix, e):
    W = expert_fp32(prefix, e)
    gu = torch.cat([W["gate_proj"], W["up_proj"]], 0)  # rows: gate 0..I-1, up I..2I-1 (act path pairing)
    return gu.double().numpy(), W["down_proj"].double().numpy()


# ----------------------------------------------------------------------------- quantise (checkpoint level)
def bf16_bits(x):
    return int(torch.tensor(x, dtype=torch.float32).bfloat16().view(torch.int16).item()) & 0xFFFF


def g_of(amax):
    """stored g (float) and its 32-bit word (bf16 hi | bf16 lo << 16), like the ink_bsfp4 g page."""
    g0 = amax / DENOM if amax > 0 else 1.0
    hi = bf16_bits(g0)
    hif = float(np.uint32(hi << 16).view(np.float32))
    lo = bf16_bits(g0 - hif)
    lof = float(np.uint32(lo << 16).view(np.float32))
    return hif + lof, (hi | (lo << 16)) & 0xFFFFFFFF


def quantise(W):
    """W float64 [R, K] (K % 16 == 0) -> nib u8 [R, K], sb u8 [R, K/16] (E4M3 bytes), g float, gword u32."""
    R, K = W.shape
    g, gword = g_of(float(np.abs(W).max()))
    Wb = W.reshape(R, K // 16, 16)
    bmax = np.abs(Wb).max(-1)
    s = np.minimum(bmax / 6.0 / g, E4M3_MAX).astype(np.float32)
    sb = torch.from_numpy(s).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    sdq = torch.from_numpy(sb).view(torch.float8_e4m3fn).float().double().numpy()
    den = (sdq * g)[..., None]
    q = np.where(den > 0, Wb / np.where(den > 0, den, 1.0), 0.0)
    mag = np.minimum(np.abs(q), 6.0)
    idx = np.searchsorted(MIDS, mag).astype(np.uint8)  # 0..7
    neg = (q < 0) & (idx > 0)
    nib = (idx | (neg.astype(np.uint8) << 3)).reshape(R, K).astype(np.uint8)
    return nib, sb, g, gword


def decode(nib, sb, g):
    sdq = torch.from_numpy(sb).view(torch.float8_e4m3fn).float().double().numpy()
    return E2M1_SIGNED[nib] * np.repeat(sdq, 16, axis=1) * g


# ----------------------------------------------------------------------------- pack / unpack (ink_bsfp4 SWAP=1)
def _face(t):  # [..., 32, 32] -> [..., 1024] face-major (copy of ink_bsfp4._face)
    s = t.shape[:-2]
    return t.reshape(*s, 2, 16, 2, 16).swapaxes(-3, -2).reshape(*s, 1024)


def s_layout(KT):  # copy of ink_bsfp4.s_layout with SWAP=1
    NSO = (KT + 15) // 16
    used = 2 * (KT - 16 * (NSO - 1))
    last = 768 if used <= 16 else 1024
    ext = ((NSO - 1) * 1024 + last + 63) // 64 * 64
    return ext, ext, ext + 128


def pack_one(nib, sb, gword):
    """nib u8 [N, K] codes, sb u8 [N, K/16] scale bytes, gword u32 -> codes u8 [NT, KT, 512], spage u8 [NT, spg],
    simg_f u8 [NT, NSO*1024] (the untruncated scale image, for the check)."""
    N, K = nib.shape
    NT, KT = N // 32, K // 32
    t = nib.reshape(NT, 32, KT, 32).transpose(0, 2, 1, 3)              # [nt, kt, n, k]
    fo = _face(np.ascontiguousarray(t))                                  # [NT, KT, 1024]
    codes = (fo[..., 0::2] | (fo[..., 1::2] << 4)).astype(np.uint8)     # [NT, KT, 512]
    NSO = (KT + 15) // 16
    ext, goff, spg = s_layout(KT)
    sc = sb.reshape(NT, 32, 2 * KT).transpose(0, 2, 1)                  # [nt, 2KT, n]
    simg = np.zeros((NT, NSO * 32, 32), np.uint8)
    simg[:, :2 * KT] = sc
    simg = np.ascontiguousarray(simg.reshape(NT, NSO, 32, 32).swapaxes(-1, -2))
    simg_f = _face(simg).reshape(NT, NSO * 1024)
    spage = np.zeros((NT, spg), np.uint8)
    spage[:, :ext] = simg_f[:, :ext]
    spage[:, goff:goff + 128] = np.full(32, gword, np.uint32).view(np.uint8)[None, :]
    return codes, spage, simg_f, goff


def unpack_codes(codes, N, K):
    NT, KT = N // 32, K // 32
    fo = np.empty((NT, KT, 1024), np.uint8)
    fo[..., 0::2] = codes & 15
    fo[..., 1::2] = codes >> 4
    tile = fo.reshape(NT, KT, 2, 2, 16, 16).swapaxes(-3, -2).reshape(NT, KT, 32, 32)
    return tile.transpose(0, 2, 1, 3).reshape(N, K)


def unpack_scales(simg_f, N, K):
    NT, KT = N // 32, K // 32
    NSO = (KT + 15) // 16
    s = simg_f.reshape(NT, NSO, 2, 2, 16, 16).swapaxes(-3, -2).reshape(NT, NSO, 32, 32)
    s = s.swapaxes(-1, -2).reshape(NT, NSO * 32, 32)
    return np.ascontiguousarray(s[:, :2 * KT].transpose(0, 2, 1).reshape(N, 2 * KT))


def read_g(spage, goff):
    word = int(np.frombuffer(spage[0, goff:goff + 4].tobytes(), np.uint32)[0])
    hif = float(np.uint32((word & 0xFFFF) << 16).view(np.float32))
    lof = float(np.uint32(((word >> 16) & 0xFFFF) << 16).view(np.float32))
    return hif + lof


def roundtrip(M):
    """quantise + pack + unpack one matrix. Returns codes, spage and the decode from the PACKED image, plus checks."""
    R, K = M.shape
    nib, sb, g, gword = quantise(M)
    codes, spage, simg_f, goff = pack_one(nib, sb, gword)
    nib2 = unpack_codes(codes, R, K)
    sb2 = unpack_scales(simg_f, R, K)
    g2 = read_g(spage, goff)
    D = decode(nib2, sb2, g2)
    n = np.linalg.norm(M)
    rel = float(np.linalg.norm(D - M) / n) if n > 0 else 0.0
    cos = float((D * M).sum() / (np.linalg.norm(D) * n)) if n > 0 else 1.0
    return dict(codes=codes, spage=spage, D=D, rel=rel, cos=cos,
                nib_mis=int((nib2 != nib).sum()), sb_mis=int((sb2 != sb).sum()), g_rel=abs(g2 - g) / g)


# ----------------------------------------------------------------------------- workers
def _init():
    torch.set_num_threads(1)
    src()


def proc_expert(job):
    prefix, e = job
    t0 = time.time()
    gu, dn = gu_dn(prefix, e)
    a = roundtrip(gu)
    b = roundtrip(dn)
    return dict(e=e, gu=a, dn=b, sec=time.time() - t0)


def write_npy(path, arr):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return os.path.getsize(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- commands
def selftest():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    for R, K in ((1024, 2048), (2048, 512), (64, 64)):
        M = rng.standard_normal((R, K)) * 0.02
        M[:3] *= 40
        rt = roundtrip(M)
        assert rt["nib_mis"] == 0 and rt["sb_mis"] == 0, rt
        assert rt["g_rel"] < 1e-12, rt["g_rel"]
        print(f"selftest {R}x{K}: packed round trip exact (codes, scales), g rel {rt['g_rel']:.1e}, "
              f"rel err {rt['rel']:.4f}, cos {rt['cos']:.6f}")
    print("SELFTEST_OK")


def check(tag, workers, nsw=8):
    C = cfg()
    prefix = prefix_of(tag)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    rows = []
    with ctx.Pool(workers, initializer=_init) as pool:
        for r in pool.imap(proc_expert, [(prefix, e) for e in range(C["E"])], chunksize=4):
            rows.append(r)
    dt = time.time() - t0
    stats = {}
    for grp in ("gu", "dn"):
        rel = np.array([r[grp]["rel"] for r in rows])
        cos = np.array([r[grp]["cos"] for r in rows])
        stats[grp] = dict(rel_mean=rel.mean(), rel_min=rel.min(), rel_max=rel.max(),
                          cos_mean=cos.mean(), cos_min=cos.min())
        print(f"{grp}: rel err mean {rel.mean():.4f} (min {rel.min():.4f}, max {rel.max():.4f}); "
              f"cos mean {cos.mean():.6f} (min {cos.min():.6f})")
    mis = sum(r[g]["nib_mis"] + r[g]["sb_mis"] for r in rows for g in ("gu", "dn"))
    gmax = max(r[g]["g_rel"] for r in rows for g in ("gu", "dn"))
    print(f"packed-image mismatches {mis}; max g rel err {gmax:.1e}; {dt:.1f} s wall for {len(rows)} experts")
    # synthetic SwiGLU forward through nsw experts: PCC of the bsfp4 path vs fp32
    rng = np.random.default_rng(1)
    X = rng.standard_normal((16, C["H"]))
    pccs, ys_ref, ys_q = [], [], []
    for e in range(nsw):
        gu, dn = gu_dn(prefix, e)
        Wg, Wu = gu[:C["I"]], gu[C["I"]:]
        a = roundtrip(gu)["D"]
        b = roundtrip(dn)["D"]
        def fwd(gu_, dn_):
            g_, u_ = X @ gu_[:C["I"]].T, X @ gu_[C["I"]:].T
            h = (g_ / (1 + np.exp(-g_))) * u_
            return h @ dn_.T
        yr, yq = fwd(gu, dn), fwd(a, b)
        pccs.append(np.corrcoef(yr.ravel(), yq.ravel())[0, 1])
        ys_ref.append(yr)
        ys_q.append(yq)
    comb = np.corrcoef(sum(ys_ref).ravel(), sum(ys_q).ravel())[0, 1]
    print(f"SwiGLU {nsw} experts, 16 random tokens: PCC per expert mean {np.mean(pccs):.6f} (min {np.min(pccs):.6f}); "
          f"sum of {nsw} PCC {comb:.6f}")
    os.makedirs(OUT, exist_ok=True)
    out = dict(layer=tag, experts=C["E"], stats=stats, packed_mismatches=int(mis), g_rel_max=float(gmax),
               swiglu_pcc_mean=float(np.mean(pccs)), swiglu_pcc_min=float(np.min(pccs)), swiglu_sum_pcc=float(comb),
               wall_s=dt, sec_per_expert_mean=float(np.mean([r["sec"] for r in rows])), workers=workers)
    with open(os.path.join(HERE, f"check_L{tag}.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("CHECK_DONE", json.dumps(out, default=float)[:400])


def convert(tags, workers, force):
    C = cfg()
    E, H, I = C["E"], C["H"], C["I"]
    os.makedirs(OUT, exist_ok=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init) as pool:
        for tag in tags:
            man_p = os.path.join(OUT, f"L{tag}.bsfp4.manifest.json")  # not L<tag>.manifest.json: flash1 (convert.py) uses that name for layers 10+
            if os.path.exists(man_p) and not force:
                print("skip (manifest exists)", tag)
                continue
            t0 = time.time()
            prefix = prefix_of(tag)
            ex = {}
            for grp, (R, K) in (("gu", (2 * I, H)), ("dn", (H, I))):
                NT, KT = R // 32, K // 32
                spg = s_layout(KT)[2]
                ex[grp] = dict(codes=np.zeros((E, NT, KT, 512), np.uint8), scales=np.zeros((E, NT, spg), np.uint8))
            mis = 0
            rels = {"gu": [], "dn": []}
            for r in pool.imap(proc_expert, [(prefix, e) for e in range(E)], chunksize=4):
                for grp in ("gu", "dn"):
                    ex[grp]["codes"][r["e"]] = r[grp]["codes"]
                    ex[grp]["scales"][r["e"]] = r[grp]["spage"]
                    mis += r[grp]["nib_mis"] + r[grp]["sb_mis"]
                    rels[grp].append(r[grp]["rel"])
            man = dict(layer=tag, experts=E, H=H, I=I, format="bsfp4 (Inkling SWAP=1 image; E2M1 + E4M3/16 + g page)",
                       source=os.path.basename(MD), packed_mismatches=int(mis), files={})
            for grp in ("gu", "dn"):
                for kind in ("codes", "scales"):
                    p = os.path.join(OUT, f"L{tag}.{grp}.{kind}.npy")
                    write_npy(p, ex[grp][kind])
                    man["files"][os.path.basename(p)] = dict(bytes=os.path.getsize(p), sha256=sha256(p),
                                                             shape=list(ex[grp][kind].shape))
                man[f"rel_mean_{grp}"] = float(np.mean(rels[grp]))
            man["wall_s"] = time.time() - t0
            with open(man_p + ".tmp", "w") as f:
                json.dump(man, f, indent=1)
            os.replace(man_p + ".tmp", man_p)
            print(f"L{tag}: {man['wall_s']:.1f} s, packed mismatches {mis}, "
                  f"rel gu {man['rel_mean_gu']:.4f} dn {man['rel_mean_dn']:.4f}, "
                  f"bytes {sum(v['bytes'] for v in man['files'].values()) / 1e6:.1f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    c = sub.add_parser("check")
    c.add_argument("--layer", required=True)
    c.add_argument("--workers", type=int, default=8)
    v = sub.add_parser("convert")
    v.add_argument("--layers", required=True)
    v.add_argument("--workers", type=int, default=8)
    v.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "check":
        check(a.layer, min(a.workers, 8))
    else:
        C = cfg()
        if a.layers == "all":
            tags = [str(i) for i in range(C["NL"])] + ["mtp"]
        else:
            tags = a.layers.split(",")
        convert(tags, min(a.workers, 8), a.force)


if __name__ == "__main__":
    main()
