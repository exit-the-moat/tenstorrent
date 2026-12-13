"""Q4_GQB lever (pb37, default off): GDN in-proj (qkv|z|a,b,pad as one matrix) and out-proj as bsfp4 dense matmuls.

A dense [N, K] weight is one expert of the bsfp4 expert kernel (ink_bsfp4.ExpertMM4): E = 1, one slot, ids = 0, the
activation shared by the slot (shared_a). Converted once from the bf16/bf8 values the model already holds with
convert_bsfp4.roundtrip (the same quantiser and packer as the routed experts) and cached under Q4_GQB_CACHE
(default /out/ttcache_gqb, a new dir). Only decode rows (R = 1) take this path; any other row count keeps the bf8 path.
"""
import os, json
from pathlib import Path
import numpy as np
import torch
import ttnn

import fl_bsfp4                      # sets sys.path for the bsfp4 wrapper and gives ExpertMM4 (_emm)
from fl_bsfp4 import B, RM
# convert_bsfp4 is imported lazily in _prepare (base runs do not touch it)

CACHE = Path(os.environ.get("Q4_GQB_CACHE", "/out/ttcache_gqb"))
QSA_CACHE = Path(os.environ.get("Q4_QSA_BSFP4_CACHE", "/out/qsa_bsfp4"))
_COUNT = {}
_PRINTED = [False]
_PRINTED_OUT0 = [False]
_EMM_GQB = {}


def _emm_gqb(mesh, rect):
    if rect not in _EMM_GQB:
        _EMM_GQB[rect] = B.ExpertMM4(mesh, rect=rect, D=int(os.environ.get("Q4_GQB_D", "2")),
                                     RB=int(os.environ.get("Q4_GQB_RB", "16")))
    return _EMM_GQB[rect]


def enabled():
    return os.environ.get("Q4_GQB", "1") == "1"


def _tag(kind):
    n = _COUNT.get(kind, 0)
    _COUNT[kind] = n + 1
    return f"{kind}{n:02d}"


def _prepare(name, Wnk, cache_dir=None):
    """Wnk: torch [N, K] (output rows). Converts once; writes codes/scales/ok.json into cache_dir/name (tmp + rename)."""
    d = (cache_dir or CACHE) / name
    if (d / "ok.json").exists() and (d / "codes.npy").exists() and (d / "scales.npy").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    N, K = Wnk.shape
    assert N % 32 == 0 and K % 32 == 0 and K % 16 == 0, (N, K)
    from convert_bsfp4 import roundtrip  # quantise + pack + unpack check, one matrix
    r = roundtrip(Wnk.double().numpy())
    for kind, arr in (("codes", r["codes"]), ("scales", r["spage"])):
        np.save(d / f"{kind}.tmp.npy", np.ascontiguousarray(arr))
        os.replace(d / f"{kind}.tmp.npy", d / f"{kind}.npy")
    info = dict(name=name, N=N, K=K, rel=r["rel"], cos=r["cos"], nib_mis=r["nib_mis"], sb_mis=r["sb_mis"], g_rel=r["g_rel"])
    (d / "ok.json.tmp").write_text(json.dumps(info, indent=1))
    os.replace(d / "ok.json.tmp", d / "ok.json")
    print(f"[GQB convert] {name} N={N} K={K} rel={r['rel']:.4g} cos={r['cos']:.6f} nib_mis={r['nib_mis']} sb_mis={r['sb_mis']}",
          flush=True)


def _load(mesh, name, N, K, cache_dir=None, bt=None):
    d = (cache_dir or CACHE) / name
    codes = np.load(d / "codes.npy", mmap_mode="r")
    scales = np.load(d / "scales.npy", mmap_mode="r")
    KT, NT = K // 32, N // 32
    bt = bt or B.BT
    NB = KT // bt
    ext, goff, spg = B.s_layout(KT)
    assert codes.shape == (NT, KT, 512), (name, codes.shape)
    assert scales.shape == (NT, spg), (name, scales.shape, spg)
    c = torch.from_numpy(np.ascontiguousarray(codes).reshape(NT * NB, bt * 512)).view(torch.int32)
    s = torch.from_numpy(np.ascontiguousarray(scales).reshape(NT, spg)).view(torch.int32)
    ct = ttnn.as_tensor(c.reshape(1, 1, NT * NB, bt * 128), dtype=ttnn.uint32, layout=RM, device=mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    st = ttnn.as_tensor(s.reshape(1, 1, NT, spg // 4), dtype=ttnn.uint32, layout=RM, device=mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w = B.BsW(ct, st, K, N, spg, goff)
    if bt != B.BT:
        w.bt = bt
    return w


class GqbLin:
    """x [1, 1, R, K] (R = 1) -> [1, 1, 1, N] bf16, L1. Same call shape as fl_dram.DramLin."""

    def __init__(self, mesh, name, N, K, fallback, cache_dir=None, rect=None, bt=None):
        self.mesh, self.N, self.K, self.fallback = mesh, N, K, fallback
        fast = os.environ.get("Q4_GQB_FAST", "0") == "1"
        if bt is None and fast:
            bt = int(os.environ.get("Q4_GQB_BT", "4"))
        if rect is None and fast:
            rect = os.environ.get("Q4_GQB_RECT", "8x10")
        self.w = _load(mesh, name, N, K, cache_dir=cache_dir, bt=bt)
        self.emm = _emm_gqb(mesh, rect) if rect is not None else fl_bsfp4._emm(mesh)
        z = ttnn.from_torch(torch.zeros(1, 1, 1, 32, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=RM, device=mesh)
        self.ids = ttnn.to_layout(ttnn.typecast(z, ttnn.uint16), RM)

    def __call__(self, x):
        if x.shape[-2] != 1:
            return self.fallback(x)
        if not _PRINTED[0]:
            _PRINTED[0] = True
            tag = f" FAST(rect={self.emm.w}x{self.emm.h} bt={getattr(self.w, 'bt', B.BT)})" if os.environ.get("Q4_GQB_FAST", "0") == "1" else ""
            print(f"[LEVER GQB active] bsfp4 dense GDN projection N={self.N} K={self.K}{tag}", flush=True)
        xl = x if x.memory_config().buffer_type == ttnn.BufferType.L1 else ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
        y = self.emm(xl, self.w, self.ids, 1, True)           # [1, 1, 1, N] from the expert kernel
        # pb37b: the bf8 path returns the input's rank ([1, R, N] in gdn_rows_q); match it (ttnn.slice needs it)
        return ttnn.reshape(y, tuple(x.shape)[:-1] + (self.N,))


def make_qsa_qkv(mesh, layer_idx, Wnk_host):
    """Q4_QSA_BSFP4 (default off): QSA [wq|wk|wv] ([N=9216, K=2048]) as bsfp4 GqbLin (10x10, bt=4)."""
    N, K = Wnk_host.shape
    name = f"qsa_qkv_L{layer_idx:02d}.N{N}.K{K}"
    _prepare(name, Wnk_host, cache_dir=QSA_CACHE)
    rect = os.environ.get("Q4_QSA_BSFP4_RECT", "10x10")
    bt = int(os.environ.get("Q4_QSA_BSFP4_BT", "4"))
    return GqbLin(mesh, name, N, K, fallback=None, cache_dir=QSA_CACHE, rect=rect, bt=bt)


def make_in(mesh, Wkn_host, fallback):
    """In-proj: Wkn_host torch [K=H, npad] (the padded concatenation InProjDS uploads). Returns GqbLin or None."""
    if not enabled():
        return None
    K, N = Wkn_host.shape
    name = _tag("inproj") + f".N{N}.K{K}"
    _prepare(name, Wkn_host.T.contiguous().float())
    return GqbLin(mesh, name, N, K, fallback)


def make_out(mesh, w_dev, fallback):
    """Out-proj: w_dev the device weight of DramLin (torch view [K, N]). Returns GqbLin or None."""
    if not enabled():
        return None
    if os.environ.get("Q4_GQB_OUT0", "1") == "1":
        # pb56: GDN out-proj stays on the pre-GQB bf8 dense matmul (DramLin, same weight and program config)
        if not _PRINTED_OUT0[0]:
            _PRINTED_OUT0[0] = True
            print("[LEVER GQBOUT0 active] GDN out-proj on the bf8 dense path (pre-GQB), in-proj stays bsfp4", flush=True)
        return None
    Wkn = ttnn.to_torch(ttnn.get_device_tensors(w_dev)[0]).float()
    K, N = Wkn.shape
    name = _tag("oproj") + f".N{N}.K{K}"
    _prepare(name, Wkn.T.contiguous())
    return GqbLin(mesh, name, N, K, fallback)
