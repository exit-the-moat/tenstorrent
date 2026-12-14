# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# fl_bf4bf8.py: Single-Copy Native BF4/BF8 MoE Pool (Q4_EMMV_BF4BF8=1, default OFF).
# Replaces BsPool across ND=1, ND=2 (EP2), and ND=4 (EP4) with ONE single copy of native
# PfgMoE-format packed DRAM weight buffers (w_gu bfloat4_b 4608B/pg, w_dn bfloat8_b 4352B/pg
# or bfloat4_b 4608B/pg) shared across prefill (PfgMoE), plain decode (M=1), DFlash2 verify
# (M=8), and B=4 batched DFlash2 (M=32) via ExpertMMV_BF4BF8.
#
# Universal Compact Disk Cache (Q4_EMMV_BF_CACHE=1):
#   /out/bf4bf8_uni_{mode}/L{00..39}.{gu,dn}.bin  (~21.9 GiB TOTAL for all 40L!)
#   ONE single cache serves EP=1, EP=2, AND EP=4 (plus optional ~88 MiB sh_gu/sh_dn for Q4_SH9=1),
#   loading all 40 layers in ~10-15s with zero CPU tiling/quantization!
#
# VRAM per card (40 layers, bf4_bf8 SRC=hf):
#   ND=1: ~22.2 GB  |  ND=2 (EP2): 11.1 GB/card  |  ND=4 (EP4): 5.55 GB/card
# Zero duplicate BsPool weights!

from concurrent.futures import ThreadPoolExecutor
import gc
import os
import sys
import time
import numpy as np
import torch
import ttnn

_HERE = os.path.dirname(os.path.abspath(__file__))
_WRAP = os.path.join(_HERE, "bsfp4", "wrapper")
_KDIR = os.path.join(_HERE, "bsfp4", "kernels")
if _WRAP not in sys.path:
    sys.path.insert(0, _WRAP)

import flash_cfg as C_
from emmv_bf import ExpertMMV_BF4BF8, emmv_bf4bf8_enabled

E, H, I, K = 256, 2048, 512, 8
RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG

ENABLED = emmv_bf4bf8_enabled()
SH9 = os.environ.get("Q4_SH9", "0") == "1"
BF_MODE = os.environ.get("Q4_EMMV_BF_MODE", "bf4_bf8").lower()   # "bf4_bf8" (default) or "bf4_bf4"
BF_FID = os.environ.get("Q4_EMMV_BF_FID", "HiFi2")
BF_FP32 = os.environ.get("Q4_EMMV_BF_FP32", "1") == "1"
BF_CACHE = os.environ.get("Q4_EMMV_BF_CACHE", "0") == "1"
TP_MOE = os.environ.get("Q4_TP_MOE", "0") == "1"
EP4_K4_REP2 = os.environ.get("Q4_EP4_K4_REP2", "0") == "1"

K4_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
K4_REM_PAIR = (0, 5, 1, 4)


def _k4_pair_of(e: int) -> int:
    return (e % 6) if e < 252 else K4_REM_PAIR[e - 252]


def build_k4_rep2_layout(num_experts: int = E):
    """Return (card_experts[4][128], slot_lut[4][num_experts]) for 2x-replicated K4 6-pair balanced EP4."""
    assert num_experts == 256, f"K4_REP2 requires E=256, got {num_experts}"
    card_experts = [[], [], [], []]
    slot_lut = np.full((4, num_experts), 0xFF, dtype=np.uint8)
    for e in range(num_experts):
        a, b = K4_PAIRS[_k4_pair_of(e)]
        for c in (a, b):
            slot_lut[c, e] = len(card_experts[c])
            card_experts[c].append(e)
    for c in range(4):
        assert len(card_experts[c]) == 128, f"card {c} got {len(card_experts[c])} != 128"
    return [np.asarray(x, dtype=np.int64) for x in card_experts], slot_lut

_RUNNERS = {}
_REPACK_CACHE = {}


def get_runner(dev, ep_n: int, k: int = K, fid: str = None, fp32_acc: bool = None, tp_moe: int = 1, k4_rep2: bool = None):
    """Shared per-mesh ExpertMMV_BF4BF8 runner (one persistent 4.5 MB mid_w scratch across all 40 layers)."""
    fid_s = BF_FID if fid is None else fid
    fp32_b = BF_FP32 if fp32_acc is None else bool(fp32_acc)
    k4_b = EP4_K4_REP2 if k4_rep2 is None else bool(k4_rep2)
    if k4_b:
        assert int(tp_moe) == 1, "Q4_EP4_K4_REP2=1 is mutually exclusive with Q4_TP_MOE=1"
        assert int(ep_n) == 4, f"Q4_EP4_K4_REP2=1 requires ep_n=4, got {ep_n}"
    eff_ep = 1 if int(tp_moe) > 1 else int(ep_n)
    key = (id(dev), eff_ep, int(k), fid_s, fp32_b, int(tp_moe), bool(k4_b))
    r = _RUNNERS.get(key)
    if r is None:
        r = ExpertMMV_BF4BF8(dev, ep_n=eff_ep, fid=fid_s, fp32_acc=fp32_b, k=k, tp_moe=int(tp_moe), k4_rep2=k4_b)
        _RUNNERS[key] = r
    return r


def _repack_tile_to_pages(mesh, src_tile, wtb: int, pt: int, n_pages: int):
    """Repack TILE_LAYOUT tensor into PfgMoE/ExpertMMV_BF4BF8 packed raw RM pages (pt*wtb bytes/page)."""
    k = id(mesh)
    meta = _REPACK_CACHE.get(k)
    if meta is None:
        g = mesh.compute_with_storage_grid_size()
        nc = g.x * g.y
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
        rta = ttnn.RuntimeArgs()
        for y in range(g.y):
            for x in range(g.x):
                rta[x][y] = [y * g.x + x]
        meta = (nc, crs, rta)
        _REPACK_CACHE[k] = meta
    nc, crs, rta = meta

    dst = ttnn.empty((1, 1, n_pages, pt * wtb), dtype=ttnn.uint8, layout=RM,
                     device=mesh, memory_config=DRAM)
    cb = ttnn.CBDescriptor(
        total_size=2 * pt * wtb, core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint8, page_size=pt * wtb)],
    )
    acc = (ttnn.TensorAccessorArgs(src_tile).get_compile_time_args()
           + ttnn.TensorAccessorArgs(dst).get_compile_time_args())
    kd = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "repack_pages_dm.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[wtb, pt, nc] + acc,
        runtime_args=rta,
        common_runtime_args=[src_tile.buffer_address(), dst.buffer_address(), n_pages],
        config=ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
        ),
    )
    ttnn.generic_op([src_tile, dst], ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=[cb]))
    return dst


def _pack_gu_shard(gu_t: torch.Tensor) -> torch.Tensor:
    """[e_cnt, 1024, 2048] -> [1, 1, e_cnt * 16 * 32, 128 * 32] (exact PfgMoE interleaved gate/up tile order)."""
    e_cnt = gu_t.shape[0]
    return (gu_t.reshape(e_cnt, 2, 16, 32, 64, 32)
            .permute(0, 2, 3, 4, 1, 5).contiguous()
            .reshape(1, 1, e_cnt * 16 * 32, 128 * 32))


def _pack_dn_shard(dn_t: torch.Tensor) -> torch.Tensor:
    """[e_cnt, 2048, 512] -> [1, 1, e_cnt * 64 * 32, 16 * 32]."""
    e_cnt = dn_t.shape[0]
    return dn_t.contiguous().reshape(1, 1, e_cnt * 64 * 32, 16 * 32)


def _mode_geom(mode_s: str):
    dt_gu = ttnn.bfloat4_b
    dt_dn = ttnn.bfloat4_b if mode_s == "bf4_bf4" else ttnn.bfloat8_b
    wtb_gu, pt_gu = 576, 8
    wtb_dn, pt_dn = (576, 8) if dt_dn == ttnn.bfloat4_b else (1088, 4)
    pg_exp_gu = 16 * (128 // pt_gu)   # 256
    pg_exp_dn = 64 * (16 // pt_dn)    # 256 (bf8) or 128 (bf4)
    pgb_gu = pt_gu * wtb_gu           # 4608
    pgb_dn = pt_dn * wtb_dn           # 4352 (bf8) or 4608 (bf4)
    return dt_gu, dt_dn, wtb_gu, pt_gu, wtb_dn, pt_dn, pg_exp_gu, pg_exp_dn, pgb_gu, pgb_dn


def _uni_cache_dir(mode_s: str) -> str:
    out_root = os.environ.get("Q4_CACHE_DIR", "/out")
    return os.environ.get("Q4_EMMV_BF_CACHEDIR", f"{out_root}/bf4bf8_uni_{mode_s}")


def _uni_paths(cdir: str, layer: int):
    return (
        os.path.join(cdir, f"L{layer:02d}.gu.bin"),
        os.path.join(cdir, f"L{layer:02d}.dn.bin"),
        os.path.join(cdir, f"L{layer:02d}.sh_gu.bin"),
        os.path.join(cdir, f"L{layer:02d}.sh_dn.bin"),
    )


def _atomic_write_u8(path: str, arr: np.ndarray):
    tmp = f"{path}.tmp.{os.getpid()}"
    np.ascontiguousarray(arr, dtype=np.uint8).tofile(tmp)
    os.replace(tmp, path)


_UNI_SCRATCH = {}


def _read_into_u8(path: str, buf: np.ndarray):
    with open(path, "rb", buffering=0) as fh:
        mv = memoryview(buf).cast("B")
        n = 0
        tot = len(mv)
        while n < tot:
            r = fh.readinto(mv[n:])
            if not r:
                raise EOFError(f"Short read on {path}: {n}/{tot}")
            n += r


def _fadvise_willneed(path: str):
    try:
        if os.path.exists(path):
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
            finally:
                os.close(fd)
    except OSError:
        pass


def _upload_from_uni_bins(mesh, ep_n: int, nd: int, use_sh9: bool,
                          gu_bin: str, dn_bin: str, sh_gu_bin: str, sh_dn_bin: str,
                          pg_exp_gu: int, pg_exp_dn: int, pgb_gu: int, pgb_dn: int,
                          layer: int = -1, cdir: str = "", tp_moe: int = 1, k4_rep2: bool = False):
    """Fast direct upload from universal [256, pg_exp, pgb] raw uint8 binary cache to ND=1/2/4 DRAM.
    Reuses pre-allocated page-faulted host buffers + async NVMe fadvise prefetch for <15s 40-layer load!"""
    if cdir and 0 <= layer < C_.NL - 1:
        ng, ndn, _, _ = _uni_paths(cdir, layer + 1)
        _fadvise_willneed(ng)
        _fadvise_willneed(ndn)

    e_loc = E // ep_n
    gu_key = ("gu", E, pg_exp_gu, pgb_gu)
    dn_key = ("dn", E, pg_exp_dn, pgb_dn)
    gu_np = _UNI_SCRATCH.get(gu_key)
    if gu_np is None:
        gu_np = np.empty((E, pg_exp_gu, pgb_gu), dtype=np.uint8)
        _UNI_SCRATCH[gu_key] = gu_np
    dn_np = _UNI_SCRATCH.get(dn_key)
    if dn_np is None:
        dn_np = np.empty((E, pg_exp_dn, pgb_dn), dtype=np.uint8)
        _UNI_SCRATCH[dn_key] = dn_np

    _read_into_u8(gu_bin, gu_np)
    _read_into_u8(dn_bin, dn_np)
    sh_gu_np = np.fromfile(sh_gu_bin, dtype=np.uint8).reshape(1, pg_exp_gu, pgb_gu) if use_sh9 else None
    sh_dn_np = np.fromfile(sh_dn_bin, dtype=np.uint8).reshape(1, pg_exp_dn, pgb_dn) if use_sh9 else None

    if int(tp_moe) == 4 and nd == 4:
        assert pgb_gu == 4608 and pg_exp_gu == 256 and ((pgb_dn == 4352 and pg_exp_dn == 256) or (pgb_dn == 4608 and pg_exp_dn == 128))
        pgb_dn_loc = 2304 if (pgb_dn == 4608 and pg_exp_dn == 128) else pgb_dn
        e_tot = E + (1 if use_sh9 else 0)
        pg_g_loc, pg_d_loc = 64, 64
        gsh_k = ("gsh_tp4", nd, e_tot, pg_g_loc, pgb_gu)
        dsh_k = ("dsh_tp4", nd, e_tot, pg_d_loc, pgb_dn_loc)
        gu_sh = _UNI_SCRATCH.get(gsh_k)
        if gu_sh is None:
            gu_sh = np.empty((nd, 1, e_tot * pg_g_loc, pgb_gu), dtype=np.uint8)
            _UNI_SCRATCH[gsh_k] = gu_sh
        dn_sh = _UNI_SCRATCH.get(dsh_k)
        if dn_sh is None:
            dn_sh = np.empty((nd, 1, e_tot * pg_d_loc, pgb_dn_loc), dtype=np.uint8)
            _UNI_SCRATCH[dsh_k] = dn_sh
        g4 = gu_np.reshape(E, 16, 16, pgb_gu)
        d4 = dn_np.reshape(E, 64, 4, pgb_dn_loc)
        sg4 = sh_gu_np.reshape(1, 16, 16, pgb_gu) if use_sh9 else None
        sd4 = sh_dn_np.reshape(1, 64, 4, pgb_dn_loc) if use_sh9 else None
        for card in range(4):
            gu_sh[card, 0, :E * pg_g_loc] = g4[:, card * 4:(card + 1) * 4, :, :].reshape(E * pg_g_loc, pgb_gu)
            dn_sh[card, 0, :E * pg_d_loc] = d4[:, :, card:card + 1, :].reshape(E * pg_d_loc, pgb_dn_loc)
            if use_sh9:
                gu_sh[card, 0, E * pg_g_loc:] = sg4[:, card * 4:(card + 1) * 4, :, :].reshape(pg_g_loc, pgb_gu)
                dn_sh[card, 0, E * pg_d_loc:] = sd4[:, :, card:card + 1, :].reshape(pg_d_loc, pgb_dn_loc)
        w_gu = ttnn.from_torch(
            torch.from_numpy(gu_sh), dtype=ttnn.uint8, layout=RM, device=mesh,
            memory_config=DRAM, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        w_dn = ttnn.from_torch(
            torch.from_numpy(dn_sh), dtype=ttnn.uint8, layout=RM, device=mesh,
            memory_config=DRAM, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
    elif k4_rep2:
        assert nd == 4 and ep_n == 4 and int(tp_moe) == 1 and not use_sh9, (
            f"K4_REP2 requires nd=4, ep_n=4, tp_moe=1, sh9=0 (got nd={nd}, ep_n={ep_n}, tp_moe={tp_moe}, sh9={use_sh9})"
        )
        e_k4 = 128
        gsh_k = ("gsh_k4", nd, e_k4, pg_exp_gu, pgb_gu)
        dsh_k = ("dsh_k4", nd, e_k4, pg_exp_dn, pgb_dn)
        gu_sh = _UNI_SCRATCH.get(gsh_k)
        if gu_sh is None:
            gu_sh = np.empty((nd, 1, e_k4 * pg_exp_gu, pgb_gu), dtype=np.uint8)
            _UNI_SCRATCH[gsh_k] = gu_sh
        dn_sh = _UNI_SCRATCH.get(dsh_k)
        if dn_sh is None:
            dn_sh = np.empty((nd, 1, e_k4 * pg_exp_dn, pgb_dn), dtype=np.uint8)
            _UNI_SCRATCH[dsh_k] = dn_sh
        card_exps, _ = build_k4_rep2_layout(E)
        for card in range(nd):
            idx = card_exps[card]
            gu_sh[card, 0] = gu_np[idx].reshape(e_k4 * pg_exp_gu, pgb_gu)
            dn_sh[card, 0] = dn_np[idx].reshape(e_k4 * pg_exp_dn, pgb_dn)
        w_gu = ttnn.from_torch(
            torch.from_numpy(gu_sh), dtype=ttnn.uint8, layout=RM, device=mesh,
            memory_config=DRAM, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        w_dn = ttnn.from_torch(
            torch.from_numpy(dn_sh), dtype=ttnn.uint8, layout=RM, device=mesh,
            memory_config=DRAM, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
    elif ep_n > 1 and nd >= ep_n:
        e_tot = e_loc + (1 if use_sh9 else 0)
        gsh_k = ("gsh", nd, e_tot, pg_exp_gu, pgb_gu)
        dsh_k = ("dsh", nd, e_tot, pg_exp_dn, pgb_dn)
        gu_sh = _UNI_SCRATCH.get(gsh_k)
        if gu_sh is None:
            gu_sh = np.empty((nd, 1, e_tot * pg_exp_gu, pgb_gu), dtype=np.uint8)
            _UNI_SCRATCH[gsh_k] = gu_sh
        dn_sh = _UNI_SCRATCH.get(dsh_k)
        if dn_sh is None:
            dn_sh = np.empty((nd, 1, e_tot * pg_exp_dn, pgb_dn), dtype=np.uint8)
            _UNI_SCRATCH[dsh_k] = dn_sh
        for card in range(nd):
            c_ep = card % ep_n
            gu_sh[card, 0, :e_loc * pg_exp_gu] = gu_np[c_ep::ep_n].reshape(e_loc * pg_exp_gu, pgb_gu)
            dn_sh[card, 0, :e_loc * pg_exp_dn] = dn_np[c_ep::ep_n].reshape(e_loc * pg_exp_dn, pgb_dn)
            if use_sh9:
                if c_ep == 0:
                    gu_sh[card, 0, e_loc * pg_exp_gu:] = sh_gu_np[0]
                    dn_sh[card, 0, e_loc * pg_exp_dn:] = sh_dn_np[0]
                else:
                    gu_sh[card, 0, e_loc * pg_exp_gu:] = 0
                    dn_sh[card, 0, e_loc * pg_exp_dn:] = 0
        w_gu = ttnn.from_torch(
            torch.from_numpy(gu_sh), dtype=ttnn.uint8, layout=RM, device=mesh,
            memory_config=DRAM, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        w_dn = ttnn.from_torch(
            torch.from_numpy(dn_sh), dtype=ttnn.uint8, layout=RM, device=mesh,
            memory_config=DRAM, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
    else:
        if use_sh9:
            gu_full = np.concatenate([gu_np, sh_gu_np], axis=0).reshape(1, 1, (E + 1) * pg_exp_gu, pgb_gu)
            dn_full = np.concatenate([dn_np, sh_dn_np], axis=0).reshape(1, 1, (E + 1) * pg_exp_dn, pgb_dn)
        else:
            gu_full = gu_np.reshape(1, 1, E * pg_exp_gu, pgb_gu)
            dn_full = dn_np.reshape(1, 1, E * pg_exp_dn, pgb_dn)
        w_gu = ttnn.from_torch(torch.from_numpy(gu_full), dtype=ttnn.uint8, layout=RM, device=mesh, memory_config=DRAM)
        w_dn = ttnn.from_torch(torch.from_numpy(dn_full), dtype=ttnn.uint8, layout=RM, device=mesh, memory_config=DRAM)
    if layer == C_.NL - 1:
        _UNI_SCRATCH.clear()
    return w_gu, w_dn


def _load_hf_experts_parallel(layer: int, use_sh9: bool):
    """Load & dequantize Layer L HF FP8 expert weights with bounded thread parallelism (opening each shard ONCE)."""
    from safetensors import safe_open
    from flash_card import MD, PFX, WMAP
    from wload import FP8_DTYPES, load_bf16

    p = f"{PFX}layers.{layer}.mlp.experts."
    keys = [f"{p}{e}.{nm}.weight" for e in range(E) for nm in ("gate_proj", "up_proj", "down_proj")]
    if use_sh9:
        sp = f"{PFX}layers.{layer}.mlp.shared_expert."
        keys += [f"{sp}gate_proj.weight", f"{sp}up_proj.weight", f"{sp}down_proj.weight"]

    # Collect needed weight + scale keys grouped by safetensors file so each file opens ONCE
    all_keys = list(keys)
    for k in keys:
        for suf in ("_scale_inv", "_scale"):
            sk = k + suf
            if sk in WMAP:
                all_keys.append(sk)
    byf = {}
    for n in all_keys:
        byf.setdefault(WMAP[n], []).append(n)
    raw = {}
    for f, ns in byf.items():
        with safe_open(f"{MD}/{f}", framework="pt") as fh:
            for n in ns:
                raw[n] = fh.get_tensor(n)

    def _get(k):
        if k in raw:
            return raw[k]
        with safe_open(f"{MD}/{WMAP[k]}", framework="pt") as fh:
            return fh.get_tensor(k)

    fp8_names = [n for n in keys if raw[n].dtype in FP8_DTYPES]
    workers = max(1, int(os.environ.get("Q4_EMMV_BF_WORKERS", "4")))
    if workers > 1 and fp8_names:
        def _deq(n):
            return n, load_bf16(_get, n)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for n, t in ex.map(_deq, fp8_names):
                raw[n] = t
    else:
        for n in fp8_names:
            raw[n] = load_bf16(_get, n)

    gu_all = torch.empty((E, 1024, 2048), dtype=torch.bfloat16)
    dn_all = torch.empty((E, 2048, 512), dtype=torch.bfloat16)
    for e in range(E):
        gu_all[e, :512] = raw[f"{p}{e}.gate_proj.weight"]
        gu_all[e, 512:] = raw[f"{p}{e}.up_proj.weight"]
        dn_all[e] = raw[f"{p}{e}.down_proj.weight"]

    sh_gu = sh_dn = None
    if use_sh9:
        sp = f"{PFX}layers.{layer}.mlp.shared_expert."
        sh_gu = torch.cat([raw[f"{sp}gate_proj.weight"], raw[f"{sp}up_proj.weight"]], dim=0).unsqueeze(0).to(torch.bfloat16)
        sh_dn = raw[f"{sp}down_proj.weight"].unsqueeze(0).to(torch.bfloat16)
    del raw
    return gu_all, dn_all, sh_gu, sh_dn


def _save_uni_cache_from_dev(w_gu, w_dn, ep_n: int, use_sh9: bool,
                             gu_bin: str, dn_bin: str, sh_gu_bin: str, sh_dn_bin: str,
                             pg_exp_gu: int, pg_exp_dn: int, pgb_gu: int, pgb_dn: int):
    """Extract canonical [256, pg_exp, pgb] raw uint8 arrays from device tensor(s) and write atomically."""
    os.makedirs(os.path.dirname(gu_bin), exist_ok=True)
    e_loc = E // ep_n
    gu_dts = ttnn.get_device_tensors(w_gu)
    dn_dts = ttnn.get_device_tensors(w_dn)

    if ep_n == 1 or len(gu_dts) == 1:
        g_arr = ttnn.to_torch(gu_dts[0]).numpy().reshape(-1, pg_exp_gu, pgb_gu)
        d_arr = ttnn.to_torch(dn_dts[0]).numpy().reshape(-1, pg_exp_dn, pgb_dn)
        _atomic_write_u8(gu_bin, g_arr[:E])
        _atomic_write_u8(dn_bin, d_arr[:E])
        if use_sh9:
            _atomic_write_u8(sh_gu_bin, g_arr[E:E + 1])
            _atomic_write_u8(sh_dn_bin, d_arr[E:E + 1])
    else:
        g_full = np.empty((E, pg_exp_gu, pgb_gu), dtype=np.uint8)
        d_full = np.empty((E, pg_exp_dn, pgb_dn), dtype=np.uint8)
        sh_g = sh_d = None
        for c in range(ep_n):
            ga = ttnn.to_torch(gu_dts[c]).numpy().reshape(-1, pg_exp_gu, pgb_gu)
            da = ttnn.to_torch(dn_dts[c]).numpy().reshape(-1, pg_exp_dn, pgb_dn)
            g_full[c::ep_n] = ga[:e_loc]
            d_full[c::ep_n] = da[:e_loc]
            if use_sh9 and c == 0:
                sh_g = ga[e_loc:e_loc + 1].copy()
                sh_d = da[e_loc:e_loc + 1].copy()
        _atomic_write_u8(gu_bin, g_full)
        _atomic_write_u8(dn_bin, d_full)
        if use_sh9 and sh_g is not None:
            _atomic_write_u8(sh_gu_bin, sh_g)
            _atomic_write_u8(sh_dn_bin, sh_d)


def load_native_hf(mesh, layer: int, ep_n: int, mode: str = None, sh9: bool = None, use_cache: bool = None, tp_moe: int = 1, k4_rep2: bool = False):
    """Load ONE single copy of native BF4/BF8 packed MoE weights for layer L directly from HF FP8 checkpoint
    (or fast universal raw binary cache when Q4_EMMV_BF_CACHE=1).

    Layout matches PfgMoE._convert_hf2bf byte-for-byte for local experts 0..E/ep_n-1.
    When sh9=True, appends shared_expert at local slot E/ep_n on card 0 (zero dummy on cards 1..ep_n-1).
    """
    mode_s = BF_MODE if mode is None else mode.lower()
    use_sh9 = SH9 if sh9 is None else bool(sh9)
    do_cache = BF_CACHE if use_cache is None else bool(use_cache)
    assert ep_n in (1, 2, 4), f"Unsupported ep_n={ep_n}"
    assert mode_s in ("bf4_bf8", "bf4_bf4"), f"Unsupported mode={mode_s}"

    dt_gu, dt_dn, wtb_gu, pt_gu, wtb_dn, pt_dn, pg_exp_gu, pg_exp_dn, pgb_gu, pgb_dn = _mode_geom(mode_s)
    nd = mesh.get_num_devices() if hasattr(mesh, "get_num_devices") else 1
    if k4_rep2:
        assert nd == 4 and ep_n == 4 and int(tp_moe) == 1 and not use_sh9, (
            f"Q4_EP4_K4_REP2=1 requires ND=4, ep_n=4, TP_MOE=0, Q4_SH9=0 (got nd={nd}, ep_n={ep_n}, tp_moe={tp_moe}, sh9={use_sh9})"
        )
        e_loc = 128
    else:
        e_loc = E // ep_n
    e_tot = e_loc + (1 if use_sh9 else 0)

    cdir = _uni_cache_dir(mode_s)
    gu_bin, dn_bin, sh_gu_bin, sh_dn_bin = _uni_paths(cdir, layer)
    exp_gu_bytes = E * pg_exp_gu * pgb_gu
    exp_dn_bytes = E * pg_exp_dn * pgb_dn
    have_base = (
        os.path.exists(gu_bin) and os.path.exists(dn_bin)
        and os.path.getsize(gu_bin) == exp_gu_bytes
        and os.path.getsize(dn_bin) == exp_dn_bytes
    )
    have_sh = (not use_sh9) or (
        os.path.exists(sh_gu_bin) and os.path.exists(sh_dn_bin)
        and os.path.getsize(sh_gu_bin) == pg_exp_gu * pgb_gu
        and os.path.getsize(sh_dn_bin) == pg_exp_dn * pgb_dn
    )
    if do_cache and have_base and have_sh:
        return _upload_from_uni_bins(
            mesh, ep_n, nd, use_sh9, gu_bin, dn_bin, sh_gu_bin, sh_dn_bin,
            pg_exp_gu, pg_exp_dn, pgb_gu, pgb_dn, layer=layer, cdir=cdir, tp_moe=tp_moe, k4_rep2=k4_rep2,
        )

    gu_all, dn_all, sh_gu, sh_dn = _load_hf_experts_parallel(layer, use_sh9)

    if ep_n > 1 and nd >= ep_n:
        card_exps = build_k4_rep2_layout(E)[0] if k4_rep2 else None
        gu_shards, dn_shards = [], []
        for card in range(nd):
            idx = card_exps[card] if k4_rep2 else list(range(card % ep_n, E, ep_n))
            g_c = gu_all[idx]
            d_c = dn_all[idx]
            if use_sh9:
                if (card % ep_n) == 0:
                    g_c = torch.cat([g_c, sh_gu], dim=0)
                    d_c = torch.cat([d_c, sh_dn], dim=0)
                else:
                    g_c = torch.cat([g_c, torch.zeros_like(sh_gu)], dim=0)
                    d_c = torch.cat([d_c, torch.zeros_like(sh_dn)], dim=0)
            gu_shards.append(_pack_gu_shard(g_c))
            dn_shards.append(_pack_dn_shard(d_c))
        t_gu = ttnn.from_torch(
            torch.cat(gu_shards, dim=0), dtype=dt_gu, layout=TILE, device=mesh,
            memory_config=DRAM, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        t_dn = ttnn.from_torch(
            torch.cat(dn_shards, dim=0), dtype=dt_dn, layout=TILE, device=mesh,
            memory_config=DRAM, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        del gu_shards, dn_shards
    else:
        g_c = gu_all
        d_c = dn_all
        if use_sh9:
            g_c = torch.cat([g_c, sh_gu], dim=0)
            d_c = torch.cat([d_c, sh_dn], dim=0)
        t_gu = ttnn.from_torch(_pack_gu_shard(g_c), dtype=dt_gu, layout=TILE, device=mesh, memory_config=DRAM)
        t_dn = ttnn.from_torch(_pack_dn_shard(d_c), dtype=dt_dn, layout=TILE, device=mesh, memory_config=DRAM)

    del gu_all, dn_all, sh_gu, sh_dn
    w_gu = _repack_tile_to_pages(mesh, t_gu, wtb_gu, pt_gu, e_tot * pg_exp_gu)
    w_dn = _repack_tile_to_pages(mesh, t_dn, wtb_dn, pt_dn, e_tot * pg_exp_dn)
    ttnn.deallocate(t_gu)
    ttnn.deallocate(t_dn)
    gc.collect()

    if do_cache and not k4_rep2:
        _save_uni_cache_from_dev(
            w_gu, w_dn, ep_n, use_sh9, gu_bin, dn_bin, sh_gu_bin, sh_dn_bin,
            pg_exp_gu, pg_exp_dn, pgb_gu, pgb_dn,
        )
    return w_gu, w_dn


def build_universal_cache(mesh, mode: str = "bf4_bf8", layers=None, include_sh: bool = True):
    """Build universal raw binary cache (~21.9 GiB for all 40 layers, serving EP=1/2/4 x sh9=0/1)
    with < 3 GB peak host RAM (one layer at a time on a single card)."""
    mode_s = mode.lower()
    dt_gu, dt_dn, wtb_gu, pt_gu, wtb_dn, pt_dn, pg_exp_gu, pg_exp_dn, pgb_gu, pgb_dn = _mode_geom(mode_s)
    cdir = _uni_cache_dir(mode_s)
    os.makedirs(cdir, exist_ok=True)
    layer_list = list(range(C_.NL)) if layers is None else list(layers)
    t_all = time.time()
    built = 0
    for L in layer_list:
        gu_bin, dn_bin, sh_gu_bin, sh_dn_bin = _uni_paths(cdir, L)
        have_base = (
            os.path.exists(gu_bin) and os.path.exists(dn_bin)
            and os.path.getsize(gu_bin) == E * pg_exp_gu * pgb_gu
            and os.path.getsize(dn_bin) == E * pg_exp_dn * pgb_dn
        )
        have_sh = (not include_sh) or (
            os.path.exists(sh_gu_bin) and os.path.exists(sh_dn_bin)
            and os.path.getsize(sh_gu_bin) == pg_exp_gu * pgb_gu
            and os.path.getsize(sh_dn_bin) == pg_exp_dn * pgb_dn
        )
        if have_base and have_sh:
            continue
        t0 = time.time()
        w_gu, w_dn = load_native_hf(mesh, L, ep_n=1, mode=mode_s, sh9=include_sh, use_cache=True)
        ttnn.deallocate(w_gu)
        ttnn.deallocate(w_dn)
        gc.collect()
        built += 1
        print(f"[bf4bf8-cache] L{L:02d} built in {time.time()-t0:.2f}s (elapsed {time.time()-t_all:.1f}s)", flush=True)
    print(f"[bf4bf8-cache] done ({built} newly built, dir={cdir}) in {time.time()-t_all:.1f}s", flush=True)


class Bf4Bf8Pool:
    """Single-copy native BF4/BF8 MoE pool (replaces BsPool when Q4_EMMV_BF4BF8=1).

    Exposes:
      - w_gu, w_dn, native_w = (w_gu, w_dn): exact PfgMoE prefill buffers (zero duplicate DRAM!)
      - BsPool-compatible M=1 decode API (route_dev_rows, set_routing, unpack, __call__)
      - Direct ExpertMMV_BF4BF8 execution for M=1, M=8 (DFlash2), and M=32 (B=4 batched DFlash2).
    """

    dedup = None
    flat_pw = True

    def __init__(self, mc, L: int):
        self.mc = mc
        self.L = int(L)
        self.nd = int(C_.ND)
        self.k4_rep2 = bool(EP4_K4_REP2)
        if self.k4_rep2:
            assert self.nd == 4, f"Q4_EP4_K4_REP2=1 requires ND == 4, got {self.nd}"
            assert not SH9, "Q4_EP4_K4_REP2=1 requires Q4_SH9=0 (keep shared expert TP4-sharded)"
            assert not TP_MOE, "Q4_EP4_K4_REP2=1 is mutually exclusive with Q4_TP_MOE=1"
        self.tp_moe = 4 if (TP_MOE and self.nd == 4) else 1
        self.ep_n = 1 if self.tp_moe > 1 else self.nd
        assert self.nd in (1, 2, 4), f"Bf4Bf8Pool requires ND in (1,2,4), got {self.nd}"
        self.sh9 = SH9
        self.native_mode = BF_MODE
        self.S = K
        self.ident_tab = True   # ExpertMMV_BF4BF8 filters global IDs (e % ep_n == card_id) on-card!

        t0 = time.time()
        self.w_gu, self.w_dn = load_native_hf(
            mc.mesh, L, self.ep_n, mode=self.native_mode, sh9=self.sh9, tp_moe=self.tp_moe, k4_rep2=self.k4_rep2
        )
        self.native_w = (self.w_gu, self.w_dn)
        if L == 0 or L % 8 == 7:
            print(f"[bf4bf8] L{L:02d} loaded native {self.native_mode} (EP={self.ep_n}, TP_MOE={self.tp_moe}, k4_rep2={int(self.k4_rep2)}, sh9={int(self.sh9)}, cache={int(BF_CACHE)}) in {time.time()-t0:.2f}s", flush=True)

        self.runner_k8 = get_runner(mc.mesh, self.ep_n, k=K, tp_moe=self.tp_moe, k4_rep2=self.k4_rep2)
        self.runner_k9 = get_runner(mc.mesh, self.ep_n, k=K + 1, tp_moe=self.tp_moe, k4_rep2=self.k4_rep2) if self.sh9 else None
        self._out1 = None

        # Eager-decode fallback routing buffers (host set_routing -> device unpack)
        if self.k4_rep2:
            self.slot_of = build_k4_rep2_layout(E)[1].astype(np.int64)
        else:
            self.slot_of = np.tile(np.arange(E, dtype=np.int64), (max(1, self.ep_n), 1))
        self._ids_pad = 32  # 64 B DRAM-aligned uint16 RM
        self._ids_dev = ttnn.from_torch(
            torch.full((1, self._ids_pad), 0xFFFF, dtype=torch.uint16),
            dtype=ttnn.uint16, layout=RM, device=mc.mesh, memory_config=DRAM,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mc.mesh),
        )
        self._wt_dev = ttnn.from_torch(
            torch.zeros((1, self._ids_pad), dtype=torch.uint16),
            dtype=ttnn.uint16, layout=RM, device=mc.mesh, memory_config=DRAM,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mc.mesh),
        )

    def route_dev_rows(self, lg, sh9: bool = False):
        from flash_tp import TPPool
        return TPPool.route_dev_rows(self, lg, sh9=sh9)

    def set_routing(self, idx, w):
        ids_ = np.asarray(idx, np.int64).reshape(-1)
        w_ = np.asarray(w, np.float32).reshape(-1)
        n = min(len(ids_), self._ids_pad)
        i_t = torch.full((1, self._ids_pad), 0xFFFF, dtype=torch.uint16)
        w_t = torch.zeros((1, self._ids_pad), dtype=torch.uint16)
        i_t[0, :n] = torch.from_numpy(ids_[:n].astype(np.uint16))
        w_t[0, :n] = torch.from_numpy(w_[:n]).to(torch.bfloat16).view(torch.uint16)
        rep = ttnn.ReplicateTensorToMesh(self.mc.mesh)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(i_t, dtype=ttnn.uint16, layout=RM, mesh_mapper=rep), self._ids_dev)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(w_t, dtype=ttnn.uint16, layout=RM, mesh_mapper=rep), self._wt_dev)
        return np.zeros(K, bool)

    def unpack(self):
        return self._ids_dev, self._wt_dev

    def __call__(self, x, sl=None, pw=None, sh=None, sm=None, sh9: bool = False, q4_tail=None):
        """M=1 (or M<=32) single-program native BF4/BF8 routed MoE (+ optional fused shared add)."""
        if sl is None:
            sl, pw = self.unpack()
        m_rows = int(x.shape[-2])
        if self._out1 is None or int(self._out1.shape[-2]) != m_rows:
            self._out1 = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, m_rows, H]), ttnn.bfloat16, TILE, self.mc.mesh, L1
            )
        use_k9 = bool(sh9) and (self.runner_k9 is not None)
        runner = self.runner_k9 if use_k9 else self.runner_k8
        sh_t = None if use_k9 else sh
        return runner(x, self.w_gu, self.w_dn, sl, pw, m_rows=m_rows, sh=sh_t, out=self._out1, k=(K + 1 if use_k9 else K))
