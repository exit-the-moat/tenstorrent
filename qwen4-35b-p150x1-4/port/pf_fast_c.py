# Python ctypes wrapper for pf_fast_c.c (auto-compiles inside container into TT_METAL_CACHE / /tmp).
import ctypes
import os
import subprocess
import threading
from pathlib import Path
import numpy as np
import torch

_LIB = None
_LOCK = threading.Lock()


def _get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        src = Path(__file__).resolve().parent / "pf_fast_c.c"
        cdir = Path(os.environ.get("TT_METAL_CACHE", "/tmp"))
        cdir.mkdir(parents=True, exist_ok=True)
        so = cdir / "libpf_fast_v5.so"
        if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
            tmp = cdir / f"libpf_fast_v5.{os.getpid()}.{threading.get_ident()}.so"
            subprocess.check_call(["gcc", "-O3", "-pthread", "-shared", "-fPIC", str(src), "-o", str(tmp), "-lm"])
            os.replace(tmp, so)
        lib = ctypes.CDLL(str(so))
        lib.ple_fetch_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ]
        lib.ple_fetch_bf16.restype = None
        lib.ple_fetch_u8.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
        ]
        lib.ple_fetch_u8.restype = None
        lib.ple_dedup_fetch_u8.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
        ]
        lib.ple_dedup_fetch_u8.restype = None
        lib.ple_ngram_fetch_u8.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
        ]
        lib.ple_ngram_fetch_u8.restype = ctypes.c_int64
        lib.moe_plan_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.moe_plan_c.restype = ctypes.c_int
        lib.moe_plan_packed_c.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.moe_plan_packed_c.restype = ctypes.c_int
        _LIB = lib
        return lib


def ple_fetch_bf16(ple, ids):
    """Deduplicated zero-GIL parallel C pread + direct bf16 LUT decode (bit-identical to fetch_rows_lut)."""
    lib = _get_lib()
    ids_i64 = np.ascontiguousarray(ids, dtype=np.int64).reshape(-1)
    uniq, inv = np.unique(ids_i64, return_inverse=True)
    uniq = np.ascontiguousarray(uniq, dtype=np.int64)
    inv = np.ascontiguousarray(inv, dtype=np.int32)
    rb = ple.maps[0].shape[1] * ple.maps[0].itemsize
    if getattr(ple, "_lut_u16", None) is None:
        lut_bf = (torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float() * ple.scale).to(torch.bfloat16)
        ple._lut_u16 = np.ascontiguousarray(lut_bf.view(torch.int16).numpy().view(np.uint16))
    if getattr(ple, "_fds_i32", None) is None:
        ple._fds_i32 = np.ascontiguousarray([fd for fd, _ in ple.shard_io], dtype=np.int32)
        ple._bases_i64 = np.ascontiguousarray([b for _, b in ple.shard_io], dtype=np.int64)
    out = torch.empty((len(ids_i64), rb), dtype=torch.bfloat16)
    nthreads = int(os.environ.get("PFL_PLE_THREADS", "8"))
    lib.ple_fetch_bf16(
        uniq.ctypes.data, len(uniq),
        inv.ctypes.data, len(ids_i64),
        ple._fds_i32.ctypes.data, ple._bases_i64.ctypes.data, int(ple.rows), int(rb),
        ple._lut_u16.ctypes.data, out.data_ptr(), nthreads,
    )
    return out


def ple_fetch_u8(ple, ids):
    """Deduplicated zero-GIL parallel C pread returning raw uint8 [N, rb] (2x smaller PCIe H2D!)."""
    lib = _get_lib()
    ids_i64 = np.ascontiguousarray(ids, dtype=np.int64).reshape(-1)
    rb = ple.maps[0].shape[1] * ple.maps[0].itemsize
    if getattr(ple, "_fds_i32", None) is None:
        ple._fds_i32 = np.ascontiguousarray([fd for fd, _ in ple.shard_io], dtype=np.int32)
        ple._bases_i64 = np.ascontiguousarray([b for _, b in ple.shard_io], dtype=np.int64)
    out = torch.empty((len(ids_i64), rb), dtype=torch.uint8)
    nthreads = int(os.environ.get("PFL_PLE_THREADS", "8"))
    if os.environ.get("PFL_PLE_C_DEDUP", "0") == "1":
        lib.ple_dedup_fetch_u8(
            ids_i64.ctypes.data, len(ids_i64),
            ple._fds_i32.ctypes.data, ple._bases_i64.ctypes.data, int(ple.rows), int(rb),
            out.data_ptr(), nthreads,
        )
        return out
    uniq, inv = np.unique(ids_i64, return_inverse=True)
    uniq = np.ascontiguousarray(uniq, dtype=np.int64)
    inv = np.ascontiguousarray(inv, dtype=np.int32)
    lib.ple_fetch_u8(
        uniq.ctypes.data, len(uniq),
        inv.ctypes.data, len(ids_i64),
        ple._fds_i32.ctypes.data, ple._bases_i64.ctypes.data, int(ple.rows), int(rb),
        out.data_ptr(), nthreads,
    )
    return out


def ple_ngram_fetch_u8(ple, tokens, eos_id):
    """Single-call zero-GIL C n-gram hash + open-addressed dedup + parallel pread + copy -> uint8 [T, H]."""
    lib = _get_lib()
    n0 = len(ple.hist)
    if not hasattr(ple, "_eos_seen") or ple._eos_seen[0] > n0:
        ple._eos_seen = (0, -1)
    k, le = ple._eos_seen
    for i in range(k, n0):
        if ple.hist[i] == eos_id:
            le = i
    prev = ple.hist[max(0, n0 - 2):n0]
    prev_len = len(prev)
    T = len(tokens)
    w = np.empty(prev_len + T, dtype=np.int64)
    if prev_len:
        w[:prev_len] = prev
    w[prev_len:] = tokens
    if getattr(ple, "_fds_i32", None) is None:
        ple._fds_i32 = np.ascontiguousarray([fd for fd, _ in ple.shard_io], dtype=np.int32)
        ple._bases_i64 = np.ascontiguousarray([b for _, b in ple.shard_io], dtype=np.int64)
    if getattr(ple, "_c_mult_u64", None) is None:
        ple._c_mult_u64 = np.ascontiguousarray([int(x) & 0xFFFFFFFFFFFFFFFF for x in ple.mult[:3].tolist()], dtype=np.uint64)
        ple._c_vs_i64 = np.ascontiguousarray([int(x) for x in ple.vs[:16]], dtype=np.int64)
        ple._c_off_i64 = np.ascontiguousarray([int(x) for x in ple.off[:16]], dtype=np.int64)
    rb = ple.maps[0].shape[1] * ple.maps[0].itemsize
    out = torch.empty((T * 16, rb), dtype=torch.uint8)
    nthreads = int(os.environ.get("PFL_PLE_THREADS", "8"))
    new_le = lib.ple_ngram_fetch_u8(
        w.ctypes.data, int(prev_len), int(T), int(n0), int(le), int(eos_id),
        ple._c_mult_u64.ctypes.data, ple._c_vs_i64.ctypes.data, ple._c_off_i64.ctypes.data,
        ple._fds_i32.ctypes.data, ple._bases_i64.ctypes.data, int(ple.rows), int(rb),
        out.data_ptr(), nthreads,
    )
    ple.hist.extend(tokens)
    ple._eos_seen = (n0 + T, int(new_le))
    return out.reshape(T, -1)


def moe_plan_fast(idx_u8, w_f32, valid, C, K, E):
    """O(N) single-pass C counting sort returning (gidx_u32, back_u32, wt_bf16_torch, cnt_u32, nslot)."""
    lib = _get_lib()
    idx_c = np.ascontiguousarray(idx_u8[:valid].reshape(-1), dtype=np.uint8)
    w_c = np.ascontiguousarray(w_f32[:valid].reshape(-1), dtype=np.float32)
    max_slots = (valid * K + 31) // 32 + E
    gidx = np.empty(max_slots * 32, dtype=np.uint32)
    back = np.empty((C, K), dtype=np.uint32)
    wt_bf16 = torch.empty((C, K), dtype=torch.bfloat16)
    cnt_buf = np.empty(E + 32, dtype=np.uint32)
    nslot = lib.moe_plan_c(
        idx_c.ctypes.data, w_c.ctypes.data,
        int(valid), int(C), int(K), int(E),
        gidx.ctypes.data, back.ctypes.data, wt_bf16.data_ptr(), cnt_buf.ctypes.data,
    )
    return gidx[:nslot * 32], back, wt_bf16, cnt_buf, nslot


def moe_plan_packed(packed_t, valid, C, K, E):
    """O(N) single-pass C unpack + fp32 softmax + counting sort from packed uint32 torch tensor."""
    lib = _get_lib()
    if not packed_t.is_contiguous():
        packed_t = packed_t.contiguous()
    max_slots = (valid * K + 31) // 32 + E
    gidx = np.empty(max_slots * 32, dtype=np.uint32)
    back = np.empty((C, K), dtype=np.uint32)
    wt_bf16 = torch.empty((C, K), dtype=torch.bfloat16)
    cnt_buf = np.empty(E + 32, dtype=np.uint32)
    nslot = lib.moe_plan_packed_c(
        packed_t.data_ptr(),
        int(valid), int(C), int(K), int(E),
        gidx.ctypes.data, back.ctypes.data, wt_bf16.data_ptr(), cnt_buf.ctypes.data,
    )
    return gidx[:nslot * 32], back, wt_bf16, cnt_buf, nslot
