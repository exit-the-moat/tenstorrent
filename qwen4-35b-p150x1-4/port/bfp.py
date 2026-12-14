# flash1: numpy port of tt-metal's bfp8_b / bfp4_b tile packing (blockfloat_common.cpp, round to nearest even after
# the shared-exponent shift, exponent = max fp32 exponent of each 16-value face row), a decoder, and the ctypes
# binding of the AVX2 CPU kernels in libbfpmv.so.
import ctypes, os
import numpy as np

WIDTH = {8: 7, 4: 3}

def pack(w, fmt):
    """w: [K, N] float32/bfloat16-as-float32 numpy (K, N multiples of 32) -> uint8 tile bytes (row-major over tiles)."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    K, N = w.shape
    Kt, Nt = K // 32, N // 32
    u = w.view(np.uint32)
    # [Kt,32,Nt,32] -> [Kt,Nt,fr,r,fc,c] -> [Kt,Nt,fr,fc,r,c]
    u = u.reshape(Kt, 2, 16, Nt, 2, 16).transpose(0, 3, 1, 4, 2, 5)
    exp = ((u >> 23) & 0xFF).astype(np.int32)
    man = (u & 0x7FFFFF) | (1 << 23)
    sign = (u >> 31).astype(np.uint32)
    shared = exp.max(-1, keepdims=True)
    diff = np.minimum(shared - exp, 31).astype(np.uint32)
    man = man >> diff
    W_ = WIDTH[fmt]
    SH = 24 - W_
    rv = man & ((1 << SH) - 1)
    m = man >> SH
    tie = 1 << (SH - 1)
    m = m + ((rv > tie) | ((rv == tie) & ((m & 1) == 1))).astype(np.uint32)
    m = np.minimum(m, (1 << W_) - 1)
    m = np.where(exp == 0, 0, m)
    sign = np.where(m == 0, 0, sign)
    code = ((sign << W_) | m).astype(np.uint8)                       # [Kt,Nt,2,2,16,16]
    ex = shared[..., 0].astype(np.uint8).reshape(Kt, Nt, 64)          # face-major, row
    code = code.reshape(Kt, Nt, 64, 16)
    if fmt == 8:
        mant = code.reshape(Kt, Nt, 1024)
    else:
        mant = (code[..., 0::2] | (code[..., 1::2] << 4)).reshape(Kt, Nt, 512)
    return np.ascontiguousarray(np.concatenate([ex, mant], axis=-1).reshape(-1))

def unpack(b, fmt, K, N):
    Kt, Nt = K // 32, N // 32
    tb = 64 + (1024 if fmt == 8 else 512)
    t = b.reshape(Kt, Nt, tb)
    ex = t[..., :64].astype(np.int32)                                 # [Kt,Nt,64]
    if fmt == 8:
        code = t[..., 64:].reshape(Kt, Nt, 64, 16)
        mag = (code & 0x7F).astype(np.float32); sgn = (code >> 7)
        bias = 133
    else:
        mb = t[..., 64:].reshape(Kt, Nt, 64, 8)
        code = np.stack([mb & 0xF, mb >> 4], -1).reshape(Kt, Nt, 64, 16)
        mag = (code & 0x7).astype(np.float32); sgn = (code >> 3)
        bias = 129
    scale = np.where(ex == 0, 0.0, np.ldexp(1.0, ex - bias)).astype(np.float32)[..., None]
    v = np.where(sgn == 1, -mag, mag) * scale                         # [Kt,Nt,64,16] = [Kt,Nt,fr,fc,r,c]
    v = v.reshape(Kt, Nt, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5).reshape(K, N)
    return v

_lib = None
def lib(path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "libbfpmv.so")):
    global _lib
    if _lib is None:
        if not os.path.exists(path):
            import subprocess
            d_here = os.path.dirname(os.path.abspath(__file__))
            c_p = os.path.join(d_here, "bfpmv.c")
            if not os.access(d_here, os.W_OK):
                path = "/tmp/libbfpmv.so"
            if not os.path.exists(path) and os.path.exists(c_p):
                subprocess.check_call(["gcc", "-O3", "-mavx2", "-mfma", "-fopenmp", "-shared", "-fPIC", c_p, "-o", path])
        _lib = ctypes.CDLL(path)
        P = ctypes.c_void_p
        _lib.bfp_mv.argtypes = [P, ctypes.c_int, ctypes.c_int, ctypes.c_int, P, P]
        _lib.bfp_experts.argtypes = [ctypes.c_int, P, ctypes.c_int, P, ctypes.c_int, P, ctypes.c_int, ctypes.c_int, P, P, P]
        _lib.bfp_threads.argtypes = [ctypes.c_int]; _lib.bfp_threads.restype = ctypes.c_int
        if hasattr(_lib, "bfp_experts_rows"):
            _lib.bfp_experts_rows.argtypes = [ctypes.c_int, P, P, ctypes.c_int, P, ctypes.c_int, P, ctypes.c_int, ctypes.c_int, P, P, P]
    return _lib

def mv(b, fmt, K, N, x):
    y = np.empty(N, np.float32); x = np.ascontiguousarray(x, np.float32)
    lib().bfp_mv(b.ctypes.data, fmt, K, N, x.ctypes.data, y.ctypes.data)
    return y

def experts(gus, gu_fmt, dns, dn_fmt, w, H, I, x, y=None):
    n = len(gus)
    y = np.zeros(H, np.float32) if y is None else y
    gp = (ctypes.c_void_p * n)(*[g.ctypes.data for g in gus])
    dp = (ctypes.c_void_p * n)(*[d.ctypes.data for d in dns])
    w = np.ascontiguousarray(w, np.float32); x = np.ascontiguousarray(x, np.float32)
    scratch = np.empty(n * 2 * I, np.float32)
    lib().bfp_experts(n, gp, gu_fmt, dp, dn_fmt, w.ctypes.data, H, I, x.ctypes.data, y.ctypes.data, scratch.ctypes.data)
    return y


def experts_rows(groups, gu_fmt, dn_fmt, H, I):
    """groups: list of (gus, dns, w, x) per row (row r's miss experts) -> ys [len(groups), H] float32; one C call."""
    nr = np.array([len(g[0]) for g in groups], np.int32)
    n = int(nr.sum())
    gus = [g_ for g in groups for g_ in g[0]]
    dns = [d_ for g in groups for d_ in g[1]]
    gp = (ctypes.c_void_p * n)(*[g.ctypes.data for g in gus])
    dp = (ctypes.c_void_p * n)(*[d.ctypes.data for d in dns])
    w = np.ascontiguousarray(np.concatenate([np.asarray(g[2], np.float32) for g in groups]), np.float32)
    x = np.ascontiguousarray(np.stack([np.asarray(g[3], np.float32) for g in groups]), np.float32)
    y = np.zeros((len(groups), H), np.float32)
    scratch = np.empty(n * 2 * I, np.float32)
    lib().bfp_experts_rows(len(groups), nr.ctypes.data, gp, gu_fmt, dp, dn_fmt, w.ctypes.data, H, I, x.ctypes.data,
                           y.ctypes.data, scratch.ctypes.data)
    return y
