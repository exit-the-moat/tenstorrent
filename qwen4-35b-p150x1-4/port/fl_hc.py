# flash2: fused HC mix (Gated Residual of the hyper-connection streams) for M <= 16 rows (FLASH_HC_FUSED=1).
# The ttnn chain (flash_long.gr_rows, ~15 small ops + 3 matmuls) becomes 5 programs:
#   hcpre  (kernels/hcpre_*):  hn = rms_norm(h_j) * nw_j for the 4 streams, written straight into the flat [1,1,M,4H]
#                              layout (for M <= 32 the permute + reshape is only the page numbering j*80 + t)
#   mm1:   z = silu(hn @ (wd / 4))            [10240, 320] bf8, silu fused into the matmul (the 1/4 folded into the
#                                             weights: a power of two, exact in bf8)
#   mm_i:  l = hn @ wi                         [10240, 32] bf8 (inject logits; combine only)
#   mm2:   g = sigmoid(z @ wu)                 [320, 10240] bf8, sigmoid fused
#   hcpost (kernels/hcpost_*): mixed = 1/4 sum_j g_j * hn_j; combine: injb[j] = broadcast of 2 sigmoid(l_j / 4)
# Numerics change vs the chain (fused activations in fp32 before the bf16 rounding, own rms reduction order).
import os
import struct

import torch
import ttnn

import mmcfg
from flash_card import H, HC, EPS, ckc
from flash_cfg import HC_W, HC_PAD, HC_ZW, HC_LOWRANK

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
KDIR_HC2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_hc2")
ENABLED = os.environ.get("FLASH_HC_FUSED", "1") == "1"
# cores per stream in hcpre: the largest divisor of NT (tiles per row) up to 10 (80 -> 10, 64 -> 8). P2-prep:
# NCH=10 on H=2048 left 4 of 64 tiles unread (PER = NT // NCH).
_NT_H = H // 32
# pb44 levers (default off): Q4_HCPRE4 = hcpre with 4 cores per stream (NCH 4 = 16 cores; default NCH 8 = 32 cores);
# Q4_HCPOST64 = hcpost one tile per core (TPC 1 = 64 cores; default TPC 4 = 16 cores).
_PB44_PRE4 = os.environ.get("Q4_HCPRE4", "0") == "1"
_PB44_POST64 = os.environ.get("Q4_HCPOST64", "1") == "1"
NCH = int(os.environ.get("FLASH_HC_NCH", "4" if _PB44_PRE4 else str(max(d for d in range(1, 11) if _NT_H % d == 0))))
TPC = int(os.environ.get("FLASH_HC_TPC", "1" if _PB44_POST64 else "4"))       # tiles per core in hcpost
assert (H // 32) % TPC == 0, "TPC must divide NT"
if _PB44_PRE4:
    print("[LEVER HCPRE4 active] NCH", NCH, flush=True)
if _PB44_POST64:
    print("[LEVER HCPOST64 active] TPC", TPC, flush=True)
NT = H // 32
# pb17c, Q4_HCK2 (default on, pb21): the fold mm1 runs as the 72-core re-laid matmul on hn in chunk rows [1,1,32,HC*H/8]
# (written by hcpre_writer_cr.cpp next to the flat hn, which stays for hcpost / mm_i) + the HCK2 sum (kernels/hck2_*).
# Decode only (M == 1): the chunk rows hold token 0.
HCK2 = os.environ.get("Q4_HCK2", "1") == "1"
HCK2_S = 8

# s0_hc6 lever Q4_HCFUSE2=1 (default OFF): single-program 66-core (64 workers + 2 dual-NOC stream reducers)
# fused HC decode kernel (M == 1, H == 2048, HC == 4, HC_LOWRANK == 256). Handles both combine=True (80 sites)
# and combine=False (1 final HC site). Optional Q4_HCFUSE2_INJ=1 absorbs previous GatedResidual.inject into Phase 0.
_HC2_W64 = [ttnn.CoreCoord(i % 8, i // 8) for i in range(64)]
_HC2_R2 = [ttnn.CoreCoord(8, 0), ttnn.CoreCoord(8, 1)]
_HC2_WCRS = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
_HC2_RCRS = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(8, 1))])
_HC2_ALLCRS = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7)),
                                 ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(8, 1))])
_HC2_CB_BASE = [
    (0, 4, 2048, "bf"),    # cb_a
    (1, 4, 2048, "bf"),    # cb_n
    (2, 1, 2048, "bf"),    # cb_ones / S_2x16
    (3, 20, 1088, "b8"),   # cb_w1a
    (4, 16, 1088, "b8"),   # cb_w1b
    (5, 4, 2048, "bf"),    # cb_hm
    (6, 4, 2048, "bf"),    # cb_sq
    (7, 10, 2048, "bf"),   # cb_p1
    (8, 10, 2048, "bf"),   # cb_st
    (9, 1, 2048, "bf"),    # cb_r
    (11, 1, 2048, "bf"),   # cb_rrow
    (12, 9, 2048, "bf"),   # cb_q
    (13, 9, 2048, "bf"),   # cb_q23
    (14, 9, 2048, "bf"),   # cb_zl_out
    (15, 2, 2048, "bf"),   # cb_rb_out
    (16, 9, 2048, "bf"),   # cb_zl
    (17, 1, 2048, "bf"),   # cb_rb
    (18, 16, 1088, "b8"),  # cb_w2a
    (19, 16, 1088, "b8"),  # cb_w2b
    (20, 4, 2048, "bf"),   # cb_hmr
    (21, 4, 2048, "bf"),   # cb_g
    (22, 4, 2048, "bf"),   # cb_p2
    (23, 12, 2048, "bf"),  # cb_rp
    (24, 4, 2048, "bf"),   # cb_mix
    (25, 1, 2048, "bf"),   # cb_inj
]
_HC2_CB_INJ = [
    (26, 4, 2048, "bf"),   # cb_o
    (27, 1, 2048, "bf"),   # cb_injs
    (28, 4, 2048, "bf"),   # cb_hnew
    (29, 4, 2048, "bf"),   # cb_hw
]
_HC2_GEOM = {}
_HC2_SAID = [False]
_HC2M8_SAID = [False]
_HC2M32_SAID = [False]
_HC2M8_R4 = [ttnn.CoreCoord(8, i) for i in range(4)]
_HC2M8_RCRS = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(8, 3))])
_HC2M8_ALLCRS = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7)),
                                   ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(8, 3))])
_HC2M8_CB_BASE = [
    (0, 4, 2048, "bf"),    # cb_a
    (1, 4, 2048, "bf"),    # cb_n
    (2, 1, 2048, "bf"),    # cb_ones
    (3, 20, 1088, "b8"),   # cb_w1a
    (4, 16, 1088, "b8"),   # cb_w1b
    (5, 4, 2048, "bf"),    # cb_hm
    (6, 4, 2048, "bf"),    # cb_sq
    (7, 10, 2048, "bf"),   # cb_p1
    (8, 145, 2048, "bf"),  # cb_st (9*16 worker partials + 1 st_ss)
    (9, 1, 2048, "bf"),    # cb_r
    (10, 4, 2048, "bf"),   # cb_sum
    (11, 1, 2048, "bf"),   # cb_rrow
    (12, 9, 2048, "bf"),   # cb_q
    (13, 27, 2048, "bf"),  # cb_q123 (3 * 9 tiles from SR[1..3])
    (14, 9, 2048, "bf"),   # cb_zl_out
    (15, 2, 2048, "bf"),   # cb_rb_out
    (16, 9, 2048, "bf"),   # cb_zl
    (17, 1, 2048, "bf"),   # cb_rb
    (18, 16, 1088, "b8"),  # cb_w2a
    (19, 16, 1088, "b8"),  # cb_w2b
    (20, 4, 2048, "bf"),   # cb_hmr
    (21, 4, 2048, "bf"),   # cb_g
    (22, 4, 2048, "bf"),   # cb_p2
    (23, 12, 2048, "bf"),  # cb_rp
    (24, 4, 2048, "bf"),   # cb_mix
    (25, 1, 2048, "bf"),   # cb_inj
]
_HC2M8_GEOM = {}
_HC2M8O_R8 = [ttnn.CoreCoord(8, i) for i in range(8)]
_HC2M8O_RCRS = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(8, 7))])
_HC2M8O_ALLCRS = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7)),
                                    ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(8, 7))])
_HC2M8O_CB_BASE = [
    (0, 4, 2048, "bf"),    # cb_a
    (1, 4, 2048, "bf"),    # cb_n
    (2, 1, 2048, "bf"),    # cb_ones
    (3, 20, 1088, "b8"),   # cb_w1a
    (4, 16, 1088, "b8"),   # cb_w1b
    (5, 4, 2048, "bf"),    # cb_hm
    (6, 4, 2048, "bf"),    # cb_sq
    (7, 10, 2048, "bf"),   # cb_p1
    (8, 64, 2048, "bf"),   # cb_st (4*16 partials per reducer group)
    (9, 1, 2048, "bf"),    # cb_r
    (10, 4, 2048, "bf"),   # cb_sum
    (11, 1, 2048, "bf"),   # cb_rrow
    (12, 5, 2048, "bf"),   # cb_q
    (13, 15, 2048, "bf"),  # cb_q123
    (14, 5, 2048, "bf"),   # cb_zl_out
    (15, 2, 2048, "bf"),   # cb_rb_out
    (16, 9, 2048, "bf"),   # cb_zl
    (17, 1, 2048, "bf"),   # cb_rb
    (18, 16, 1088, "b8"),  # cb_w2a
    (19, 16, 1088, "b8"),  # cb_w2b
    (20, 4, 2048, "bf"),   # cb_hmr
    (21, 4, 2048, "bf"),   # cb_g
    (22, 4, 2048, "bf"),   # cb_p2
    (23, 12, 2048, "bf"),  # cb_rp
    (24, 4, 2048, "bf"),   # cb_mix
    (25, 1, 2048, "bf"),   # cb_inj
    (30, 1, 2048, "bf"),   # cb_st_ss (early ss)
    (31, 16, 2048, "bf"),  # cb_st_4 (pipelined nt=4 for SR_B)
]
_HC2M8O_GEOM = {}
_HC2M8O_SAID = [False]


def _hc2m8o_geom(dev):
    k = id(dev)
    if k not in _HC2M8O_GEOM:
        _, pw, rects = _hc2_geom(dev)
        pr8 = [dev.worker_core_from_logical_core(c) for c in _HC2M8O_R8]
        cover = {(x, y) for (xa, ya, xb, yb) in rects for x in range(xa, xb + 1) for y in range(ya, yb + 1)}
        for ep in pr8:
            assert (ep.x, ep.y) not in cover, f"m8o reducer core {(ep.x, ep.y)} inside worker rects {rects}"
        _HC2M8O_GEOM[k] = (pr8, pw, rects)
    return _HC2M8O_GEOM[k]


def _hc2_geom(dev):
    k = id(dev)
    if k not in _HC2_GEOM:
        pr = [dev.worker_core_from_logical_core(c) for c in _HC2_R2]
        pw = [dev.worker_core_from_logical_core(c) for c in _HC2_W64]
        wset = {(p.x, p.y) for p in pw}
        runs = []
        for x in sorted({p.x for p in pw}):
            if runs and x == runs[-1][1] + 1:
                runs[-1][1] = x
            else:
                runs.append([x, x])
        rects = []
        for xa, xb in runs:
            ys = [y for (x, y) in wset if xa <= x <= xb]
            rects.append((xa, min(ys), xb, max(ys)))
        cover = {(x, y) for (xa, ya, xb, yb) in rects for x in range(xa, xb + 1) for y in range(ya, yb + 1)}
        assert len(rects) == 2 and cover == wset, (rects, len(cover), len(wset))
        for ep in pr:
            assert (ep.x, ep.y) not in cover, f"reducer core {(ep.x, ep.y)} inside worker rects {rects}"
        _HC2_GEOM[k] = (pr, pw, rects)
    return _HC2_GEOM[k]


def _hc2m8_geom(dev):
    k = id(dev)
    if k not in _HC2M8_GEOM:
        _, pw, rects = _hc2_geom(dev)
        pr = [dev.worker_core_from_logical_core(c) for c in _HC2M8_R4]
        cover = {(x, y) for (xa, ya, xb, yb) in rects for x in range(xa, xb + 1) for y in range(ya, yb + 1)}
        for ep in pr:
            assert (ep.x, ep.y) not in cover, f"m8 reducer core {(ep.x, ep.y)} inside worker rects {rects}"
        _HC2M8_GEOM[k] = (pr, pw, rects)
    return _HC2M8_GEOM[k]


def _hc2_pack_w1(wdf_f32):
    """Vectorized pack of wdf [8192, 288] -> [1, 1, 32, 2304*32] for 64-core dual-NOC bank-coalesced reads."""
    T = wdf_f32.reshape(64, 4, 32, 9, 32).permute(0, 3, 1, 2, 4).contiguous()
    out = torch.empty((64, 5, 8, 32, 32), dtype=wdf_f32.dtype)
    out[:, :, :4] = T[:, :5].reshape(64, 4, 5, 32, 32).permute(0, 2, 1, 3, 4)
    out[:, :4, 4:] = T[:, 5:].reshape(64, 4, 4, 32, 32).permute(0, 2, 1, 3, 4)
    out36 = out.reshape(64, 40, 32, 32)[:, :36].contiguous()
    return out36.reshape(2304, 32, 32).permute(1, 0, 2).reshape(1, 1, 32, 2304 * 32).contiguous()


def _hc2_pack_w2(wu_f32):
    """Vectorized pack of wu [256, 8192] -> [1, 1, 32, 2048*32] for 64-core dual-NOC bank-coalesced reads."""
    T = wu_f32.reshape(8, 32, 64, 4, 32).permute(2, 3, 0, 1, 4).contiguous()
    lo = T[:, :2].reshape(64, 4, 4, 32, 32).permute(0, 2, 1, 3, 4)
    hi = T[:, 2:].reshape(64, 4, 4, 32, 32).permute(0, 2, 1, 3, 4)
    out = torch.empty((64, 4, 8, 32, 32), dtype=wu_f32.dtype)
    out[0::2, :, :4] = lo[0::2]
    out[0::2, :, 4:] = hi[0::2]
    out[1::2, :, 4:] = lo[1::2]
    out[1::2, :, :4] = hi[1::2]
    return out.reshape(2048, 32, 32).permute(1, 0, 2).reshape(1, 1, 32, 2048 * 32).contiguous()


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _cfg(dev, n, k, act, bw=None):
    """mmcfg.cfg1d with a fused activation (bw: in0_block_w override, G4e sweep)."""
    c0 = mmcfg.cfg1d(dev, n, k, bw=bw)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=c0.compute_with_storage_grid_size, in0_block_w=c0.in0_block_w,
        out_subblock_h=c0.out_subblock_h, out_subblock_w=c0.out_subblock_w, out_block_h=c0.out_block_h,
        out_block_w=c0.out_block_w, per_core_M=c0.per_core_M, per_core_N=c0.per_core_N, fuse_batch=True,
        fused_activation=act, mcast_in0=True)


def _cbd(crs, items):
    cbs = []
    utd = [ttnn.UnpackToDestMode.Default] * 64
    for i, (nt, f32, u) in items.items():
        if u:
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ps = 4096 if f32 else 2048
        cbs.append(ttnn.CBDescriptor(total_size=ps * nt, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32 if f32 else ttnn.bfloat16, page_size=ps)]))
    return cbs, utd


def _hck2_cfg(dev, n, k, bw, max_cores=110):
    """pb17c: 1-D matmul config on the most cores (<= max_cores) that divide the N tiles (72 cores for N = 288)."""
    grid = dev.compute_with_storage_grid_size()
    nt = n // 32
    lim = min(max_cores, grid.x * grid.y, nt)
    best = max(c for c in range(1, lim + 1) if nt % c == 0)
    pcn = nt // best
    cx = min(best, grid.x); cy = -(-best // cx)
    while cx * cy != best:
        cx -= 1; cy = -(-best // cx)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(cx, cy), in0_block_w=bw, out_subblock_h=1,
        out_subblock_w=1 if pcn % 2 else min(pcn, 4), out_block_h=1, out_block_w=pcn, per_core_M=1, per_core_N=pcn,
        fuse_batch=True, fused_activation=None, mcast_in0=True)


def _hck2_sum(g, out, dev, ht, nc=9, silu_n=0):
    """pb17c HCK2: out[32, 32*ht] (row 0 valid) = sum over s < HCK2_S of row s of tile column s*ht + t (kernels/hck2_*)."""
    grid = dev.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(nc)]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    per = ht // nc
    rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rr[c.x][c.y] = [i * per, per, g.buffer_address(), out.buffer_address()]
        rw[c.x][c.y] = [i * per, per, g.buffer_address(), out.buffer_address()]
        rc[c.x][c.y] = [per, i * per]
    acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
        compile_time_args=ct, runtime_args=rt, config=cfg)
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
    ct = [HCK2_S, ht] + acc(g, out)
    kernels = [kd("hck2_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
               kd("hck2_dm.cpp", [1] + ct, rw, ttnn.WriterConfigDescriptor()),
               kd("hck2_compute.cpp", [HCK2_S, silu_n], rc, cc)]
    cb = lambda i, nn, page: ttnn.CBDescriptor(total_size=page * nn, core_ranges=crs, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=page)])
    ttnn.generic_op([g, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb(0, 2 * HCK2_S, 2048), cb(16, 2, 2048)]))
    return out


class HCFused:
    """Built from a flash_card.GatedResidual (before any trace capture: host pulls of its weights)."""

    def __init__(self, gr, mesh):
        self.gr, self.mesh, self.combine = gr, mesh, gr.combine
        dev = mesh
        rep = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                            mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
        host0 = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()
        wdi = host0(gr.wdi).reshape(HC * H, -1)                              # bf8 values, exact in fp32
        if os.environ.get("FLASH_HC_FREE", "1") == "1":
            # the combined weight is not needed any more (gr_rows' M > 16 branches use wd4 / wi): free it first so
            # wd4 + wi take its place (s155: ~3.85 MB x 100 instances per card left the prefill without DRAM)
            ttnn.deallocate(gr.wdi)
            gr.wdi = None
        self.wd4 = rep(wdi[:, :HC_LOWRANK] * 0.25, ttnn.bfloat8_b)                  # exact: power-of-two scale, same blocks
        self.wi = rep(wdi[:, HC_LOWRANK:HC_ZW].contiguous(), ttnn.bfloat8_b) if self.combine else None
        # s0_hc6 Q4_HCFUSE2=1 (default OFF): pack w1/w2 once at init for 1-program 66-core decode HC; skips redundant
        # wdf/wdf_hck2/wu_f1 DRAM copies (net ~220 MB less DRAM than baseline while keeping wd4/wi/wu for M > 1).
        _hc2_ok = (H == 2048 and HC == 4 and HC_LOWRANK == 256 and HC_PAD == 32)
        self.hc2 = (os.environ.get("Q4_HCFUSE2", "0") == "1") and _hc2_ok
        self.hc2_m8 = (os.environ.get("Q4_HCFUSE2_M8", "0") == "1") and _hc2_ok
        self.hc2_m32 = (os.environ.get("Q4_HCFUSE2_M32", "0") == "1") and _hc2_ok
        self.hc2_m8_opt = self.hc2_m8 and (os.environ.get("Q4_HCFUSE2_M8_OPT", "0") == "1")
        if self.hc2 or self.hc2_m8 or self.hc2_m32:
            if self.combine:
                wdf_hc2 = torch.cat([wdi[:, :HC_LOWRANK] * 0.25, wdi[:, HC_LOWRANK:HC_ZW]], dim=1).contiguous()
            else:
                wdf_hc2 = torch.nn.functional.pad(wdi[:, :HC_LOWRANK] * 0.25, (0, HC_PAD)).contiguous()
            wu_hc2 = host0(gr.wu).reshape(HC_LOWRANK, HC * H).contiguous()
            self.w1_hc2 = rep(_hc2_pack_w1(wdf_hc2), ttnn.bfloat8_b)
            self.w2_hc2 = rep(_hc2_pack_w2(wu_hc2), ttnn.bfloat8_b)
            self.hc2_fid = os.environ.get("Q4_HCFUSE2_FID", "hifi2").lower()
            self.hc2_fp32 = os.environ.get("Q4_HCFUSE2_FP32", "1") == "1"
            self.hc2_l1 = os.environ.get("Q4_HCFUSE2_L1", "0") == "1"
            if self.hc2 and not _HC2_SAID[0]:
                _HC2_SAID[0] = True
                print(f"[LEVER HCFUSE2 active] 66-core 1-program HC decode (fid={self.hc2_fid} fp32={int(self.hc2_fp32)} l1={int(self.hc2_l1)})", flush=True)
            if self.hc2_m8 and not _HC2M8_SAID[0]:
                _HC2M8_SAID[0] = True
                print(f"[LEVER HCFUSE2_M8 active] 68-core 1-program M<=8 HC verify (fid={self.hc2_fid} fp32={int(self.hc2_fp32)} l1={int(self.hc2_l1)})", flush=True)
            if self.hc2_m32 and not _HC2M32_SAID[0]:
                _HC2M32_SAID[0] = True
                print(f"[LEVER HCFUSE2_M32 active] 68-core 1-program M<=32 full-tile HC verify (fid={self.hc2_fid} fp32={int(self.hc2_fp32)} l1={int(self.hc2_l1)})", flush=True)
            if self.hc2_m8_opt and not _HC2M8O_SAID[0]:
                _HC2M8O_SAID[0] = True
                print(f"[LEVER HCFUSE2_M8_OPT active] 72-core 8-reducer pipelined M<=8 HC verify (early rq+hmr, pipelined SR_B/mm2, NCRISC injb)", flush=True)
        # G4e-1 (G4E_HCFOLD=1): the decode path uses ONE matmul [HC_W, HC_ZW] = (wd * 1/4 | wi) with bw 32; silu on the
        # z columns only (slice + silu), so the N = 32 single-core matmul is gone. wd4 / wi stay for the M > 16 path.
        self.fold = (not self.hc2) and os.environ.get("G4E_HCFOLD", "1") == "1" and self.combine and os.environ.get("G4B_HCDS", "0") != "1"
        if self.fold:
            self.wdf = rep(torch.cat([wdi[:, :HC_LOWRANK] * 0.25, wdi[:, HC_LOWRANK:HC_ZW]], dim=1).contiguous(), ttnn.bfloat8_b)
            self.c_mm1f = mmcfg.cfg1d(dev, HC_ZW, HC_W, bw=int(os.environ.get("G4E_HCFOLD_BW", "32")))
        self.hck2 = HCK2 and self.fold
        if self.hck2:
            # pb17c: the fold mm1 weight re-laid as [K/8, 8*N] (block s = chunk s of hn), N = HC_ZW
            wf = torch.cat([wdi[:, :HC_LOWRANK] * 0.25, wdi[:, HC_LOWRANK:HC_ZW]], dim=1).contiguous()
            kc = HC * H // HCK2_S
            wr = wf.reshape(HCK2_S, kc, HC_ZW).permute(1, 0, 2).reshape(1, 1, kc, HCK2_S * HC_ZW).contiguous()
            self.wdf_hck2 = rep(wr, ttnn.bfloat8_b)
            self.c_hck2 = _hck2_cfg(dev, HCK2_S * HC_ZW, kc, 16)
        # pb30 Q4_HCF1 (default off, hck2 path): silu on the z tiles inside the hck2 sum; wu zero-padded to K = HC_ZW
        # (zero rows under the l columns), so z = zl needs no slice / silu; post reads l at tile HC_LOWRANK // 32.
        self.hcf1 = self.hck2 and os.environ.get("Q4_HCF1", "1") == "1"
        if self.hcf1:
            wuh = host0(gr.wu).float().reshape(1, 1, HC_LOWRANK, -1)
            self.wu_f1 = rep(torch.nn.functional.pad(wuh, (0, 0, 0, HC_ZW - HC_LOWRANK)).contiguous(), ttnn.bfloat8_b)
            self.c_mm2_f1 = _cfg(dev, HC_W, HC_ZW, ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID), bw=HC_ZW // 32)
        nw = host0(gr.nw).reshape(HC, H)                                     # (1 + w) per stream
        self.nw32 = rep(nw.view(1, HC, 1, H).expand(1, HC, 32, H).contiguous().to(torch.bfloat16), ttnn.bfloat16)
        self.wu = gr.wu
        self.ones = rep(torch.ones(1, 1, 32, 32, dtype=torch.bfloat16), ttnn.bfloat16)
        sel = torch.zeros(1, 1, 4 * 32, 32)
        for j in range(HC):
            sel[0, 0, j * 32 + j, :] = 1.0
        self.sel = rep(sel.to(torch.bfloat16), ttnn.bfloat16)
        if (HC_W, HC_PAD) not in mmcfg.BEST_BW:
            mmcfg.BEST_BW[(HC_W, HC_PAD)] = 40
        self.c_mm1 = _cfg(dev, HC_LOWRANK, HC_W, ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU))
        self.c_mm2 = _cfg(dev, HC_W, HC_LOWRANK, ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID),
                          bw=int(os.environ.get("G4E_MM2BW", "8")) or None)   # G4e-2: in0_block_w 8 (= K tiles), default on
        self.c_mmi = mmcfg.cfg1d(dev, HC_PAD, HC_W) if self.combine else None
        self.grid = dev.compute_with_storage_grid_size()
        self.ckc = ckc()
        # pb7 lever Q4_HCMIX=1 (default off, fold path only): the two decode matmuls (mm1f, mm2) under HiFi2 with
        # in0_block_w 64 / 2. Standalone bench (9 + 64 cores, trace): mm1f 23.7 -> 21.7 us, mm2 16.3 -> 15.3 us;
        # PCC vs the HiFi4 output 0.99999 / 0.99988.
        self.hcmix = self.fold and os.environ.get("Q4_HCMIX", "1") == "1"
        self.ckc_mix = self.ckc
        if self.hcmix:
            self.ckc_mix = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True,
                                                            packer_l1_acc=True)
            self.c_mm1f = mmcfg.cfg1d(dev, HC_ZW, HC_W, bw=64)
            self.c_mm2 = _cfg(dev, HC_W, HC_LOWRANK, ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID), bw=2)
        self.hds = None
        if os.environ.get("G4B_HCDS", "0") == "1":           # G4b lever 3: mm1 DRAM-sharded, 8 cores
            from fl_dram import DramLin
            self.hds = DramLin(self.wd4, HC * H, HC_LOWRANK, self.ckc, ncore=8, act=ttnn.UnaryOpType.SILU)

    def _kd(self, crs, src, ct, rt, cfg):
        return ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                     core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)

    def pre(self, h, hn, hnc=None):
        """h [1, 4, M, H] bf16 TILE -> hn flat [1, 1, M, 4H] (preallocated)."""
        PER = NT // NCH
        n = HC * NCH
        cores = [ttnn.CoreCoord(i % self.grid.x, i // self.grid.x) for i in range(n)]
        noc = [self.mesh.worker_core_from_logical_core(c) for c in cores]
        crs = ttnn.num_cores_to_corerangeset(n, self.grid, True)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            j, ch = i // NCH, i % NCH
            peers = []
            for k in range(NCH):
                pc = noc[j * NCH + k]
                peers += [pc.x, pc.y]
            rr[c.x][c.y] = [h.buffer_address(), self.nw32.buffer_address(), self.ones.buffer_address(), j, ch]
            rw[c.x][c.y] = [hn.buffer_address(), j, ch] + peers + ([hnc.buffer_address()] if hnc is not None else [])
            rc[c.x][c.y] = []
        cbs, utd = _cbd(crs, {0: (PER, 0, 0), 1: (PER, 0, 0), 2: (1, 0, 0), 7: (NCH, 1, 1), 16: (PER, 0, 0),
                              24: (PER, 1, 0), 25: (PER, 0, 0), 26: (1, 1, 1), 27: (1, 1, 0)})
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        cc.unpack_to_dest_mode = utd
        kernels = [self._kd(crs, "hcpre_reader.cpp", [PER, NT] + acc(h, self.nw32, self.ones), rr, ttnn.ReaderConfigDescriptor()),
                   self._kd(crs, "hcpre_writer_cr.cpp" if hnc is not None else "hcpre_writer.cpp",
                                   [PER, NCH, NT] + acc(hn) + (acc(hnc) if hnc is not None else []), rw, ttnn.WriterConfigDescriptor()),
                   self._kd(crs, "hcpre_compute.cpp", [PER, NCH, _bits(1.0 / H), _bits(EPS)], rc, cc)]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0)]
        ttnn.generic_op([h, self.nw32, self.ones, hn] + ([hnc] if hnc is not None else []), ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return hn

    def post(self, g, hn, l, mixed, injb, l_off=0):
        n = NT // TPC
        cores = [ttnn.CoreCoord(i % self.grid.x, i // self.grid.x) for i in range(n)]
        crs = ttnn.num_cores_to_corerangeset(n, self.grid, True)
        comb = int(self.combine)
        lt = l if comb else g
        st = self.sel if comb else g
        it = injb if comb else mixed
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [g.buffer_address(), hn.buffer_address(), lt.buffer_address(), st.buffer_address(), i * TPC, l_off]
            rw[c.x][c.y] = [mixed.buffer_address(), it.buffer_address(), i * TPC]
            rc[c.x][c.y] = []
        cbs, utd = _cbd(crs, {0: (4, 0, 0), 1: (4, 0, 0), 2: (1, 0, 0), 3: (4, 0, 0), 16: (2, 0, 0), 17: (4, 0, 0),
                              24: (4, 0, 0), 25: (2, 0, 0)})
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        cc.unpack_to_dest_mode = utd
        kernels = [self._kd(crs, "hcpost_reader.cpp", [TPC, NT, comb] + acc(g, hn, lt, st), rr, ttnn.ReaderConfigDescriptor()),
                   self._kd(crs, "hcpost_writer.cpp", [TPC, NT, comb] + acc(mixed, it), rw, ttnn.WriterConfigDescriptor()),
                   self._kd(crs, "hcpost_compute.cpp", [TPC, comb, _bits(0.25), _bits(2.0)], rc, cc)]
        io = [g, hn] + ([l, self.sel] if comb else []) + [mixed] + ([injb] if comb else [])
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return mixed

    def _run_hc2_fuse_ag4(self, ag4, ag4_in, h_t, mixed_t, ib_t=None, iv_t=None, hout_t=None, combine=1, write_h=0):
        pr, pw, all_rects = _hc2_geom(self.mesh)
        slot = ag4.next_fuse_slot()
        outs, _ = ag4._get_fuse_outs(1, H, ag4_in.dtype)
        stages = ag4._get_fuse_row0_stages()
        o_t = outs[slot]
        st = stages[slot]
        gs_c0 = ttnn.get_global_semaphore_address(ag4._fuse_row0_gsems[slot][0])
        gs_c1 = ttnn.get_global_semaphore_address(ag4._fuse_row0_gsems[slot][1])
        ib_use = ib_t if ib_t is not None else mixed_t
        iv_use = iv_t if iv_t is not None else mixed_t
        ho_use = hout_t if hout_t is not None else h_t

        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        kd = lambda src, ct, rt, cfg, crs, cr=None, defs=None: ttnn.KernelDescriptor(
            kernel_source=f"{KDIR_HC2}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt,
            common_runtime_args=(cr if cr is not None else []), defines=(defs if defs is not None else []), config=cfg)

        fid_map = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}
        cc_w = ttnn.ComputeConfigDescriptor(math_fidelity=fid_map[self.hc2_fid], fp32_dest_acc_en=self.hc2_fp32, math_approx_mode=False)
        cc_r = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        acc9 = acc(h_t, self.nw32, self.w1_hc2, self.w2_hc2, mixed_t, ib_use, o_t, iv_use, ho_use)
        acc_ib = acc(ib_use)
        acc_ag = acc(ag4_in, o_t)
        fmts = {"bf": ttnn.bfloat16, "b8": ttnn.bfloat8_b}
        inj_specs = [(26, 16, 2048, "bf")] + _HC2_CB_INJ[1:]
        all_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7)),
                                     ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(8, 1)),
                                     ttnn.CoreRange(ttnn.CoreCoord(9, 0), ttnn.CoreCoord(9, 3))])
        cbs = [ttnn.CBDescriptor(total_size=page * n, core_ranges=_HC2_ALLCRS, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmts[f], page_size=page)])
            for (i, n, page, f) in (_HC2_CB_BASE + inj_specs)] + ag4._fuse_row0_cbs
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(4)]

        dt = lambda t: ttnn.get_device_tensors(t)
        h_dts, nw_dts, w1_dts, w2_dts = dt(h_t), dt(self.nw32), dt(self.w1_hc2), dt(self.w2_hc2)
        mx_dts, ib_dts, o_dts, iv_dts, ho_dts = dt(mixed_t), dt(ib_use), dt(o_t), dt(iv_use), dt(ho_use)
        ag_in_dts, st_dts = dt(ag4_in), dt(st)
        nt_rank = H // 32
        tx_half, loc_q = nt_rank // 2, nt_rank // 4
        edm0 = ag4._fuse_sem_nocs[0]
        rect_args = list(all_rects[0]) + list(all_rects[1]) + [edm0.x, edm0.y]

        mesh_pd = ttnn.MeshProgramDescriptor()
        for r in range(4):
            h_a, nw_a, w1_a, w2_a = h_dts[r].buffer_address(), nw_dts[r].buffer_address(), w1_dts[r].buffer_address(), w2_dts[r].buffer_address()
            mx_a, ib_a, o_a, iv_a, ho_a = mx_dts[r].buffer_address(), ib_dts[r].buffer_address(), o_dts[r].buffer_address(), iv_dts[r].buffer_address(), ho_dts[r].buffer_address()
            args_w, args_wc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for m, c in enumerate(_HC2_W64):
                rp, cp = pr[m >> 5], pw[m & 15]
                args_w[c.x][c.y] = [h_a, nw_a, w1_a, w2_a, mx_a, ib_a, o_a, iv_a, ho_a, m, rp.x, rp.y, cp.x, cp.y]
                args_wc[c.x][c.y] = [m]
            args_r0, args_r1, args_rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            r0_tail = list(all_rects[0]) + list(all_rects[1]) + [pr[0].x, pr[0].y, ib_a]
            r1_tail = [pr[0].x, pr[0].y] + list(all_rects[1])
            for rid, c in enumerate(_HC2_R2):
                args_r0[c.x][c.y] = [rid] + r0_tail
                args_r1[c.x][c.y] = [rid] + r1_tail
                args_rc[c.x][c.y] = [rid]
            rr_e0, rr_e1, tx_ranges = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), []
            for i, c in enumerate(ag4._fuse_cores):
                tx_range = (3 - r) if i < 2 else r
                tx_ranges.append(tx_range)
                tx_t0 = 0 if (i % 2 == 0) else tx_half
                loc_t0 = i * loc_q
                rr_e0[c.x][c.y] = [i, tx_t0, tx_half, loc_t0, loc_q, tx_range]
                tgt = ag4._fuse_sem_nocs[i % 2]
                rr_e1[c.x][c.y] = [i, tx_t0, tx_half, loc_t0, loc_q, tx_range, tgt.x, tgt.y]
            cr_edm = [ag_in_dts[r].buffer_address(), o_a, gs_c0, gs_c1, st_dts[r].buffer_address(), r] + rect_args
            kernels = [
                kd("hc2_worker_dm.cpp", [0, combine, 4, write_h] + acc9, args_w, ttnn.ReaderConfigDescriptor(), _HC2_WCRS, defs=[("HC2_FUSE_AG4", "1")]),
                kd("hc2_worker_dm.cpp", [1, combine, 4, write_h] + acc9, args_w, ttnn.WriterConfigDescriptor(), _HC2_WCRS, defs=[("HC2_FUSE_AG4", "1")]),
                kd("hc2_worker_compute.cpp", [4, write_h], args_wc, cc_w, _HC2_WCRS),
                kd("hc2_red_dm.cpp", [0, combine] + acc_ib, args_r0, ttnn.ReaderConfigDescriptor(), _HC2_RCRS),
                kd("hc2_red_dm.cpp", [1, combine] + acc_ib, args_r1, ttnn.WriterConfigDescriptor(), _HC2_RCRS),
                kd("hc2_red_compute.cpp", [_bits(1.0 / H), _bits(EPS), combine], args_rc, cc_r, _HC2_RCRS),
                kd("ag4_row0_edm_dm.cpp", [0, nt_rank, 3] + acc_ag, rr_e0, ttnn.ReaderConfigDescriptor(), ag4._fuse_crs, cr=cr_edm),
                kd("ag4_row0_edm_dm.cpp", [1, nt_rank, 3] + acc_ag, rr_e1, ttnn.WriterConfigDescriptor(), ag4._fuse_crs, cr=cr_edm, defs=ag4.defines),
            ]
            prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
            for i, c in enumerate(ag4._fuse_cores):
                if tx_ranges[i] > 0:
                    dst_r = (r + 1) if i < 2 else (r - 1)
                    fa = ttnn.setup_fabric_connection(ag4.fids[r], ag4.fids[dst_r], i % 2, prog, c)
                    prog.kernels[7].runtime_args[c.x][c.y].extend(fa)
            mc_r = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = prog
        io = [h_t, self.nw32, self.w1_hc2, self.w2_hc2, mixed_t, ag4_in, o_t, st]
        if ib_t is not None:
            io.append(ib_t)
        io.append(iv_t)
        if write_h:
            io.append(hout_t)
        ttnn.generic_op(io, mesh_pd)

    def _run_hc2(self, h_t, mixed_t, ib_t=None, o_t=None, iv_t=None, hout_t=None, combine=1, fuse_inj=0, write_h=0, ag4=None, ag4_in=None):
        if ag4 is not None:
            return self._run_hc2_fuse_ag4(ag4, ag4_in, h_t, mixed_t, ib_t=ib_t, iv_t=iv_t, hout_t=hout_t, combine=combine, write_h=write_h)
        pr, pw, all_rects = _hc2_geom(self.mesh)
        ib_use = ib_t if ib_t is not None else mixed_t
        o_use = o_t if o_t is not None else mixed_t
        iv_use = iv_t if iv_t is not None else mixed_t
        ho_use = hout_t if hout_t is not None else h_t

        args_w = ttnn.RuntimeArgs()
        args_wc = ttnn.RuntimeArgs()
        h_a, nw_a, w1_a, w2_a = h_t.buffer_address(), self.nw32.buffer_address(), self.w1_hc2.buffer_address(), self.w2_hc2.buffer_address()
        mx_a, ib_a, o_a, iv_a, ho_a = mixed_t.buffer_address(), ib_use.buffer_address(), o_use.buffer_address(), iv_use.buffer_address(), ho_use.buffer_address()
        for m, c in enumerate(_HC2_W64):
            rp = pr[m >> 5]
            cp = pw[m & 15]
            args_w[c.x][c.y] = [h_a, nw_a, w1_a, w2_a, mx_a, ib_a, o_a, iv_a, ho_a, m, rp.x, rp.y, cp.x, cp.y]
            args_wc[c.x][c.y] = [m]

        args_r0 = ttnn.RuntimeArgs()
        args_r1 = ttnn.RuntimeArgs()
        args_rc = ttnn.RuntimeArgs()
        r0_tail = list(all_rects[0]) + list(all_rects[1]) + [pr[0].x, pr[0].y, ib_a]
        r1_tail = [pr[0].x, pr[0].y] + list(all_rects[1])
        for rid, c in enumerate(_HC2_R2):
            args_r0[c.x][c.y] = [rid] + r0_tail
            args_r1[c.x][c.y] = [rid] + r1_tail
            args_rc[c.x][c.y] = [rid]

        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        kd = lambda src, ct, rt, cfg, crs: ttnn.KernelDescriptor(
            kernel_source=f"{KDIR_HC2}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)

        fid_map = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}
        cc_w = ttnn.ComputeConfigDescriptor(math_fidelity=fid_map[self.hc2_fid], fp32_dest_acc_en=self.hc2_fp32, math_approx_mode=False)
        cc_r = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)

        acc9 = acc(h_t, self.nw32, self.w1_hc2, self.w2_hc2, mixed_t, ib_use, o_use, iv_use, ho_use)
        acc_ib = acc(ib_use)
        kernels = [
            kd("hc2_worker_dm.cpp", [0, combine, fuse_inj, write_h] + acc9, args_w, ttnn.ReaderConfigDescriptor(), _HC2_WCRS),
            kd("hc2_worker_dm.cpp", [1, combine, fuse_inj, write_h] + acc9, args_w, ttnn.WriterConfigDescriptor(), _HC2_WCRS),
            kd("hc2_worker_compute.cpp", [fuse_inj, write_h], args_wc, cc_w, _HC2_WCRS),
            kd("hc2_red_dm.cpp", [0, combine] + acc_ib, args_r0, ttnn.ReaderConfigDescriptor(), _HC2_RCRS),
            kd("hc2_red_dm.cpp", [1, combine] + acc_ib, args_r1, ttnn.WriterConfigDescriptor(), _HC2_RCRS),
            kd("hc2_red_compute.cpp", [_bits(1.0 / H), _bits(EPS), combine], args_rc, cc_r, _HC2_RCRS),
        ]
        fmts = {"bf": ttnn.bfloat16, "b8": ttnn.bfloat8_b}
        inj_specs = [(26, 4 * max(1, fuse_inj), 2048, "bf")] + _HC2_CB_INJ[1:] if fuse_inj else []
        specs = _HC2_CB_BASE + inj_specs
        cbs = [ttnn.CBDescriptor(total_size=page * n, core_ranges=_HC2_ALLCRS, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmts[f], page_size=page)])
            for (i, n, page, f) in specs]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=_HC2_ALLCRS, initial_value=0) for i in range(3)]
        io = [h_t, self.nw32, self.w1_hc2, self.w2_hc2, mixed_t]
        if ib_t is not None:
            io.append(ib_t)
        if fuse_inj:
            io.extend([o_t, iv_t])
            if write_h:
                io.append(hout_t)
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))

    def call_hc2(self, h, compact_inj=False, l1_out=None, out_mc=None):
        """1-program decode HC (M == 1): h [1,4,1,H] -> (mixed [1,1,1,H], injb/inj_v or None)."""
        assert self.hc2 and h.shape[-2] == 1 and h.dtype == ttnn.bfloat16 and h.layout == ttnn.TILE_LAYOUT
        alloc = lambda shp, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.allocate_tensor_on_device(
            ttnn.Shape(shp), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, mc)
        use_l1 = self.hc2_l1 if l1_out is None else l1_out
        combine = 0 if not self.combine else (2 if compact_inj else 1)
        mc_out = out_mc if out_mc is not None else (ttnn.L1_MEMORY_CONFIG if use_l1 else ttnn.DRAM_MEMORY_CONFIG)
        mixed = alloc([1, 1, 1, H], mc_out)
        ib = alloc([1, 1, 32, 256]) if combine == 2 else (alloc([1, HC, 1, H]) if combine == 1 else None)
        self._run_hc2(h, mixed, ib_t=ib, combine=combine, fuse_inj=0, write_h=0)
        return mixed, ib

    def call_hc2_inj(self, h_prev, iv_prev, o_prev, write_h=True, compact_inj=True, l1_out=None, out_mc=None, fuse_ar=False, ag4=None):
        """1-program fused inject + decode HC (M == 1): h_new = h_prev + iv_prev * o_prev, then HC(h_new).
        fuse_ar=True/2/4: o_prev is AllGather output [1, ND, 1, H] (fuses sum over 2 or 4 shards inside Phase 0!)."""
        assert self.hc2 and h_prev.shape[-2] == 1 and o_prev.shape[-2] == 1
        if ag4 is not None:
            assert fuse_ar in (True, 4) and (len(o_prev.shape) < 4 or int(o_prev.shape[1]) == 1), o_prev.shape
            f_inj = 4
        elif fuse_ar:
            f_inj = int(o_prev.shape[1]) if fuse_ar is True else int(fuse_ar)
            assert f_inj in (2, 4) and int(o_prev.shape[1]) == f_inj, f"fuse_ar requires [1,2|4,1,H], got {o_prev.shape}"
        else:
            f_inj = 1
        assert h_prev.dtype == ttnn.bfloat16 and o_prev.dtype == ttnn.bfloat16
        assert h_prev.layout == ttnn.TILE_LAYOUT and o_prev.layout == ttnn.TILE_LAYOUT
        alloc = lambda shp, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.allocate_tensor_on_device(
            ttnn.Shape(shp), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, mc)
        use_l1 = self.hc2_l1 if l1_out is None else l1_out
        combine = 0 if not self.combine else (2 if compact_inj else 1)
        mc_out = out_mc if out_mc is not None else (ttnn.L1_MEMORY_CONFIG if use_l1 else ttnn.DRAM_MEMORY_CONFIG)
        mixed = alloc([1, 1, 1, H], mc_out)
        ib = alloc([1, 1, 32, 256]) if combine == 2 else (alloc([1, HC, 1, H]) if combine == 1 else None)
        hout = alloc([1, HC, 1, H]) if write_h else None
        self._run_hc2(h_prev, mixed, ib_t=ib, o_t=o_prev, iv_t=iv_prev, hout_t=hout,
                      combine=combine, fuse_inj=f_inj, write_h=int(write_h), ag4=ag4, ag4_in=(o_prev if ag4 is not None else None))
        return (mixed, ib, hout) if write_h else (mixed, ib)

    def _run_hc2_m8_opt_fuse_ag4(self, ag4, ag4_in, h_t, mixed_t, ib_t=None, iv_t=None, hout_t=None, combine=1, write_h=0, out_bf8=False):
        M = int(h_t.shape[-2])
        pr8, pw, all_rects = _hc2m8o_geom(self.mesh)
        slot = ag4.next_fuse_slot()
        outs, chunk_b = ag4._get_fuse_outs(M, H, ag4_in.dtype)
        o_t = outs[slot]
        gsem_addr = ag4._fuse_gsem_addrs[slot]
        k_pkt = 2 if chunk_b == 512 else (4 if chunk_b == 1024 else 2)
        nt_rank = H // 32
        tx_half, loc_q = nt_rank // 2, nt_rank // 4
        ib_use = ib_t if ib_t is not None else mixed_t
        iv_use = iv_t if iv_t is not None else mixed_t
        ho_use = hout_t if hout_t is not None else h_t

        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        kd = lambda src, ct, rt, cfg, crs, cr=None, defs=None: ttnn.KernelDescriptor(
            kernel_source=f"{KDIR_HC2}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt,
            common_runtime_args=(cr if cr is not None else []), defines=(defs if defs is not None else []), config=cfg)

        fid_map = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}
        cc_w = ttnn.ComputeConfigDescriptor(math_fidelity=fid_map[self.hc2_fid], fp32_dest_acc_en=self.hc2_fp32, math_approx_mode=False)
        cc_r = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        acc9 = acc(h_t, self.nw32, self.w1_hc2, self.w2_hc2, mixed_t, ib_use, o_t, iv_use, ho_use)
        acc_ib = acc(ib_use)
        acc_ag = acc(ag4_in, o_t)
        _edm_iso = os.environ.get("Q4_HC2_EDM_ISO", "0")
        _iso_defs = (
            [("HC2_EDM_ISO", "1")] if _edm_iso == "1" else
            ([("HC2_EDM_ISO2", "1")] if _edm_iso == "2" else
             ([("HC2_EDM_ISO3", "1")] if _edm_iso == "3" else []))
        )
        wdefs = ([("HC2_MIX_BF8", "1")] if out_bf8 else []) + [("HC2_FUSE_AG4", "1")] + _iso_defs

        fmts = {"bf": ttnn.bfloat16, "b8": ttnn.bfloat8_b, "b4": ttnn.bfloat4_b}
        base_specs = [((24, 4, 1088, "b8") if (out_bf8 and sp[0] == 24) else sp) for sp in _HC2M8O_CB_BASE]
        specs = base_specs + ([(26, 16, 2048, "bf")] + _HC2_CB_INJ[1:])
        all_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7)),
                                     ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(8, 7)),
                                     ttnn.CoreRange(ttnn.CoreCoord(9, 0), ttnn.CoreCoord(9, 3))])
        cbs = [ttnn.CBDescriptor(total_size=page * n, core_ranges=_HC2M8O_ALLCRS, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmts[f], page_size=page)])
            for (i, n, page, f) in specs] + ag4._fuse_cbs
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(6)]

        dt = lambda t: ttnn.get_device_tensors(t)
        h_dts, nw_dts, w1_dts, w2_dts = dt(h_t), dt(self.nw32), dt(self.w1_hc2), dt(self.w2_hc2)
        mx_dts, ib_dts, o_dts, iv_dts, ho_dts = dt(mixed_t), dt(ib_use), dt(o_t), dt(iv_use), dt(ho_use)
        ag_in_dts = dt(ag4_in)
        edm0 = ag4._fuse_sem_nocs[0]
        rect_args = list(all_rects[0]) + list(all_rects[1]) + [edm0.x, edm0.y]

        mesh_pd = ttnn.MeshProgramDescriptor()
        for r in range(4):
            h_a, nw_a, w1_a, w2_a = h_dts[r].buffer_address(), nw_dts[r].buffer_address(), w1_dts[r].buffer_address(), w2_dts[r].buffer_address()
            mx_a, ib_a, o_a, iv_a, ho_a = mx_dts[r].buffer_address(), ib_dts[r].buffer_address(), o_dts[r].buffer_address(), iv_dts[r].buffer_address(), ho_dts[r].buffer_address()
            args_w, args_wc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for m, c in enumerate(_HC2_W64):
                s = m >> 4
                rpa, rpb, cp = pr8[s], pr8[4 + s], pw[m & 15]
                args_w[c.x][c.y] = [h_a, nw_a, w1_a, w2_a, mx_a, ib_a, o_a, iv_a, ho_a, m, rpa.x, rpa.y, rpb.x, rpb.y, cp.x, cp.y]
                args_wc[c.x][c.y] = [m]
            args_r0, args_r1, args_rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for idx, c in enumerate(_HC2M8O_R8):
                grp, rid = idx >> 2, idx & 3
                sr0 = pr8[grp * 4]
                args_r0[c.x][c.y] = [rid, grp] + list(all_rects[0]) + list(all_rects[1]) + [sr0.x, sr0.y, ib_a]
                args_r1[c.x][c.y] = [rid, grp, sr0.x, sr0.y] + list(all_rects[1])
                args_rc[c.x][c.y] = [rid, grp]
            rr_e0, rr_e1, tx_ranges = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), []
            for i, c in enumerate(ag4._fuse_cores):
                is_fwd = i < 2
                tx_range = (3 - r) if is_fwd else r
                exp_sem = r if is_fwd else (3 - r)
                tx_ranges.append(tx_range)
                tx_t0 = 0 if (i % 2 == 0) else tx_half
                loc_t0 = i * loc_q
                rr_e0[c.x][c.y] = [i, tx_t0, tx_half, loc_t0, loc_q, tx_range]
                nc = ag4._fuse_sem_nocs[i]
                rr_e1[c.x][c.y] = [i, tx_t0, tx_half, loc_t0, loc_q, tx_range, exp_sem, nc.x, nc.y]
            cr_edm = [ag_in_dts[r].buffer_address(), o_a, gsem_addr, r] + rect_args
            kernels = [
                kd("hc2m8o2_worker_dm.cpp", [0, combine, 4, write_h] + acc9, args_w, ttnn.ReaderConfigDescriptor(), _HC2_WCRS, defs=wdefs),
                kd("hc2m8o2_worker_dm.cpp", [1, combine, 4, write_h] + acc9, args_w, ttnn.WriterConfigDescriptor(), _HC2_WCRS, defs=wdefs),
                kd("hc2m8o2_worker_compute.cpp", [4, write_h], args_wc, cc_w, _HC2_WCRS),
                kd("hc2m8o2_red_dm.cpp", [0, combine] + acc_ib, args_r0, ttnn.ReaderConfigDescriptor(), _HC2M8O_RCRS),
                kd("hc2m8o2_red_dm.cpp", [1, combine] + acc_ib, args_r1, ttnn.WriterConfigDescriptor(), _HC2M8O_RCRS),
                kd("hc2m8o2_red_compute.cpp", [_bits(1.0 / H), _bits(EPS), combine], args_rc, cc_r, _HC2M8O_RCRS),
                kd("ag4_edm_dm.cpp", [0, chunk_b, k_pkt, nt_rank, 3] + acc_ag, rr_e0, ttnn.ReaderConfigDescriptor(), ag4._fuse_crs, cr=cr_edm),
                kd("ag4_edm_dm.cpp", [1, chunk_b, k_pkt, nt_rank, 3] + acc_ag, rr_e1, ttnn.WriterConfigDescriptor(), ag4._fuse_crs, cr=cr_edm, defs=ag4.defines),
            ]
            prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
            for i, c in enumerate(ag4._fuse_cores):
                if tx_ranges[i] > 0:
                    dst_r = (r + 1) if i < 2 else (r - 1)
                    fa = ttnn.setup_fabric_connection(ag4.fids[r], ag4.fids[dst_r], i % 2, prog, c)
                    prog.kernels[7].runtime_args[c.x][c.y].extend(fa)
            mc_r = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = prog
        io = [h_t, self.nw32, self.w1_hc2, self.w2_hc2, mixed_t, ag4_in, o_t]
        if ib_t is not None:
            io.append(ib_t)
        io.append(iv_t)
        if write_h:
            io.append(hout_t)
        ttnn.generic_op(io, mesh_pd)

    def _run_hc2_m8_opt(self, h_t, mixed_t, ib_t=None, o_t=None, iv_t=None, hout_t=None, combine=1, fuse_inj=0, write_h=0, out_bf8=False, ag4=None, ag4_in=None):
        if ag4 is not None:
            return self._run_hc2_m8_opt_fuse_ag4(ag4, ag4_in, h_t, mixed_t, ib_t=ib_t, iv_t=iv_t, hout_t=hout_t, combine=combine, write_h=write_h, out_bf8=out_bf8)
        pr8, pw, all_rects = _hc2m8o_geom(self.mesh)
        ib_use = ib_t if ib_t is not None else mixed_t
        o_use = o_t if o_t is not None else mixed_t
        iv_use = iv_t if iv_t is not None else mixed_t
        ho_use = hout_t if hout_t is not None else h_t

        args_w = ttnn.RuntimeArgs()
        args_wc = ttnn.RuntimeArgs()
        h_a, nw_a, w1_a, w2_a = h_t.buffer_address(), self.nw32.buffer_address(), self.w1_hc2.buffer_address(), self.w2_hc2.buffer_address()
        mx_a, ib_a, o_a, iv_a, ho_a = mixed_t.buffer_address(), ib_use.buffer_address(), o_use.buffer_address(), iv_use.buffer_address(), ho_use.buffer_address()
        for m, c in enumerate(_HC2_W64):
            s = m >> 4
            rpa = pr8[s]
            rpb = pr8[4 + s]
            cp = pw[m & 15]
            args_w[c.x][c.y] = [h_a, nw_a, w1_a, w2_a, mx_a, ib_a, o_a, iv_a, ho_a, m, rpa.x, rpa.y, rpb.x, rpb.y, cp.x, cp.y]
            args_wc[c.x][c.y] = [m]

        args_r0 = ttnn.RuntimeArgs()
        args_r1 = ttnn.RuntimeArgs()
        args_rc = ttnn.RuntimeArgs()
        for idx, c in enumerate(_HC2M8O_R8):
            grp = idx >> 2
            rid = idx & 3
            sr0 = pr8[grp * 4]
            args_r0[c.x][c.y] = [rid, grp] + list(all_rects[0]) + list(all_rects[1]) + [sr0.x, sr0.y, ib_a]
            args_r1[c.x][c.y] = [rid, grp, sr0.x, sr0.y] + list(all_rects[1])
            args_rc[c.x][c.y] = [rid, grp]

        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        kd = lambda src, ct, rt, cfg, crs, defs=[]: ttnn.KernelDescriptor(
            kernel_source=f"{KDIR_HC2}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt, defines=defs, config=cfg)

        fid_map = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}
        cc_w = ttnn.ComputeConfigDescriptor(math_fidelity=fid_map[self.hc2_fid], fp32_dest_acc_en=self.hc2_fp32, math_approx_mode=False)
        cc_r = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)

        acc9 = acc(h_t, self.nw32, self.w1_hc2, self.w2_hc2, mixed_t, ib_use, o_use, iv_use, ho_use)
        acc_ib = acc(ib_use)
        wdefs = [("HC2_MIX_BF8", "1")] if out_bf8 else []
        kernels = [
            kd("hc2m8o2_worker_dm.cpp", [0, combine, fuse_inj, write_h] + acc9, args_w, ttnn.ReaderConfigDescriptor(), _HC2_WCRS, wdefs),
            kd("hc2m8o2_worker_dm.cpp", [1, combine, fuse_inj, write_h] + acc9, args_w, ttnn.WriterConfigDescriptor(), _HC2_WCRS, wdefs),
            kd("hc2m8o2_worker_compute.cpp", [fuse_inj, write_h], args_wc, cc_w, _HC2_WCRS),
            kd("hc2m8o2_red_dm.cpp", [0, combine] + acc_ib, args_r0, ttnn.ReaderConfigDescriptor(), _HC2M8O_RCRS),
            kd("hc2m8o2_red_dm.cpp", [1, combine] + acc_ib, args_r1, ttnn.WriterConfigDescriptor(), _HC2M8O_RCRS),
            kd("hc2m8o2_red_compute.cpp", [_bits(1.0 / H), _bits(EPS), combine], args_rc, cc_r, _HC2M8O_RCRS),
        ]
        fmts = {"bf": ttnn.bfloat16, "b8": ttnn.bfloat8_b}
        base_specs = [((24, 4, 1088, "b8") if (out_bf8 and sp[0] == 24) else sp) for sp in _HC2M8O_CB_BASE]
        cb_inj = ([(26, 4 * fuse_inj, 2048, "bf")] + _HC2_CB_INJ[1:]) if fuse_inj >= 2 else (_HC2_CB_INJ if fuse_inj else [])
        specs = base_specs + cb_inj
        cbs = [ttnn.CBDescriptor(total_size=page * n, core_ranges=_HC2M8O_ALLCRS, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmts[f], page_size=page)])
            for (i, n, page, f) in specs]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=_HC2M8O_ALLCRS, initial_value=0) for i in range(6)]
        io = [h_t, self.nw32, self.w1_hc2, self.w2_hc2, mixed_t]
        if ib_t is not None:
            io.append(ib_t)
        if fuse_inj:
            io.extend([o_t, iv_t])
            if write_h:
                io.append(hout_t)
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))

    def _run_hc2_m8(self, h_t, mixed_t, ib_t=None, o_t=None, iv_t=None, hout_t=None, combine=1, fuse_inj=0, write_h=0, out_bf8=False, ag4=None, ag4_in=None):
        if self.hc2_m8_opt and (ag4 is not None or fuse_inj < 2 or os.environ.get("Q4_HCFUSE2_M8_OPT_AR", "0") == "1"):
            return self._run_hc2_m8_opt(h_t, mixed_t, ib_t=ib_t, o_t=o_t, iv_t=iv_t, hout_t=hout_t,
                                        combine=combine, fuse_inj=fuse_inj, write_h=write_h, out_bf8=out_bf8, ag4=ag4, ag4_in=ag4_in)
        assert ag4 is None, "Q4_HC2_FUSE_AG4 for M<=8 requires Q4_HCFUSE2_M8_OPT=1"
        pr, pw, all_rects = _hc2m8_geom(self.mesh)
        ib_use = ib_t if ib_t is not None else mixed_t
        o_use = o_t if o_t is not None else mixed_t
        iv_use = iv_t if iv_t is not None else mixed_t
        ho_use = hout_t if hout_t is not None else h_t

        args_w = ttnn.RuntimeArgs()
        args_wc = ttnn.RuntimeArgs()
        h_a, nw_a, w1_a, w2_a = h_t.buffer_address(), self.nw32.buffer_address(), self.w1_hc2.buffer_address(), self.w2_hc2.buffer_address()
        mx_a, ib_a, o_a, iv_a, ho_a = mixed_t.buffer_address(), ib_use.buffer_address(), o_use.buffer_address(), iv_use.buffer_address(), ho_use.buffer_address()
        for m, c in enumerate(_HC2_W64):
            rp = pr[m >> 4]   # 4 stream reducers: SR[s] for stream s = m >> 4
            cp = pw[m & 15]
            args_w[c.x][c.y] = [h_a, nw_a, w1_a, w2_a, mx_a, ib_a, o_a, iv_a, ho_a, m, rp.x, rp.y, cp.x, cp.y]
            args_wc[c.x][c.y] = [m]

        args_r0 = ttnn.RuntimeArgs()
        args_r1 = ttnn.RuntimeArgs()
        args_rc = ttnn.RuntimeArgs()
        r0_tail = list(all_rects[0]) + list(all_rects[1]) + [pr[0].x, pr[0].y, ib_a]
        r1_tail = [pr[0].x, pr[0].y] + list(all_rects[1])
        for rid, c in enumerate(_HC2M8_R4):
            args_r0[c.x][c.y] = [rid] + r0_tail
            args_r1[c.x][c.y] = [rid] + r1_tail
            args_rc[c.x][c.y] = [rid]

        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        kd = lambda src, ct, rt, cfg, crs, defs=[]: ttnn.KernelDescriptor(
            kernel_source=f"{KDIR_HC2}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt, defines=defs, config=cfg)

        fid_map = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}
        cc_w = ttnn.ComputeConfigDescriptor(math_fidelity=fid_map[self.hc2_fid], fp32_dest_acc_en=self.hc2_fp32, math_approx_mode=False)
        cc_r = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)

        acc9 = acc(h_t, self.nw32, self.w1_hc2, self.w2_hc2, mixed_t, ib_use, o_use, iv_use, ho_use)
        acc_ib = acc(ib_use)
        wdefs = [("HC2_MIX_BF8", "1")] if out_bf8 else []
        kernels = [
            kd("hc2m8_worker_dm.cpp", [0, combine, fuse_inj, write_h] + acc9, args_w, ttnn.ReaderConfigDescriptor(), _HC2_WCRS, wdefs),
            kd("hc2m8_worker_dm.cpp", [1, combine, fuse_inj, write_h] + acc9, args_w, ttnn.WriterConfigDescriptor(), _HC2_WCRS, wdefs),
            kd("hc2m8_worker_compute.cpp", [fuse_inj, write_h], args_wc, cc_w, _HC2_WCRS),
            kd("hc2m8_red_dm.cpp", [0, combine] + acc_ib, args_r0, ttnn.ReaderConfigDescriptor(), _HC2M8_RCRS),
            kd("hc2m8_red_dm.cpp", [1, combine] + acc_ib, args_r1, ttnn.WriterConfigDescriptor(), _HC2M8_RCRS),
            kd("hc2m8_red_compute.cpp", [_bits(1.0 / H), _bits(EPS), combine], args_rc, cc_r, _HC2M8_RCRS),
        ]
        fmts = {"bf": ttnn.bfloat16, "b8": ttnn.bfloat8_b}
        cb_inj = ([(26, 4 * fuse_inj, 2048, "bf")] + _HC2_CB_INJ[1:]) if fuse_inj >= 2 else (_HC2_CB_INJ if fuse_inj else [])
        base_specs = [((24, 4, 1088, "b8") if (out_bf8 and sp[0] == 24) else sp) for sp in _HC2M8_CB_BASE]
        specs = base_specs + cb_inj
        cbs = [ttnn.CBDescriptor(total_size=page * n, core_ranges=_HC2M8_ALLCRS, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmts[f], page_size=page)])
            for (i, n, page, f) in specs]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=_HC2M8_ALLCRS, initial_value=0) for i in range(3)]
        io = [h_t, self.nw32, self.w1_hc2, self.w2_hc2, mixed_t]
        if ib_t is not None:
            io.append(ib_t)
        if fuse_inj:
            io.extend([o_t, iv_t])
            if write_h:
                io.append(hout_t)
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))

    def call_hc2_m8(self, h, compact_inj=False, l1_out=None, out_mc=None):
        """1-program 68-core verify HC (M <= 8): h [1,4,M,H] -> (mixed [1,1,M,H], injb/inj_v or None)."""
        M = h.shape[-2]
        assert self.hc2_m8 and 1 <= M <= 8 and h.dtype == ttnn.bfloat16 and h.layout == ttnn.TILE_LAYOUT, (M, h.dtype)
        alloc = lambda shp, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.allocate_tensor_on_device(
            ttnn.Shape(shp), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, mc)
        use_l1 = self.hc2_l1 if l1_out is None else l1_out
        combine = 0 if not self.combine else (2 if compact_inj else 1)
        mc_out = out_mc if out_mc is not None else (ttnn.L1_MEMORY_CONFIG if use_l1 else ttnn.DRAM_MEMORY_CONFIG)
        mixed = alloc([1, 1, M, H], mc_out)
        ib = alloc([1, 1, 32, 256]) if combine == 2 else (alloc([1, HC, M, H]) if combine == 1 else None)
        self._run_hc2_m8(h, mixed, ib_t=ib, combine=combine, fuse_inj=0, write_h=0)
        return mixed, ib

    def call_hc2_m8_inj(self, h_prev, iv_prev, o_prev, write_h=True, compact_inj=True, l1_out=None, out_mc=None, fuse_ar=False, out_bf8=False, ag4=None):
        """1-program 68-core fused inject + verify HC (M <= 8): h_new = h_prev + iv_prev * o_prev, then HC(h_new).
        fuse_ar=True/2/4: o_prev is AllGather output [1, ND, M, H] (fuses sum over 2 or 4 shards inside Phase 0!)."""
        M = h_prev.shape[-2]
        assert self.hc2_m8 and 1 <= M <= 8 and o_prev.shape[-2] == M
        if ag4 is not None:
            assert fuse_ar in (True, 4) and (len(o_prev.shape) < 4 or int(o_prev.shape[1]) == 1), o_prev.shape
            f_inj = 4
        elif fuse_ar:
            f_inj = int(o_prev.shape[1]) if fuse_ar is True else int(fuse_ar)
            assert f_inj in (2, 4) and int(o_prev.shape[1]) == f_inj, f"fuse_ar requires [1,2|4,M,H], got {o_prev.shape}"
        else:
            f_inj = 1
        assert h_prev.dtype == ttnn.bfloat16 and o_prev.dtype == ttnn.bfloat16
        assert h_prev.layout == ttnn.TILE_LAYOUT and o_prev.layout == ttnn.TILE_LAYOUT
        alloc = lambda shp, mc=ttnn.DRAM_MEMORY_CONFIG, dt=ttnn.bfloat16: ttnn.allocate_tensor_on_device(
            ttnn.Shape(shp), dt, ttnn.TILE_LAYOUT, self.mesh, mc)
        use_l1 = self.hc2_l1 if l1_out is None else l1_out
        combine = 0 if not self.combine else (2 if compact_inj else 1)
        mc_out = out_mc if out_mc is not None else (ttnn.L1_MEMORY_CONFIG if use_l1 else ttnn.DRAM_MEMORY_CONFIG)
        mixed = alloc([1, 1, M, H], mc_out, ttnn.bfloat8_b if out_bf8 else ttnn.bfloat16)
        ib = alloc([1, 1, 32, 256]) if combine == 2 else (alloc([1, HC, M, H]) if combine == 1 else None)
        hout = alloc([1, HC, M, H]) if write_h else None
        self._run_hc2_m8(h_prev, mixed, ib_t=ib, o_t=o_prev, iv_t=iv_prev, hout_t=hout,
                         combine=combine, fuse_inj=f_inj, write_h=int(write_h), out_bf8=out_bf8, ag4=ag4, ag4_in=(o_prev if ag4 is not None else None))
        return (mixed, ib, hout) if write_h else (mixed, ib)

    def _run_hc2_m32(self, h_t, mixed_t, ib_t=None, o_t=None, iv_t=None, hout_t=None, combine=1, fuse_inj=0, write_h=0):
        """1-program 68-core full-tile HC verify (M <= 32, e.g. B=4 x R=8 DFlash2!)."""
        pr, pw, all_rects = _hc2m8_geom(self.mesh)
        ib_use = ib_t if ib_t is not None else mixed_t
        o_use = o_t if o_t is not None else mixed_t
        iv_use = iv_t if iv_t is not None else mixed_t
        ho_use = hout_t if hout_t is not None else h_t

        args_w = ttnn.RuntimeArgs()
        args_wc = ttnn.RuntimeArgs()
        h_a, nw_a, w1_a, w2_a = h_t.buffer_address(), self.nw32.buffer_address(), self.w1_hc2.buffer_address(), self.w2_hc2.buffer_address()
        mx_a, ib_a, o_a, iv_a, ho_a = mixed_t.buffer_address(), ib_use.buffer_address(), o_use.buffer_address(), iv_use.buffer_address(), ho_use.buffer_address()
        for m, c in enumerate(_HC2_W64):
            rp = pr[m >> 4]
            cp = pw[m & 15]
            args_w[c.x][c.y] = [h_a, nw_a, w1_a, w2_a, mx_a, ib_a, o_a, iv_a, ho_a, m, rp.x, rp.y, cp.x, cp.y]
            args_wc[c.x][c.y] = [m]

        args_r0 = ttnn.RuntimeArgs()
        args_r1 = ttnn.RuntimeArgs()
        args_rc = ttnn.RuntimeArgs()
        r0_tail = list(all_rects[0]) + list(all_rects[1]) + [pr[0].x, pr[0].y, ib_a]
        r1_tail = [pr[0].x, pr[0].y] + list(all_rects[1])
        for rid, c in enumerate(_HC2M8_R4):
            args_r0[c.x][c.y] = [rid] + r0_tail
            args_r1[c.x][c.y] = [rid] + r1_tail
            args_rc[c.x][c.y] = [rid]

        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        kd = lambda src, ct, rt, cfg, crs: ttnn.KernelDescriptor(
            kernel_source=f"{KDIR_HC2}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)

        fid_map = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}
        cc_w = ttnn.ComputeConfigDescriptor(math_fidelity=fid_map[self.hc2_fid], fp32_dest_acc_en=self.hc2_fp32, math_approx_mode=False)
        cc_r = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)

        acc9 = acc(h_t, self.nw32, self.w1_hc2, self.w2_hc2, mixed_t, ib_use, o_use, iv_use, ho_use)
        acc_ib = acc(ib_use)
        kernels = [
            kd("hc2m32_worker_dm.cpp", [0, combine, fuse_inj, write_h] + acc9, args_w, ttnn.ReaderConfigDescriptor(), _HC2_WCRS),
            kd("hc2m32_worker_dm.cpp", [1, combine, fuse_inj, write_h] + acc9, args_w, ttnn.WriterConfigDescriptor(), _HC2_WCRS),
            kd("hc2m32_worker_compute.cpp", [fuse_inj, write_h], args_wc, cc_w, _HC2_WCRS),
            kd("hc2m32_red_dm.cpp", [0, combine] + acc_ib, args_r0, ttnn.ReaderConfigDescriptor(), _HC2M8_RCRS),
            kd("hc2m32_red_dm.cpp", [1, combine] + acc_ib, args_r1, ttnn.WriterConfigDescriptor(), _HC2M8_RCRS),
            kd("hc2m32_red_compute.cpp", [_bits(1.0 / H), _bits(EPS), combine], args_rc, cc_r, _HC2M8_RCRS),
        ]
        fmts = {"bf": ttnn.bfloat16, "b8": ttnn.bfloat8_b}
        cb_inj = ([(26, 4 * max(1, fuse_inj), 2048, "bf")] + _HC2_CB_INJ[1:]) if fuse_inj else []
        specs = _HC2M8_CB_BASE + cb_inj
        cbs = [ttnn.CBDescriptor(total_size=page * n, core_ranges=_HC2M8_ALLCRS, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmts[f], page_size=page)])
            for (i, n, page, f) in specs]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=_HC2M8_ALLCRS, initial_value=0) for i in range(3)]
        io = [h_t, self.nw32, self.w1_hc2, self.w2_hc2, mixed_t]
        if ib_t is not None:
            io.append(ib_t)
        if fuse_inj:
            io.extend([o_t, iv_t])
            if write_h:
                io.append(hout_t)
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))

    def call_hc2_m32(self, h, compact_inj=False, l1_out=None, out_mc=None):
        """1-program 68-core full-tile verify HC (1 <= M <= 32, e.g. B=4 x R=8):
        h [1,4,M,H] -> (mixed [1,1,M,H], injb/inj_v or None)."""
        M = h.shape[-2]
        assert self.hc2_m32 and 1 <= M <= 32 and h.dtype == ttnn.bfloat16 and h.layout == ttnn.TILE_LAYOUT, (M, h.dtype)
        alloc = lambda shp, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.allocate_tensor_on_device(
            ttnn.Shape(shp), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, mc)
        use_l1 = self.hc2_l1 if l1_out is None else l1_out
        combine = 0 if not self.combine else (2 if compact_inj else 1)
        mc_out = out_mc if out_mc is not None else (ttnn.L1_MEMORY_CONFIG if use_l1 else ttnn.DRAM_MEMORY_CONFIG)
        mixed = alloc([1, 1, M, H], mc_out)
        ib = alloc([1, 1, 32, 256]) if combine == 2 else (alloc([1, HC, M, H]) if combine == 1 else None)
        self._run_hc2_m32(h, mixed, ib_t=ib, combine=combine, fuse_inj=0, write_h=0)
        return mixed, ib

    def call_hc2_m32_inj(self, h_prev, iv_prev, o_prev, write_h=True, compact_inj=True, l1_out=None, out_mc=None, fuse_ar=False):
        """1-program 68-core fused inject + full-tile verify HC (1 <= M <= 32, optional fuse_ar for ND=2 AllGather):
        h_new = h_prev + iv_prev * o_prev, then HC(h_new)."""
        M = h_prev.shape[-2]
        assert self.hc2_m32 and 1 <= M <= 32 and o_prev.shape[-2] == M
        assert h_prev.dtype == ttnn.bfloat16 and o_prev.dtype == ttnn.bfloat16
        assert h_prev.layout == ttnn.TILE_LAYOUT and o_prev.layout == ttnn.TILE_LAYOUT
        alloc = lambda shp, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.allocate_tensor_on_device(
            ttnn.Shape(shp), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, mc)
        use_l1 = self.hc2_l1 if l1_out is None else l1_out
        combine = 0 if not self.combine else (2 if compact_inj else 1)
        mc_out = out_mc if out_mc is not None else (ttnn.L1_MEMORY_CONFIG if use_l1 else ttnn.DRAM_MEMORY_CONFIG)
        mixed = alloc([1, 1, M, H], mc_out)
        ib = alloc([1, 1, 32, 256]) if combine == 2 else (alloc([1, HC, M, H]) if combine == 1 else None)
        hout = alloc([1, HC, M, H]) if write_h else None
        if fuse_ar:
            f_inj = int(o_prev.shape[1]) if fuse_ar is True else int(fuse_ar)
            assert f_inj in (2, 4) and int(o_prev.shape[1]) == f_inj, f"fuse_ar requires [1,2|4,M,H], got {o_prev.shape}"
        else:
            f_inj = 1
        self._run_hc2_m32(h_prev, mixed, ib_t=ib, o_t=o_prev, iv_t=iv_prev, hout_t=hout,
                          combine=combine, fuse_inj=f_inj, write_h=int(write_h))
        return (mixed, ib, hout) if write_h else (mixed, ib)

    def __call__(self, h):
        """h [1, 4, M, H] -> (mixed [1, 1, M, H], injb [1, 4, M, H] or None), as flash_long.gr_rows."""
        M = h.shape[-2]
        assert M <= 32 and h.dtype == ttnn.bfloat16 and h.layout == ttnn.TILE_LAYOUT, (M, h.dtype)
        if self.hc2 and M == 1:
            return self.call_hc2(h, compact_inj=False)
        if self.hc2_m8 and 1 < M <= 8:
            return self.call_hc2_m8(h, compact_inj=False)
        if self.hc2_m32 and 1 <= M <= 32:
            return self.call_hc2_m32(h, compact_inj=False)
        assert M <= 16, f"HCFused fallback requires M <= 16 (set Q4_HCFUSE2_M32=1 for M={M})"
        L1 = ttnn.L1_MEMORY_CONFIG
        alloc = lambda shp, mc=L1: ttnn.allocate_tensor_on_device(ttnn.Shape(shp), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, mc)
        use_hck2 = self.hck2 and M == 1
        hnc = alloc([1, 1, 32, HC * H // HCK2_S]) if use_hck2 else None
        hn = self.pre(h, alloc([1, 1, M, HC * H]), hnc)
        f1 = self.hcf1 and use_hck2
        l_off = HC_LOWRANK // 32 if f1 else 0
        if self.fold:
            if use_hck2:
                mm = ttnn.matmul(hnc, self.wdf_hck2, program_config=self.c_hck2, compute_kernel_config=self.ckc_mix, memory_config=L1)
                zl = _hck2_sum(mm, alloc([1, 1, 32, HC_ZW]), self.mesh, HC_ZW // 32, silu_n=HC_LOWRANK // 32 if f1 else 0)
            else:
                zl = ttnn.matmul(hn, self.wdf, program_config=self.c_mm1f, compute_kernel_config=self.ckc_mix, memory_config=L1)
            if f1:
                z = zl
                l = zl
            else:
                z = ttnn.silu(ttnn.slice(zl, [0, 0, 0, 0], [1, 1, M, HC_LOWRANK], memory_config=L1), memory_config=L1)
                l = ttnn.slice(zl, [0, 0, 0, HC_LOWRANK], [1, 1, M, HC_ZW], memory_config=L1)
        else:
            if self.hds is not None:
                z = self.hds(hn)
            else:
                z = ttnn.matmul(hn, self.wd4, program_config=self.c_mm1, compute_kernel_config=self.ckc, memory_config=L1)
            l = ttnn.matmul(hn, self.wi, program_config=self.c_mmi, compute_kernel_config=self.ckc, memory_config=L1) if self.combine else None
        g = ttnn.matmul(z, self.wu_f1 if f1 else self.wu, program_config=self.c_mm2_f1 if f1 else self.c_mm2,
                        compute_kernel_config=self.ckc_mix, memory_config=L1)
        mixed = alloc([1, 1, M, H], ttnn.DRAM_MEMORY_CONFIG)
        injb = alloc([1, HC, M, H], ttnn.DRAM_MEMORY_CONFIG) if self.combine else None
        self.post(g, hn, l, mixed, injb, l_off)
        return mixed, injb


_INST = {}


def get(gr, mesh):
    k = id(gr)
    if k not in _INST:
        _INST[k] = HCFused(gr, mesh)
    return _INST[k]
