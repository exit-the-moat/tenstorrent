"""DFlash2 drafter (z-lab/Qwen3.8-27B-DFlash2) on a Tenstorrent mesh, replicated on every device (no CCL).

Port of z-lab/dflash `dflash/model.py` (DFlash2DraftModel + CandidateSelector), Episode 2 night 1.
The drafter's numerics only change the acceptance rate, never the output: the target verifies every token.

Layout decisions (see PLAN.md):
- weights BFP8 (env DF_DRAFT_MLP=bfp4 puts MLP gate/up in BFP4), activations bf16, rows padded to tiles by ttnn.
- context K/V ring per layer: [64, 1, S_LANE, 128] = (8 kv heads x 8 lanes) "batch rows". A verify step's
  context rows j = 0..7 go to lane j at ring row `self.row` (one row per step), invalid rows to the trash row
  S_LANE-1; the block's own K/V (8 rows) go to lanes 0..7 at row S_LANE-2 every step. The prompt fills lanes by
  position (lane = p % 8, row = p // 8). The host keeps the position of every (lane, row) and builds the
  sliding-window mask (|q - k| < 2048, bidirectional) per step. SDPA keys = the ring viewed as [1, 8, 8*S_LANE, 128]
  (a pure view: no concat per step).
- LM head: the target's vocab-sharded head; top-16 on the host, selector on the host (codebooks in host RAM).
"""
import json
import math
import os
import time

import torch
from safetensors import safe_open

import ttnn

H = int(os.environ.get("DF_H", "5120"))  # ep5 tp3: the padded target width (5376 at TP=3; drafter padded to match)
NH = 32
NKV = 8
HD = 128
NL = 5
GS = 16
GROUPS = H // GS  # ep5 tp3: was 320 (5120 / 16)
BLK = 8  # block = anchor + 7 drafts
NCTX = 8  # context rows per step (<= block)
# ep2 ccl DF_RING_POS=1: context K/V placed by position (lane p % 8, row (p // 8) % CTX_ROWS), so the ring only needs
# the 2,048-token window (+ slack): 288 rows per lane = 2,304 SDPA keys instead of 8,192 (same visible key set)
RING_POS = os.environ.get("DF_RING_POS", "0") == "1"
SHIFT_MM = os.environ.get("DF_SHIFT_MM", "0") == "1"  # ep2 ccl: row shift as one exact one-hot matmul (4 ops -> 1)
RMS_W = os.environ.get("DF_RMS_W", "0") == "1"  # ep2 ccl: weight inside rms_norm (2 ops -> 1)
CONV_BIAS = os.environ.get("DF_CONV_BIAS", "0") == "1"  # ep2 ccl: conv base added as the expansion matmul's bias
CONV_ADDCMUL = os.environ.get("DF_CONV_ADDCMUL", "0") == "1"  # ep2 ccl: x*c0 + prev*c1 as multiply + addcmul
CONV_BF8 = os.environ.get("DF_CONV_BF8", "0") == "1"  # ep2 ccl: conv kernel_projection weights BFP8 (was bf16)
# ep2 ccl DF_RMS_SH=1: the [8, 5120] RMSNorms (hidden_norm, input/post norms, final norm) on the target's width-sharded
# 32-core decode norm config instead of ttnn's one-core interleaved norm (~84 us each, 12 per step: the profile's gaps)
RMS_SH = os.environ.get("DF_RMS_SH", "0") == "1"
BF4_ALL = os.environ.get("DF_DRAFT_BF4ALL", "0") == "1"  # ep2 ccl: q / kv / o / down / fc in BFP4 too (bytes)
# ep2 ccl DF_DRAFT_TP=1 (2 cards): the drafter split across the cards instead of replicated: q / kv heads and the MLP
# columns per card (Megatron), fc output columns + one all-gather, o / down row-parallel + one all-reduce each (the
# target's QWEN36_CCL_AR all-reduce when present). Each card reads half the weight tiles (the matmuls are tile-rate bound).
TP = os.environ.get("DF_DRAFT_TP", "0") == "1"
ARGMAX_TILE = os.environ.get("DF_ARGMAX_TILE", "0") == "1"
MAX_GATHER = os.environ.get("DF_DRAFT_MAX_GATHER", "0") == "1"
# ep5 tp4 DF_DRAFT_TPN: the drafter split over N cards (default 2 = the 2-card build; 4 on 4 x p150a: 8 q / 2 kv heads per card)
TPN = int(os.environ.get("DF_DRAFT_TPN", "2")) if TP else 1
NH_L = NH // TPN
CONV_TP = TP and os.environ.get("DF_CONV_TP", "0") == "1"  # ep2 ccl: conv kernel_projection column-split + all-gather
CONV_HIFI2 = os.environ.get("DF_CONV_HIFI2", "0") == "1"  # ep2 ccl: conv kernel_projection matmul at HiFi2 (was HiFi4)
# ep2 ccl DF_STAGE_PACK=1: the per-step bf16 inputs (mask, 4 rope tables, context permutation) in ONE host->device copy
# (a [64, KLEN] blob sliced on the device inside the trace) instead of six
STAGE_PACK = os.environ.get("DF_STAGE_PACK", "0") == "1"
NKV_L = NKV // TPN
S_LANE = int(os.environ.get("DF_S_LANE", "288" if RING_POS else "1024"))  # ring rows per lane; row S_LANE-1 = trash, row S_LANE-2 = this step's block
TRASH = S_LANE - 1
BROW = S_LANE - 2
CTX_ROWS = S_LANE - 2  # ring rows usable for context (wrap modulo)
RING = 8 * S_LANE  # 8192 keys into SDPA
KLEN = RING
QPAD = 32
WINDOW = 2048
PF_ROWS = 2080  # prompt context rows processed at prefill (>= window + block + 7 lead), multiple of 32
NEG = -1e9


def _rep(mesh):
    return ttnn.ReplicateTensorToMesh(mesh) if mesh.get_num_devices() > 1 else None


def _up(t, mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mem=ttnn.DRAM_MEMORY_CONFIG):
    kw = {}
    if _rep(mesh) is not None:
        kw["mesh_mapper"] = _rep(mesh)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, memory_config=mem, **kw)


def _shard(t, mesh, dtype, dim):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=dim))


def _dev0(t):
    """Host copy of device 0's replica."""
    try:
        return dev_rows(t, t.device())[0]
    except Exception:
        return ttnn.to_torch(t)


def dev_rows(t, mesh):
    """Per-device host copies of a mesh tensor via ConcatMeshToTensor(dim 0) (no get_device_tensors: on 2 cards a
    to_torch of a get_device_tensors() shard is the suspect of the 2026-11-02 03:52 segfault in from_device)."""
    nd = mesh.get_num_devices()
    if nd == 1:
        return [ttnn.to_torch(t)]
    h = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
    return list(torch.chunk(h, nd, dim=0))


def rope_cos_sin(positions, theta=1e7, dim=HD):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    f = torch.outer(torch.as_tensor(positions, dtype=torch.float64), inv)
    emb = torch.cat([f, f], dim=-1)
    return emb.cos().float(), emb.sin().float()


# ep5 tp4d DF_RINGK=1 (default off): a layer's KV ring write (context K / V rows to the ring rows of the index
# tensor, block K / V rows to row BROW) as ONE data-movement program (kernels/ringw_reader.cpp) instead of
# reshape + pad + to_memory_config + paged_update_cache per source. Pure copies: the ring is bit-identical.
RINGK = os.environ.get("DF_RINGK", "0") == "1"
_RW = {}


def ring_write(mesh, key, srcs, rk, rv, users, idx_page=None):
    """srcs = (kc, vc, kb, vb), each bf16 TILE [1, heads, rows, HD] in DRAM; rk / rv = rings [users, 1, S_LANE, HD];
    users = [(head, row, ring user, index tensor, index word)]: row `row` of head `head` of every source goes to that
    ring user (context rows to the ring row found at `index word` of the int32 index tensor, block rows to BROW)."""
    kc = srcs[0]
    WT = HD // 32
    for t in srcs:
        mc = t.memory_config()
        assert tuple(t.shape) == tuple(kc.shape) and t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT, t.shape
        assert mc.buffer_type == ttnn.BufferType.DRAM and not t.is_sharded(), mc
    tph = -(-int(kc.shape[2]) // 32)  # tile rows per head
    blk_pages = (S_LANE // 32) * WT
    idxs = []
    for u in users:
        if not any(u[3] is t for t in idxs):
            idxs.append(u[3])
    # bytes per page of the index tensor (int32 row-major: one row; the packed upload: a 2048-byte tile)
    iw_n = int(idxs[0].shape[-1]) if idx_page is None else idx_page // 4
    assert (idx_page is not None or all(int(t.shape[-1]) == iw_n for t in idxs)) and iw_n % 16 == 0, iw_n
    io = idxs + list(srcs) + [rk, rv]
    akey = tuple(t.buffer_address() for t in io)
    hit = _RW.get(key)
    if hit is None or hit[0] != akey:
        from models.demos.blackhole.qwen36.tt.gdn.fused_decode import KDIR

        grid = mesh.compute_with_storage_grid_size()
        nu = len(users)
        ncores = min(nu, int(os.environ.get("DF_RINGK_CORES", "64")), grid.x * grid.y)
        q = -(-nu // ncores)
        cores = [ttnn.CoreCoord(k % grid.x, k // grid.x) for k in range(ncores)]
        crs = ttnn.num_cores_to_corerangeset(ncores, grid, True)
        ct = []
        for t in (kc, rk, idxs[0]):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct += [q, ncores]  # (after the accessor args, unused by the kernel: part of the program's identity)
        rt = ttnn.RuntimeArgs()
        for k, c in enumerate(cores):
            mine = users[k * q:(k + 1) * q]
            a = [t.buffer_address() for t in srcs] + [rk.buffer_address(), rv.buffer_address(), len(mine)]
            for h, row, du, it, iw in mine:
                a += [(h * tph + row // 32) * WT, row % 32, du * blk_pages, it.buffer_address(), iw]
            a += [0] * (5 * (q - len(mine)))  # a cached program keeps its runtime-arg count
            rt[c.x][c.y] = a
        kd = ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/ringw_reader.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
        kd.defines = list(kd.defines) + [("RW_WT", str(WT)), ("RW_BROW", str(BROW)), ("RW_IDX_PAGE", str(4 * iw_n)),
                                         ("RW_Q", str(q)), ("RW_NC", str(ncores))]
        cbs = [ttnn.CBDescriptor(total_size=2048, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)])]
        hit = _RW[key] = (akey, ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs))
    ttnn.generic_op(io, hit[1])


# ep5 tp4d DF_CSTAGE1=1 (default off): the single-stream drafter's step inputs as df_ms DF_BD_CSTAGE stages them for
# the batched drafter: one small tensor (rope rows + context permutation) + tokens + ring rows + two integers, the
# attention mask written on the card (kernels/dmask_reader.cpp), no host prestage. Same input values.
CSTAGE1 = os.environ.get("DF_CSTAGE1", "0") == "1"


_PERM8 = _J8 = None
_CT = {}  # timers of the single-stream card staging: name -> [calls, seconds]


def _perm_tables():
    """Lane l takes context row j = (l - p_ctx) % 8: per p_ctx % 8 the one-hot 8 x 8 block and the row order."""
    global _PERM8, _J8
    if _PERM8 is None:
        p8 = torch.zeros(8, 8, 8, dtype=torch.float32)
        j8 = torch.zeros(8, 8, dtype=torch.long)
        for m in range(8):
            for lane in range(8):
                p8[m, lane, (lane - m) % 8] = 1.0
                j8[m, lane] = (lane - m) % 8
        _PERM8, _J8 = p8, j8
    return _PERM8, _J8


# ep5 tp4d DF_DEXP=1 (default off): the dynamic conv's four one-hot group expansions (matmuls [rows, GROUPS] x
# [GROUPS, H], 40 per drafter pass) as ONE copy program per kernel projection (kernels/dexp_reader.cpp); the base
# is added by ttnn.add as before. Same values (a one-hot matmul copies): drafts bit-identical.
DEXP = os.environ.get("DF_DEXP", "0") == "1"
# ep5 tp4d DF_DRAFT_LMQ=1 (default off, more than 2 cards): the drafter's LM head over the first half of the vocabulary
# split over all the cards (see TtDrafter._lm_quarter); the same draft candidates in half the columns per card.
LMQ = os.environ.get("DF_DRAFT_LMQ", "0") == "1"
# ep5 tp4d DF_CHAIN_ND=1 (default off, more than 2 cards): the draft combine merges the candidates of ALL cards
# (df_chain.combine_dev had the two-card rule: on 4 cards no draft ever came from ids >= V / 2). Drafts only.
CHAIN_ND = os.environ.get("DF_CHAIN_ND", "0") == "1"
_DX = {}


def dexp(mesh, key, proj, rows):
    """proj: bf16 TILE [1, 1, rows, 4 GROUPS] in DRAM (the kernel projection: parts a * 2 + o). Returns the four
    expanded tensors [1, 1, rows, H] (part q: every coefficient repeated over its GS channels)."""
    mc = proj.memory_config()
    assert GROUPS % 32 == 0 and int(proj.shape[-1]) == 4 * GROUPS and proj.dtype == ttnn.bfloat16, proj.shape
    assert proj.layout == ttnn.TILE_LAYOUT and mc.buffer_type == ttnn.BufferType.DRAM and not proj.is_sharded(), mc
    outs = [ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                           ttnn.DRAM_MEMORY_CONFIG) for _ in range(4)]
    akey = (proj.buffer_address(),) + tuple(t.buffer_address() for t in outs)
    hit = _DX.get(key)
    if hit is None or hit[0] != akey:
        from models.demos.blackhole.qwen36.tt.gdn.fused_decode import KDIR

        TR, PT = -(-rows // 32), GROUPS // 32
        jobs = [(q, tr, pt) for q in range(4) for tr in range(TR) for pt in range(PT)]
        grid = mesh.compute_with_storage_grid_size()
        n = len(jobs)
        assert n <= grid.x * grid.y, n
        cores = [ttnn.CoreCoord(k % grid.x, k // grid.x) for k in range(n)]
        crs = ttnn.num_cores_to_corerangeset(n, grid, True)
        ct = []
        for t in (proj, outs[0]):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct += [rows, n]  # (unused by the kernel: part of the program's identity)
        rt = ttnn.RuntimeArgs()
        for c, (q, tr, pt) in zip(cores, jobs):
            rt[c.x][c.y] = [proj.buffer_address(), outs[q].buffer_address(), tr * 4 * PT + q * PT + pt,
                            tr * (H // 32) + 16 * pt, min(32, rows - 32 * tr)]
        kd = ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/dexp_reader.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
        kd.defines = list(kd.defines) + [("DX_ROWS", str(rows)), ("DX_NC", str(n))]
        cbs = [ttnn.CBDescriptor(total_size=17 * 2048, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=17 * 2048)])]
        hit = _DX[key] = (akey, ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs))
    ttnn.generic_op([proj] + outs, hit[1])
    return outs


def conv_coefs(mesh, key, proj, rows, base):
    """DF_DEXP: the four coefficient maps d[a][o] = expansion(part a, o) + base[a][o] from the kernel projection."""
    es = dexp(mesh, key, proj, rows)
    d = [[None, None], [None, None]]
    for a in range(2):
        for o in range(2):
            d[a][o] = ttnn.add(es[2 * a + o], base[a][o])
            ttnn.deallocate(es[2 * a + o])
    return d


# ep5 tp4d DF_DCONV=1 (default off): one application of the dynamic conv, out = x * (E(c0) + b0) + prev(x) *
# (E(c1) + b1), as ONE program (kernels/dconv_reader.cpp + dconv_compute.cpp + dconv_writer.cpp) instead of two
# expansions, two base adds, a row-shift matmul, two multiplies and an add over the whole [rows, H] tensor (at 64
# rows each of those costs 40-46 us on the card, 26 per layer). The same FPU ops per tile, packed to bf16 after
# every step: drafts bit-identical (unit test).
DCONV = os.environ.get("DF_DCONV", "0") == "1"
_DC = {}


class DConv:
    """The handle _conv_dyn returns with DF_DCONV: the kernel projection + the layer's base tiles. dc[a] is what
    _conv_apply takes; iterating it (the callers' cleanup loop over the coefficient maps) frees the projection."""

    def __init__(self, mesh, key, proj, b32, rows):
        self.mesh, self.key, self.proj, self.b32, self.rows = mesh, key, proj, b32, rows

    def __getitem__(self, a):
        return (self, a)

    def __iter__(self):
        ttnn.deallocate(self.proj)
        return iter(())

    def apply(self, x, a):
        return dconv(self.mesh, self.key + (a,), x, self.proj, a, self.b32[a], self.rows)


def dconv(mesh, key, x, proj, a, b32, rows):
    """x: bf16 TILE [1, 1, rows, H]; proj: [1, 1, rows, 4 GROUPS]; b32 = the two base tensors of part a, bf16 TILE
    [1, 1, 32, H] with the base row in every row. All DRAM interleaved. Returns the conv output [1, 1, rows, H]."""
    for t in (x, proj):
        mc = t.memory_config()
        assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT, (t.dtype, t.layout)
        assert mc.buffer_type == ttnn.BufferType.DRAM and not t.is_sharded(), mc
    assert GROUPS % 32 == 0 and int(x.shape[-1]) == H and int(proj.shape[-1]) == 4 * GROUPS, (x.shape, proj.shape)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG)
    akey = (x.buffer_address(), proj.buffer_address(), out.buffer_address())
    hit = _DC.get(key)
    if hit is None or hit[0] != akey:
        from models.demos.blackhole.qwen36.tt.gdn.fused_decode import KDIR

        WT = H // 32
        NT = -(-rows // 32) * WT
        per = int(os.environ.get("DF_DCONV_PER", "0")) or (2 if NT <= 160 else 4)  # tiles per core
        grid = mesh.compute_with_storage_grid_size()
        nc_max = min(int(os.environ.get("DF_DCONV_NC", "0")), grid.x * grid.y, NT)
        if nc_max > 0:  # uneven: the fewest cores that give the smallest tile count per core
            m = -(-NT // nc_max)
            NC = -(-NT // m)
            cnt = [NT // NC + (1 if k < NT % NC else 0) for k in range(NC)]
        else:
            assert NT % per == 0, (NT, per)
            NC = NT // per
            cnt = [per] * NC
        off = [sum(cnt[:k]) for k in range(NC)]
        assert NC <= grid.x * grid.y and sum(cnt) == NT, (NC, cnt)
        cores = [ttnn.CoreCoord(k % grid.x, k // grid.x) for k in range(NC)]
        crs = ttnn.num_cores_to_corerangeset(NC, grid, True)
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for k, c in enumerate(cores):
            rr[c.x][c.y] = [x.buffer_address(), proj.buffer_address(), b32[0].buffer_address(),
                            b32[1].buffer_address(), off[k], cnt[k]]
            rw[c.x][c.y] = [out.buffer_address(), off[k], cnt[k]]
            rc[c.x][c.y] = [cnt[k]]

        def kd(src, ct, rt, cfg):
            d = ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)
            d.defines = list(d.defines) + [("DC_A", str(a)), ("DC_PT", str(GROUPS // 32)), ("DC_WT", str(WT)),
                                           ("DC_R", str(rows)), ("DC_NC", str(NC))] + (
                [("DC_RTN", "1")] if nc_max > 0 else [])
            return d

        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False,
                                          math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in (0, 1, 24, 25):  # the multiplies' operands (x, prev, d0, d1): as ttnn's SFPU binary kernel
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        cbs = []
        for i, nt in ((0, 2), (1, 2), (2, 2), (3, 2), (4, 2), (5, 2), (6, 2), (16, 2), (24, 2), (25, 2), (26, 2), (27, 2)):
            cbs.append(ttnn.CBDescriptor(total_size=2048 * nt, core_ranges=crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=4096 if i == 6 else 2048)]))
        kernels = [kd("dconv_reader.cpp", acc(x) + [rows, NC, a], rr, ttnn.ReaderConfigDescriptor()),
                   kd("dconv_writer.cpp", acc(out) + [rows, NC, a], rw, ttnn.WriterConfigDescriptor()),
                   kd("dconv_compute.cpp", [per, rows, NC, a], rc if nc_max > 0 else [], cc)]
        hit = _DC[key] = (akey, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    ttnn.generic_op([x, proj, b32[0], b32[1], out], hit[1])
    return out


_TC = {}


def tapcat(mesh, key, srcs, dst, S):
    """kernels/tapcat_reader.cpp: 8-row groups of context taps into dst [1, 1, rows, W]. srcs = [(dst group, tensor,
    src group)]: rows 8 g_s .. 8 g_s + 7 of the tensor (a stream's taps [1, 1, 8, W] with g_s = 0, or the verify's
    taps of all its streams) -> rows 8 g_d .. of dst. Row groups not named keep their content. S = the program's
    segment capacity (len(srcs) <= S)."""
    W = int(dst.shape[-1])
    WT = W // 32
    for _g, t, _h in srcs:
        mc = t.memory_config()
        assert int(t.shape[-1]) == W and t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT, t.shape
        assert mc.buffer_type == ttnn.BufferType.DRAM and not t.is_sharded(), mc
    assert 0 < len(srcs) <= S
    akey = tuple((g, t.buffer_address(), h) for g, t, h in srcs) + (dst.buffer_address(),)
    hit = _TC.get(key)
    if hit is None or hit[0] != akey:
        from models.demos.blackhole.qwen36.tt.gdn.fused_decode import KDIR

        grid = mesh.compute_with_storage_grid_size()
        ncores = min(int(os.environ.get("DF_TAPCAT_CORES", "100")), grid.x * grid.y, WT)
        per = -(-WT // ncores)
        cores = [ttnn.CoreCoord(k % grid.x, k // grid.x) for k in range(ncores)]
        crs = ttnn.num_cores_to_corerangeset(ncores, grid, True)
        ct = []
        for t in (srcs[0][1], dst):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct += [S, ncores]  # (unused by the kernel: part of the program's identity, as its runtime-arg count)
        rt = ttnn.RuntimeArgs()
        for k, c in enumerate(cores):
            t0 = min(WT, k * per)
            tn = min(per, WT - t0)
            a = [dst.buffer_address(), len(srcs)]
            for g, t, h in srcs:
                a += [t.buffer_address(), ((8 * h) // 32) * WT, (8 * h) % 32, ((8 * g) // 32) * WT, (8 * g) % 32, t0, tn]
            a += [0] * (7 * (S - len(srcs)))  # a cached program keeps its runtime-arg count
            rt[c.x][c.y] = a
        kd = ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/tapcat_reader.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
        kd.defines = list(kd.defines) + [("TC_SEGS", str(S)), ("TC_NC", str(ncores))]
        cbs = [ttnn.CBDescriptor(total_size=4096, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=4096)])]
        hit = _TC[key] = (akey, ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs))
    seen, io = set(), []
    for _g, t, _h in srcs:
        if id(t) not in seen:
            seen.add(id(t))
            io.append(t)
    ttnn.generic_op(io + [dst], hit[1])


def mask_prog(mesh, ctl, mask, S, window, ctl_page=64, ctl_row=0, ctl_off=0):
    """kernels/dmask_reader.cpp: query rows 0..7 of the masks of S streams (mask [S, 1, QPAD, KLEN]) from the two
    integers per stream at byte ctl_off of page ctl_row of ctl (pages of ctl_page bytes)."""
    from models.demos.blackhole.qwen36.tt.gdn.fused_decode import KDIR

    KT = KLEN // 32
    grid = mesh.compute_with_storage_grid_size()
    nc = max(1, min(KT, (grid.x * grid.y) // S))
    per = -(-KT // nc)
    n = S * nc
    cores = [ttnn.CoreCoord(k % grid.x, k // grid.x) for k in range(n)]
    crs = ttnn.num_cores_to_corerangeset(n, grid, True)
    ct = []
    for t in (ctl, mask):
        ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    ct += [S, nc]  # (unused by the kernel: part of the program's identity)
    rt = ttnn.RuntimeArgs()
    for j, c in enumerate(cores):
        s, k = j // nc, j % nc
        t0 = min(KT, k * per)
        rt[c.x][c.y] = [ctl.buffer_address(), mask.buffer_address(), s, t0, min(per, KT - t0)]
    neg = int(torch.tensor([NEG], dtype=torch.float32).to(torch.bfloat16).view(torch.int16)[0]) & 0xFFFF
    kd = ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/dmask_reader.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
    kd.defines = list(kd.defines) + [
        ("DM_LT", str(S_LANE // 32)), ("DM_KT", str(KT)), ("DM_CTX_ROWS", str(CTX_ROWS)), ("DM_BROW", str(BROW)),
        ("DM_WINDOW", str(int(window))), ("DM_NEG", str(neg)), ("DM_CTL_PAGE", str(int(ctl_page))),
        ("DM_CTL_ROW", str(int(ctl_row))), ("DM_CTL_OFF", str(int(ctl_off)))]
    cbs = [ttnn.CBDescriptor(total_size=1024, core_ranges=crs, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=1024)])]
    return ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs)


_ROPE = {}


def rope_table(mesh, theta):
    """The rope row (cos | sin, 256 values) of every position, on the cards once: bf16 ROW_MAJOR
    [1, 1, positions, 256] (134 MB at 262,144 positions). Row p equals rope_cos_sin([p]) bit for bit (checked
    card-free for 4,000 random position sets)."""
    key = (id(mesh), float(theta))
    if key not in _ROPE:
        n = int(os.environ.get("DF_LEN", "65536")) + 64
        c, s = rope_cos_sin(torch.arange(n), theta)
        _ROPE[key] = (n, _up(torch.cat([c, s], dim=1).to(torch.bfloat16).reshape(1, 1, n, 2 * HD), mesh,
                             layout=ttnn.ROW_MAJOR_LAYOUT))
        ttnn.synchronize_device(mesh)
    return _ROPE[key]


class CardStage:
    """ep5 tp4d DF_BD_CSTAGE / DF_CSTAGE1: the drafter's step inputs for S streams (R = 8 S rows), put together on
    the card (kernels/dstage_reader.cpp, dmask_reader.cpp; the ring-write kernel reads its ring rows from `post`).

    After the verify's result the host computes a few integers per stream in pure Python and uploads ONE tile
    (`post`, 2 KB): ring rows, the two mask integers, p_ctx (the first position of the context rows), off (the
    block's first position - p_ctx), the tokens. Everything else is on the card: the rope rows of all positions
    (rope_table, uploaded at bring-up), from which the graph's unpack() picks the block's and the context's rows by
    position; the context permutation and the masks are computed from the integers. No host work while the verify
    runs, no upload besides the tile. (An 82 KB upload right after the wait for the verify cost 1.5-2.5 ms of cold
    host memory; tables uploaded during the verify still ran after it on the cards' queue, 0.4 ms.)"""

    def __init__(self, mesh, S, window, theta, tok=None):
        R = BLK * S
        assert R <= 64 and S <= 8
        self.mesh, self.S, self.R, self.window = mesh, S, R, int(window)
        self.npos, self.tabA = rope_table(mesh, theta)
        self.h_p = torch.zeros(32, 16, dtype=torch.int32)  # the integer tile (32 x 32 bf16 bit patterns)
        self._idx = [TRASH] * R
        self._tok = None  # [anchor, mask ids] per stream (filled at the first stage)
        self._ctl = [0] * 16
        self._off = [0] * 16
        self._pcx = [0] * 16
        rm = ttnn.ROW_MAJOR_LAYOUT
        self.post = _up(self.h_p.view(torch.bfloat16).reshape(1, 1, 32, 32), mesh)
        self.rope = [_up(torch.zeros(1, 1, R, HD, dtype=torch.bfloat16), mesh) for _ in range(4)]
        self.perm = _up(torch.zeros(1, 1, R, R, dtype=torch.bfloat16), mesh)
        # the token tensor: written by the unpack program when its page is a multiple of 64 bytes (R >= 16), else
        # (the single-stream graph, 8 tokens) the caller's tensor gets its own upload
        self.tok_dev = R % 16 == 0
        self.tok = tok if tok is not None else _up(torch.zeros(R, dtype=torch.int32), mesh, dtype=ttnn.uint32, layout=rm)
        m = torch.full((S, 1, QPAD, KLEN), NEG, dtype=torch.float32)
        m[:, :, BLK:, BROW] = 0.0  # padding queries see block row 0 (as _stage)
        self.mask = _up(m.to(torch.bfloat16), mesh)
        self._uprog = self._mprog = None

    def idx_ref(self, i, lane):
        """(index tensor, word) of the ring row of stream i's lane, for ring_write (one 2048-byte page)."""
        return self.post, BLK * i + lane

    def prep(self, pairs, theta):
        """(Nothing to prepare while the verify runs: the rope rows of every position are on the cards.)"""

    def stage(self, items, theta, taps_out=None):
        """After the verify's result. items = [(i, d, anchor, start)]: stream d = row group i. Integers only (the
        values df_drafter._stage / _parts compute); one upload. The stream's context taps: copied into its in_ctx
        (device copy), or, with taps_out, appended to it as (i, taps) for the caller."""
        M_ = 8 * CTX_ROWS
        if self._tok is None:
            self._tok = [int(items[0][1].mask_id)] * self.R
        idx, tok, ctl, offs, pcx = self._idx, self._tok, self._ctl, self._off, self._pcx
        for i, d, anchor, start in items:
            if d.pending_ctx is None:  # first step after the prompt: its context is already in the ring
                taps, n, p_ctx = d.zero_taps, 0, max(0, start - NCTX)
            else:
                taps, n, p_ctx = d.pending_ctx
            d.pending_ctx, d.pre, d.pos_stale = None, None, True
            d.cs_top = start - 1  # after this step's graph the ring holds the context positions lo .. start - 1
            if taps_out is None:
                ttnn.copy(taps, d.in_ctx)
            else:
                taps_out.append((i, taps))
            off = start - p_ctx
            assert 0 <= off <= BLK and start + BLK < self.npos, (start, p_ctx, self.npos)
            b0 = BLK * i
            for lane in range(BLK):
                j = (lane - p_ctx) % 8
                idx[b0 + lane] = ((p_ctx + j) // 8) % CTX_ROWS if j < n else TRASH
            tok[b0] = int(anchor)
            ctl[2 * i] = (start - 1) % M_
            ctl[2 * i + 1] = start - 1 - d.lo
            offs[i] = off
            pcx[i] = p_ctx
        # the integer tile: rows 0..7 = [8 ring rows | 8 tokens] of stream i, rows 8-9 the mask integers, 10-11 off,
        # 12-13 p_ctx
        flat = []
        for i in range(self.S):
            flat += idx[BLK * i:BLK * i + BLK] + tok[BLK * i:BLK * i + BLK]
        z8 = [0] * 8
        flat += ([0] * (16 * (8 - self.S)) + ctl[0:8] + z8 + ctl[8:16] + z8 + offs[0:8] + z8 + offs[8:16] + z8 +
                 pcx[0:8] + z8 + pcx[8:16] + z8)
        self.h_p[0:14] = torch.tensor(flat, dtype=torch.int32).view(14, 16)
        h2d = ttnn.copy_host_to_device_tensor
        h2d(ttnn.from_torch(self.h_p.view(torch.bfloat16).reshape(1, 1, 32, 32), dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT), self.post)
        if not self.tok_dev:
            h2d(ttnn.from_torch(torch.tensor(tok, dtype=torch.int32), dtype=ttnn.uint32,
                                layout=ttnn.ROW_MAJOR_LAYOUT), self.tok)

    def unpack(self):
        """Inside the drafter graph: rope table + integers -> rope / perm / tok tensors and the masks."""
        if self._uprog is None:
            from models.demos.blackhole.qwen36.tt.gdn.fused_decode import KDIR

            R = self.R
            jobs = []  # (mode, dst, dst page, a, b)
            for k, (mode, t) in enumerate(((3, self.rope[0]), (3, self.rope[1]), (4, self.rope[2]), (4, self.rope[3]))):
                for tr in range(-(-R // 32)):
                    for tc in range(HD // 32):  # cos: table bytes 0..255, sin: 256..511
                        jobs.append((mode, t, tr * (HD // 32) + tc, 32 * tr, 2 * ((k % 2) * HD + 32 * tc)))
            wt = -(-R // 32)
            for tr in range(-(-R // 32)):
                for tc in range(wt):
                    jobs.append((5, self.perm, tr * wt + tc, 32 * tr, 32 * tc))
            if self.tok_dev:
                jobs.append((1, self.tok, 0, 0, 0))
            grid = self.mesh.compute_with_storage_grid_size()
            n = len(jobs)
            assert n <= grid.x * grid.y, n
            cores = [ttnn.CoreCoord(k % grid.x, k // grid.x) for k in range(n)]
            crs = ttnn.num_cores_to_corerangeset(n, grid, True)
            ct = []
            for t in (self.tabA, self.post, self.tok if self.tok_dev else self.tabA):
                ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            ct += [R, n]  # (unused by the kernel: part of the program's identity)
            rt = ttnn.RuntimeArgs()
            for c, (mode, dst, page, a, b) in zip(cores, jobs):
                rt[c.x][c.y] = [self.tabA.buffer_address(), self.post.buffer_address(), mode, dst.buffer_address(),
                                page, a, b]
            kd = ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/dstage_reader.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
            kd.defines = list(kd.defines) + [("DS_TOKB", str(4 * R if self.tok_dev else 64)), ("DS_R", str(R))]
            cbs = [ttnn.CBDescriptor(total_size=4096 + 128, core_ranges=crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=4096 + 128)])]
            self._uprog = ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs)
            self._mprog = mask_prog(self.mesh, self.post, self.mask, self.S, self.window, ctl_page=2048, ctl_row=0,
                                    ctl_off=256)
        ttnn.generic_op([self.tabA, self.post] + self.rope + [self.perm] + ([self.tok] if self.tok_dev else []),
                        self._uprog)
        ttnn.generic_op([self.post, self.mask], self._mprog)


class HostSelector:
    """CandidateSelector.select for greedy decoding (temperature 0), on the host in fp32."""

    def __init__(self, ckpt):
        with safe_open(os.path.join(ckpt, "model.safetensors"), framework="pt") as f:
            self.pred = f.get_tensor("candidate_selector.predecessor_codebook").float()  # [V, 256]
            self.succ = f.get_tensor("candidate_selector.successor_codebook").float()
            self.hproj = f.get_tensor("candidate_selector.hidden_projection.weight").float()  # [256, 5120]

    def select(self, hidden, top_vals, top_ids, anchor):
        """hidden [n, 5120] (after the drafter's final norm), top_vals/top_ids [n, k]; returns n token ids."""
        hp = hidden.float() @ self.hproj.T  # [n, 256]
        pred = int(anchor)
        out = []
        for p in range(hidden.shape[0]):
            cand = top_ids[p]
            s = top_vals[p].float() + (self.succ[cand] * (self.pred[pred] * hp[p])[None, :]).sum(-1)
            pred = int(cand[int(torch.argmax(s))])
            out.append(pred)
        return out


class TtDrafter:
    def __init__(self, mesh, ckpt, target, log=print):
        self.mesh = mesh
        self.target = target  # Qwen36Model (embedding + vocab-sharded LM head)
        self.log = log
        cfg = json.load(open(os.path.join(ckpt, "config.json")))
        dc = cfg["dflash_config"]
        self.tap_ids = list(dc["target_layer_ids"])
        self.mask_id = int(dc["mask_token_id"])
        self.block = int(dc["block_size"])
        assert self.block == BLK, self.block
        assert cfg["num_hidden_layers"] == NL and cfg["hidden_size"] == H
        self.eps = float(cfg["rms_norm_eps"])
        self.theta = float(cfg["rope_parameters"]["rope_theta"])
        self.window = int(cfg["sliding_window"])
        assert not cfg.get("is_causal", True), "DFlash2 checkpoint is expected to be bidirectional"
        self.selector = HostSelector(ckpt)
        self.top_k = int(dc["selector_top_k"])
        self.hifi2 = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        self.hifi4 = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        t0 = time.time()
        self._load(ckpt)
        self.log(f"[dflash] drafter weights on device in {time.time() - t0:.1f}s")
        self.lm_w = self._lm_weight()
        self.lm_q = None
        if LMQ and self.mesh.get_num_devices() > 2 and os.environ.get("DF_DRAFT_LM_HALF", "0") != "1":
            self._lm_quarter()
        self._alloc_state()

    # ---------------------------------------------------------------- weights
    def _lm_quarter(self):
        """ep5 tp4d DF_DRAFT_LMQ: the first half of the vocabulary split over all the cards (V / (2 nd) columns per
        card), as DF_DRAFT_LM_HALF does on two cards. With the 2-card combine rule a 4-card drafter only ever drafts
        ids of cards 0 and 1, the first half: this head computes the same candidates in half the columns per card,
        and combine_dev merges all the cards (nd)."""
        w = self.target.lm_head_weight
        nd = self.mesh.get_num_devices()
        t = ttnn.to_torch(w, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=-1))
        t = t.reshape(int(w.shape[-2]), -1)[:, : self.target.vocab_size // 2]
        self.lm_q = ttnn.from_torch(t.reshape(1, 1, *t.shape).to(torch.bfloat16), dtype=w.dtype, layout=ttnn.TILE_LAYOUT,
                                    device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                    mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=-1))
        ttnn.synchronize_device(self.mesh)
        self.lm_q_shard = self.target.vocab_size // (2 * nd)
        self.log(f"[dflash] DF_DRAFT_LMQ: drafter LM head, first half of the vocab over {nd} cards, shape "
                 f"{list(self.lm_q.shape)} dtype {self.lm_q.dtype} shard {self.lm_q_shard}")

    def lm_sel(self):
        """(LM head weight, ids per card, cards the draft combine merges)."""
        if LMQ and getattr(self, "lm_q", None) is not None:
            return self.lm_q, self.lm_q_shard, self.mesh.get_num_devices()
        if CHAIN_ND and self.mesh.get_num_devices() > 2:  # all cards' vocabulary shards (the whole vocabulary)
            return self.lm_w, self.lm_shard, self.mesh.get_num_devices()
        return self.lm_w, self.lm_shard, 2

    def _lm_weight(self):
        """xfer DF_DRAFT_LM_COLS=N (default 0 = all): the drafter's LM head keeps only the first N columns of each
        card's vocab shard (ids [0, N) and [V/2, V/2 + N)); DF_DRAFT_LM_BF4=1: its own weight copy in BFP4. The drafter
        LM head is the largest single drafter program (1.3 ms of 7.4); drafts only change the acceptance, never the
        output. Default = the target's own weight (no extra copy)."""
        w = self.target.lm_head_weight
        nd = self.mesh.get_num_devices()
        self.lm_shard = self.target.vocab_size // nd  # ids of device d's LM head columns: d * lm_shard + column
        cols = int(os.environ.get("DF_DRAFT_LM_COLS", "0"))
        bf4 = os.environ.get("DF_DRAFT_LM_BF4", "0") == "1"
        if os.environ.get("DF_DRAFT_LM_HALF", "0") == "1" and (nd == 2 or os.environ.get("DF_DRAFT_LM_HALF_N", "0") == "1"):  # ep5 tp4: _N = any card count
            # xfer: the two cards split the FIRST HALF of the vocab between them (dev 0 ids [0, V/4), dev 1 [V/4, V/2)):
            # the drafter LM head is width-bound (half the columns per card: 1.32 -> ~0.7 ms), ids >= V/2 are never
            # drafted (0.6 % of prose tokens, none in code); drafts only change the acceptance. Same tiles as the
            # target's columns (a tile-aligned split, BFP4 re-packed unchanged).
            t = ttnn.to_torch(w, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=-1))
            t = t.reshape(int(w.shape[-2]), -1)[:, : self.target.vocab_size // 2]
            new = ttnn.from_torch(t.reshape(1, 1, *t.shape).to(torch.bfloat16), dtype=w.dtype, layout=ttnn.TILE_LAYOUT,
                                  device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                  mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=-1))
            ttnn.synchronize_device(self.mesh)
            self.lm_shard = self.target.vocab_size // (2 * nd)  # ep5 tp4: V/4 on 2 cards (unchanged), V/8 on 4
            self.log(f"[dflash] drafter LM head: first half of the vocab split over the cards, shape {list(new.shape)} dtype {new.dtype} shard {self.lm_shard}")
            return new
        if not cols and not bf4:
            return w
        if cols:
            assert cols % 32 == 0 and 0 < cols <= int(w.shape[-1]), cols
            w = ttnn.slice(w, (0, 0), (int(w.shape[-2]), cols), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if bf4:
            w = ttnn.typecast(w, ttnn.bfloat4_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.synchronize_device(self.mesh)
        self.log(f"[dflash] drafter LM head weight: shape {list(w.shape)} dtype {w.dtype} (DF_DRAFT_LM_COLS={cols} BF4={bf4})")
        return w

    def _load(self, ckpt):
        wdt = ttnn.bfloat4_b if BF4_ALL else ttnn.bfloat8_b
        mlp_dt = ttnn.bfloat4_b if os.environ.get("DF_DRAFT_MLP", "bfp8") == "bfp4" else ttnn.bfloat8_b
        m = self.mesh
        f = safe_open(os.path.join(ckpt, "model.safetensors"), framework="pt")
        g = f.get_tensor

        def lin(name, dtype=wdt, shard=None):  # HF [out, in] -> ttnn [in, out]; shard = mesh dim under DF_DRAFT_TP
            t = g(name).T.contiguous()
            return _shard(t, m, dtype, shard) if (TP and shard is not None) else _up(t, m, dtype=dtype)

        if TP:
            assert m.get_num_devices() == TPN, f"DF_DRAFT_TP needs DF_DRAFT_TPN={TPN} devices"

        def vec(name, shape=None):
            t = g(name).to(torch.bfloat16)
            return _up(t.reshape(shape or (1, 1, 1, t.numel())), m)

        self.fc = lin("fc.weight", shard=-1)  # [25600, 5120] (TP: output columns per card)
        self.hidden_norm = vec("hidden_norm.weight")
        self.norm = vec("norm.weight")
        E = torch.zeros(GROUPS, H, dtype=torch.bfloat16)
        for gi in range(GROUPS):
            E[gi, gi * GS : (gi + 1) * GS] = 1
        self.E = _up(E, m)  # one-hot group expansion, exact under fp32 accumulation
        self.layers = []
        for i in range(NL):
            p = f"layers.{i}."
            L = {}
            L["in_norm"] = vec(p + "input_layernorm.weight")
            L["post_norm"] = vec(p + "post_attention_layernorm.weight")
            L["q"] = lin(p + "self_attn.q_proj.weight", shard=-1)  # TP: q heads 0-15 | 16-31
            kv = torch.cat([g(p + "self_attn.k_proj.weight"), g(p + "self_attn.v_proj.weight")], dim=0)
            if TP:  # per card [k heads | v heads] of its NKV_L kv heads (GQA: q heads 16c..16c+15 use kv 4c..4c+3)
                kT = kv[: NKV * HD].T.reshape(H, NKV, HD)
                vT = kv[NKV * HD :].T.reshape(H, NKV, HD)
                parts = [torch.cat([kT[:, c * NKV_L : (c + 1) * NKV_L].reshape(H, -1), vT[:, c * NKV_L : (c + 1) * NKV_L].reshape(H, -1)], dim=-1) for c in range(TPN)]
                L["kv"] = _shard(torch.cat(parts, dim=-1).contiguous(), m, wdt, -1)
            else:
                L["kv"] = _up(kv.T.contiguous(), m, dtype=wdt)  # [5120, 2048] = [k | v]
            L["o"] = lin(p + "self_attn.o_proj.weight", shard=-2)  # TP: rows of the card's heads
            L["q_norm"] = vec(p + "self_attn.q_norm.weight")
            L["k_norm"] = vec(p + "self_attn.k_norm.weight")
            L["gate"] = lin(p + "mlp.gate_proj.weight", mlp_dt, shard=-1)
            L["up"] = lin(p + "mlp.up_proj.weight", mlp_dt, shard=-1)
            L["down"] = lin(p + "mlp.down_proj.weight", shard=-2)
            for c in ("attention_conv", "mlp_conv"):
                base = g(p + c + ".base_kernel").to(torch.bfloat16)  # [2 (prepare/finish), 2 (offset), 5120]
                L[c + ".base"] = [[_up(base[a, o].reshape(1, 1, 1, H), m) for o in range(2)] for a in range(2)]
                if DCONV:  # ep5 tp4d: the base row in all 32 rows of a tile row (kernels/dconv_*)
                    L[c + ".base32"] = [[_up(base[a, o].reshape(1, 1, 1, H).expand(1, 1, 32, H).contiguous(), m)
                                         for o in range(2)] for a in range(2)]
                L[c + ".proj"] = lin(p + c + ".kernel_projection.weight", ttnn.bfloat8_b if CONV_BF8 else ttnn.bfloat16,
                                     shard=-1 if CONV_TP else None)  # [5120, 1280]
            self.layers.append(L)

    def _alloc_state(self):
        m = self.mesh
        z = torch.zeros(NKV_L * 8, 1, S_LANE, HD, dtype=torch.bfloat16)
        self.ring_k = [_up(z, m) for _ in range(NL)]
        self.ring_v = [_up(z, m) for _ in range(NL)]
        self.zrow = _up(torch.zeros(1, 1, 1, H, dtype=torch.bfloat16), m, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.zero_taps = _up(torch.zeros(1, 1, NCTX, len(self.tap_ids) * H, dtype=torch.bfloat16), m)
        self._alloc_inputs()
        self.kv_upd_cfg = ttnn.create_sharded_memory_config(
            shape=(ttnn.TILE_SIZE, HD),
            core_grid=ttnn.CoreGrid(x=8, y=NKV_L),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        grid = m.compute_with_storage_grid_size()
        self.sdpa_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            q_chunk_size=32,
            k_chunk_size=int(os.environ.get("DF_DRAFT_KCHUNK", "256")),
            exp_approx_mode=False,
        )
        self.reset()

    def reset(self):
        """New request: forget the ring (host bookkeeping only; stale rows are masked)."""
        self.pos = torch.full((8, S_LANE), -1, dtype=torch.long)  # position held by (lane, row)
        self.row = 0  # next ring row for per-step context
        self.pending_ctx = None  # device taps [1,1,8,25600] + n valid + positions, consumed by the next step

    # ---------------------------------------------------------------- small ops
    def _rms(self, x, w):
        if RMS_SH and x.shape[-1] == H and x.shape[-2] <= 32:
            # r64g: the framework's DECODE attn norm config is sized from max_batch_size, so on the 64-row
            # multi-stream model it is two tile rows tall and interleaved_to_sharded refuses it ("Shard height 64
            # must match physical height 32"). The drafter is always <= 32 rows: take the width-correct config
            # (decode_norm_cfg at one tile row is the framework's own config, byte-identical to the 32-row build).
            _rows = int(x.shape[-2])
            _ncs = self.__dict__.setdefault("_rms_ncs", {})
            nc = _ncs.get(_rows)
            if nc is None:
                nc = _ncs[_rows] = self.target.args.decode_norm_cfg(_rows, "attn")
            xs = ttnn.to_memory_config(x, nc["sharded_output_config"])
            y = ttnn.rms_norm(
                xs,
                epsilon=self.eps,
                program_config=nc["sharded_program_config"],
                memory_config=nc["sharded_output_config"],
                compute_kernel_config=self.hifi4,
            )
            ttnn.deallocate(xs)
            yi = ttnn.sharded_to_interleaved(y, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(y)
            out = ttnn.multiply(yi, w)
            ttnn.deallocate(yi)
            return out
        if RMS_W:
            return ttnn.rms_norm(x, epsilon=self.eps, weight=w, compute_kernel_config=self.hifi4)
        return ttnn.multiply(ttnn.rms_norm(x, epsilon=self.eps, compute_kernel_config=self.hifi4), w)

    def _pc1d(self, x, w, act=None, key=None):
        """ep2 t3b DF_DRAFT_1D=<cores>[,name=cores..]: explicit 1D mcast decode program config for a drafter matmul
        (interleaved weight, M = 1 tile); None = ttnn's own choice."""
        spec = os.environ.get("DF_DRAFT_1D", "")
        M = int(x.padded_shape[-2])
        if M > ttnn.TILE_SIZE:
            # ep5 tp4d DF_DRAFT_1D64=<cores>[,name=cores..] (default off): the same explicit 1D mcast config for the
            # batched drafter's 2-tile-row matmuls (6-8 streams x 8 rows); ttnn's own choice is ~2x slower there
            spec = os.environ.get("DF_DRAFT_1D64", "") if M <= 2 * ttnn.TILE_SIZE else ""
        if not spec or x.is_sharded():
            return None
        parts = spec.split(",")
        nc = int(parts[0]) if parts[0].isdigit() else 0
        for kv in parts:
            if "=" in kv and key is not None and kv.split("=")[0] == key:
                nc = int(kv.split("=")[1])
        if nc <= 0:
            return None
        K, N = int(w.shape[-2]), int(w.shape[-1])
        ck = (K, N, nc, act, M)
        pcs = self.__dict__.setdefault("_pcs", {})
        if ck not in pcs:
            from models.demos.blackhole.qwen36.tt import tp_common as tpc

            gw = self.mesh.compute_with_storage_grid_size().x
            pcs[ck] = tpc.create_matmul_1d_decode_progcfg(max(M, ttnn.TILE_SIZE), K, N, num_cores=nc, grid_w=gw,
                                                         **({"fused_activation": act} if act is not None else {}))
        return pcs[ck]

    def _lin(self, x, w, key=None):
        pc = self._pc1d(x, w, key=key)
        if pc is not None:
            return ttnn.linear(x, w, compute_kernel_config=self.hifi2, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               program_config=pc)
        return ttnn.linear(x, w, compute_kernel_config=self.hifi2, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _shift(self, x):
        """Rows t -> t+1 (row 0 = 0) along dim 2 of [1,1,8,H]."""
        if SHIFT_MM:
            return ttnn.matmul(self.shift_m, x, compute_kernel_config=self.hifi4)
        rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        body = ttnn.slice(rm, (0, 0, 0, 0), (1, 1, BLK - 1, H))
        cat = ttnn.concat([self.zrow, body], dim=2)
        out = ttnn.to_layout(cat, ttnn.TILE_LAYOUT)
        for t in (rm, body, cat):
            ttnn.deallocate(t)
        return out

    def _conv_dyn(self, L, c, x):
        """kernel_projection(x) -> 4 expanded [1,1,8,H] coefficient maps: d[a][o]."""
        _pc = self._pc1d(x, L[c + ".proj"], key="conv")
        proj = ttnn.linear(x, L[c + ".proj"], compute_kernel_config=self.hifi2 if CONV_HIFI2 else self.hifi4,
                           **({"program_config": _pc} if _pc is not None else {}))  # [1,1,8,1280]
        if CONV_TP:
            proj = self._gather(proj)
        if DCONV and GROUPS % 32 == 0 and (c + ".base32") in L:  # ep5 tp4d: the whole application as one program
            return DConv(self.mesh, ("d", id(self), id(L), c), proj, L[c + ".base32"], BLK)
        if DEXP and GROUPS % 32 == 0:  # ep5 tp4d: the four expansions as one copy program
            d = conv_coefs(self.mesh, ("d", id(self), id(L), c), proj, BLK, L[c + ".base"])
            ttnn.deallocate(proj)
            return d
        d = [[None, None], [None, None]]
        for a in range(2):
            for o in range(2):
                lo = a * 2 * GROUPS + o * GROUPS  # ep5 tp3: was a * 640 + o * 320
                part = ttnn.slice(proj, (0, 0, 0, lo), (1, 1, BLK, lo + GROUPS))
                if CONV_BIAS:
                    d[a][o] = ttnn.linear(part, self.E, bias=L[c + ".base"][a][o], compute_kernel_config=self.hifi4)
                    ttnn.deallocate(part)
                    continue
                e = ttnn.matmul(part, self.E, compute_kernel_config=self.hifi4)
                d[a][o] = ttnn.add(e, L[c + ".base"][a][o])
                ttnn.deallocate(part)
                ttnn.deallocate(e)
        ttnn.deallocate(proj)
        return d

    def _conv_apply(self, x, coef):
        if isinstance(coef, tuple) and isinstance(coef[0], DConv):
            return coef[0].apply(x, coef[1])
        prev = self._shift(x)
        if CONV_ADDCMUL:
            xm = ttnn.multiply(x, coef[0])
            out = ttnn.addcmul(xm, prev, coef[1], value=1.0)
            ttnn.deallocate(xm)
            ttnn.deallocate(prev)
            return out
        out = ttnn.add(ttnn.multiply(x, coef[0]), ttnn.multiply(prev, coef[1]))
        ttnn.deallocate(prev)
        return out

    def _heads(self, x, n_rows, n_heads):
        """[1,1,n,heads*128] -> [1,heads,n,128]."""
        r = ttnn.reshape(x, (1, n_rows, n_heads, HD))
        return ttnn.transpose(r, 1, 2)

    def _rope(self, x, cos, sin):
        return ttnn.experimental.rotary_embedding_hf(x, cos, sin, is_decode_mode=False)

    # ---------------------------------------------------------------- context
    def _gather(self, x):
        """DF_DRAFT_TP: column-parallel output [1,1,n,N/2] per card -> [1,1,n,N] on both."""
        from models.tt_transformers.tt.ccl import tt_all_gather

        return tt_all_gather(x, self.mesh, self.target.tt_ccl, cluster_axis=None, dim=3, topology=ttnn.Topology.Linear)

    def _allreduce(self, x):
        """DF_DRAFT_TP: row-parallel partial [1,1,8,5120] -> the sum on both cards (DRAM interleaved)."""
        ar = getattr(self.target, "_ccl_ar", None)
        if ar is not None:  # the target's one-shot all_reduce_async (QWEN36_CCL_AR; never runs concurrently with it)
            y = ar(x, "draft")
            out = ttnn.sharded_to_interleaved(y, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(y)
            return out
        ccl = self.target.tt_ccl
        shape = list(x.shape)
        g = ttnn.experimental.all_gather_async(
            x, persistent_output_buffer=None, dim=1, multi_device_global_semaphore=ccl.get_and_cycle_ag_semaphore_handles(),
            num_links=ccl.get_num_links(1), topology=ttnn.Topology.Linear, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            barrier_semaphore=ccl.get_and_cycle_barrier_semaphore_handle(), chunks_per_sync=10, num_workers_per_link=2,
            num_buffers_per_channel=2)
        ttnn.deallocate(x)
        B, N = shape[-2], shape[-1]
        g0 = ttnn.slice(g, [0, 0, 0, 0], [1, 1, B, N])
        g1 = ttnn.slice(g, [0, 1, 0, 0], [1, 2, B, N])
        ttnn.deallocate(g)
        out = ttnn.add(g0, g1)
        ttnn.deallocate(g0)
        ttnn.deallocate(g1)
        return out

    def ctx_hidden(self, taps):
        """taps: device [1,1,n,25600] replicated -> hidden_norm(fc(taps)) [1,1,n,5120]."""
        h = self._lin(taps, self.fc, key="fc")
        if TP:
            h = self._gather(h)
        out = self._rms(h, self.hidden_norm)
        ttnn.deallocate(h)
        return out

    def _ctx_kv(self, L, ctx_h, n, cos, sin):
        kv = self._lin(ctx_h, L["kv"], key="kv")  # [1,1,n,2048]
        k = ttnn.slice(kv, (0, 0, 0, 0), (1, 1, n, NKV_L * HD))
        v = ttnn.slice(kv, (0, 0, 0, NKV_L * HD), (1, 1, n, 2 * NKV_L * HD))
        ttnn.deallocate(kv)
        kh = self._heads(k, n, NKV_L)
        k = self._rms(kh, L["k_norm"])
        k = self._rope(k, cos, sin)
        vh = self._heads(v, n, NKV_L)
        return k, vh  # [1,8,n,128] each

    def prefill_context(self, taps_host, positions):
        """Prompt context: taps_host [n, 25600] (host bf16) for consecutive positions[0..n), n <= PF_ROWS.

        Fills every layer's ring by position (lane = p % 8). Called once per request after the prompt."""
        _tc = time.perf_counter()
        self.reset()
        prebuilt = isinstance(taps_host, tuple)  # ("full", [PF_ROWS, 25600] buffer, n): df_server DF_TAPS_FULL
        on_dev = prebuilt and taps_host[0] == "dev"  # ("dev", [1, 1, PF_ROWS, 25600] device tensor, n): DF_TAPS_DEV
        n = taps_host[2] if prebuilt else taps_host.shape[0]
        assert n <= PF_ROWS and n == len(positions)
        p0 = int(positions[0]) - int(positions[0]) % 8  # align the first row to lane 0
        lead = int(positions[0]) - p0
        rows = PF_ROWS
        if prebuilt:
            full = taps_host[1]
        else:
            full = torch.zeros(rows, taps_host.shape[1], dtype=torch.bfloat16)
            full[lead : lead + n] = taps_host
        pos = torch.arange(p0, p0 + rows)
        _t0 = time.perf_counter()
        taps = full if on_dev else _up(full.reshape(1, 1, rows, -1), self.mesh)
        ttnn.synchronize_device(self.mesh) if os.environ.get("DF_CTX_TIMING") == "1" else None
        _t1 = time.perf_counter()
        ctx_h = self.ctx_hidden(taps)
        ttnn.deallocate(taps)
        ttnn.synchronize_device(self.mesh) if os.environ.get("DF_CTX_TIMING") == "1" else None
        _t2 = time.perf_counter()
        c, s = rope_cos_sin(pos, self.theta)
        cos = _up(c.to(torch.bfloat16).reshape(1, 1, rows, HD), self.mesh)
        sin = _up(s.to(torch.bfloat16).reshape(1, 1, rows, HD), self.mesh)
        nr = rows // 8  # ring rows used (260 < CTX_ROWS)
        assert nr <= CTX_ROWS
        rowidx = (torch.arange(nr) + p0 // 8) % CTX_ROWS if RING_POS else torch.arange(nr)
        ctx_dev = os.environ.get("DF_CTX_DEV", "0") == "1"
        if ctx_dev:
            # ep2 t3b DF_CTX_DEV=1: the ring rows built on the card (no host round trip per layer): ring row
            # (h * 8 + lane, rowidx[r]) = source row h * rows + r * 8 + lane of the [NKV_L * rows, 128] row-major view of
            # the context K / V, every other ring row = the zero row appended at index NKV_L * rows. One exact row gather
            # (ttnn.embedding) per tensor, fixed shapes (the indices are data).
            zr = NKV_L * rows
            idx = torch.full((NKV_L, 8, S_LANE), zr, dtype=torch.int64)
            r = torch.arange(nr)
            for h in range(NKV_L):
                for lane in range(8):
                    idx[h, lane, rowidx] = h * rows + r * 8 + lane
            self._h2d_ctx_idx(idx.reshape(1, -1))
        for li, L in enumerate(self.layers):
            k, v = self._ctx_kv(L, ctx_h, rows, cos, sin)
            for src, ring in ((k, self.ring_k[li]), (v, self.ring_v[li])):
                if ctx_dev:
                    w = ttnn.to_layout(src, ttnn.ROW_MAJOR_LAYOUT)
                    w = ttnn.reshape(w, (NKV_L * rows, HD))
                    wz = ttnn.concat([w, self.ctx_zrow], dim=0)
                    ttnn.deallocate(w)
                    g = ttnn.embedding(self.ctx_idx, wz, layout=ttnn.TILE_LAYOUT)
                    ttnn.deallocate(wz)
                    g = ttnn.reshape(g, (NKV_L * 8, 1, S_LANE, HD))
                    ttnn.copy(g, ring)
                    ttnn.deallocate(g)
                    ttnn.deallocate(src)
                    continue
                bufs = []
                for hd in (dev_rows(src, self.mesh) if TP else [_dev0(src)]):
                    hst = hd.to(torch.bfloat16).reshape(NKV_L, nr, 8, HD)  # [h, r, lane, d]
                    lanes = hst.permute(0, 2, 1, 3).contiguous()  # [h, lane, r, d]
                    buf = torch.zeros(NKV_L, 8, S_LANE, HD, dtype=torch.bfloat16)
                    buf[:, :, rowidx] = lanes
                    bufs.append(buf.reshape(NKV_L * 8, 1, S_LANE, HD))
                if TP:
                    t = _shard(torch.cat(bufs, dim=0), self.mesh, ttnn.bfloat16, 0)
                else:
                    t = _up(bufs[0], self.mesh)
                ttnn.copy(t, ring)
                ttnn.deallocate(t)
                ttnn.deallocate(src)
        for t in (ctx_h, cos, sin):
            ttnn.deallocate(t)
        _t3 = time.perf_counter()
        self.ctx_timing = (round(1e3 * (_t1 - _t0), 1), round(1e3 * (_t2 - _t1), 1), round(1e3 * (_t3 - _t2), 1),
                           round(1e3 * (_t0 - _tc), 1))
        valid = torch.zeros(rows, dtype=torch.bool)
        valid[lead : lead + n] = True
        pv = torch.where(valid, pos, torch.full_like(pos, -1))
        self.pos[:, rowidx] = pv.reshape(nr, 8).T
        self.row = nr
        self.ring_own = True  # ep5 tp4d DF_BD_RING (df_ms.RingShare): this stream's own rings are the current copy
        self.lo = int(positions[0])  # ep5 tp4d: the first context position of this request (closed-form mask)
        self.pos_stale = False

    def rebuild_pos(self):
        """ep5 tp4d DF_BD_CSTAGE: self.pos after steps that were staged on the card (no host bookkeeping). With
        DF_RING_POS the ring holds the context positions lo .. top (top = cs_top, the last card-staged step's
        start - 1), position p in lane p % 8, ring row (p // 8) % CTX_ROWS: slot (lane, row) holds the latest p <= top
        with p = row * 8 + lane modulo 8 * CTX_ROWS, or nothing when that p is below lo."""
        assert RING_POS
        top = int(self.cs_top)
        c = torch.arange(CTX_ROWS)[None, :] * 8 + torch.arange(8)[:, None]
        p = top - ((top - c) % (8 * CTX_ROWS))
        pos = torch.full((8, S_LANE), -1, dtype=torch.long)
        pos[:, :CTX_ROWS] = torch.where(p >= self.lo, p, torch.full_like(p, -1))
        self.pos = pos
        self.pos_stale = False

    def _h2d_ctx_idx(self, idx):
        """DF_CTX_DEV: the persistent gather indices [1, NKV_L * 8 * S_LANE] (uint32) and the zero row (once)."""
        h = ttnn.from_torch(idx.to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        if getattr(self, "ctx_idx", None) is None:
            self.ctx_idx = _up(idx.to(torch.int32), self.mesh, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            self.ctx_zrow = _up(torch.zeros(1, HD, dtype=torch.bfloat16), self.mesh, layout=ttnn.ROW_MAJOR_LAYOUT)
        else:
            ttnn.copy_host_to_device_tensor(h, self.ctx_idx)

    def set_step_context(self, taps_dev, n, first_pos):
        """Context of the next step: device taps [1,1,8,25600] (rows 0..n-1 valid), positions first_pos..+n."""
        self.pending_ctx = (taps_dev, int(n), int(first_pos))

    # ---------------------------------------------------------------- one draft step
    def _alloc_inputs(self):
        """Persistent device inputs of a draft step (allocated before any trace; refreshed by copies)."""
        m = self.mesh
        self.in_ctx = _up(torch.zeros(1, 1, NCTX, len(self.tap_ids) * H, dtype=torch.bfloat16), m)
        self.in_tok = _up(torch.zeros(BLK, dtype=torch.int32), m, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.in_idx = _up(torch.zeros(NKV_L * 8, dtype=torch.int32), m, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.blk_idx = _up(torch.full((NKV_L * 8,), BROW, dtype=torch.int32), m, dtype=ttnn.int32,
                           layout=ttnn.ROW_MAJOR_LAYOUT)
        self.in_mask = _up(torch.zeros(1, 1, QPAD, KLEN, dtype=torch.bfloat16), m)
        self.in_rope = [_up(torch.zeros(1, 1, BLK, HD, dtype=torch.bfloat16), m) for _ in range(4)]  # cb sb cc sc
        # DF_RING_POS: context row j -> lane (p_ctx + j) % 8 as a one-hot permutation (exact matmul on the context hidden)
        self.in_perm = _up(torch.eye(NCTX, dtype=torch.bfloat16).reshape(1, 1, NCTX, NCTX), m)
        self.in_blob = _up(torch.zeros(1, 1, 2 * QPAD, KLEN, dtype=torch.bfloat16), m) if STAGE_PACK else None
        # ep5 tp4d DF_CSTAGE1: the card-staged inputs of the single-stream graph + their host images
        self.cs1 = CSTAGE1 and RING_POS and STAGE_PACK
        if self.cs1:
            assert RINGK, "DF_CSTAGE1 needs DF_RINGK=1 (the ring rows are read from the packed upload)"
            self.cs = CardStage(m, 1, getattr(self, "window", WINDOW), self.theta, tok=self.in_tok)
        # t3c DF_PREUP=1: device buffers for the 8 prestaged (idx, blob) variants (DF_PRESTAGE), uploaded while the verify
        # runs; after the read back the chosen one is a device copy
        self.preup = os.environ.get("DF_PREUP", "0") == "1" and STAGE_PACK
        if self.preup:
            self.pre_idx = [_up(torch.zeros(NKV_L * 8, dtype=torch.int32), m, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
                            for _ in range(BLK)]
            self.pre_blob = [_up(torch.zeros(1, 1, 2 * QPAD, KLEN, dtype=torch.bfloat16), m) for _ in range(BLK)]
        sh = torch.zeros(BLK, BLK, dtype=torch.bfloat16)
        for t in range(1, BLK):
            sh[t, t - 1] = 1
        self.shift_m = _up(sh.reshape(1, 1, BLK, BLK), m)  # DF_SHIFT_MM: prev = S @ x
        self.trace_id = None
        self.outs = None
        self.topk_dev = os.environ.get("DF_DRAFT_TOPK", "device") == "device"
        self.greedy = os.environ.get("DF_DRAFT_GREEDY", "1") == "1"  # argmax drafts (v2): faster than top-k + selector

    @staticmethod
    def _h2d(t, dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, dtype=dtype, layout=layout), dev)

    def _stage(self, anchor, start):
        """Host bookkeeping for one step + copies into the persistent inputs."""
        if getattr(self, "pos_stale", False):
            self.rebuild_pos()
        if self.pending_ctx is None:  # first step after the prompt: its context is already in the ring
            taps, n, p_ctx = self.zero_taps, 0, max(0, start - NCTX)
        else:
            taps, n, p_ctx = self.pending_ctx
        self.pending_ctx = None
        ttnn.copy(taps, self.in_ctx)
        # ring bookkeeping: this step's context rows go to lane j, ring row `wr`; the block to row BROW
        idx = torch.full((NKV_L * 8,), TRASH, dtype=torch.int32)
        if RING_POS:
            # lane l takes the context row j with (p_ctx + j) % 8 == l, at ring row (p // 8) % CTX_ROWS
            perm = torch.zeros(NCTX, NCTX, dtype=torch.bfloat16)
            cpos = []
            for lane in range(NCTX):
                j = (lane - p_ctx) % 8
                pp = p_ctx + j
                perm[lane, j] = 1
                cpos.append(pp)
                if j < n:
                    r = (pp // 8) % CTX_ROWS
                    self.pos[lane, r] = pp
                    idx[torch.arange(NKV_L) * 8 + lane] = r
            if not STAGE_PACK:
                self._h2d(perm.reshape(1, 1, NCTX, NCTX), self.in_perm)
        else:
            perm = torch.eye(NCTX, dtype=torch.bfloat16)
            wr = self.row % CTX_ROWS
            self.row += 1
            self.pos[:, wr] = -1
            for j in range(n):
                self.pos[j, wr] = p_ctx + j
                idx[torch.arange(NKV_L) * 8 + j] = wr
            cpos = list(range(p_ctx, p_ctx + NCTX))
        self.pos[:, BROW] = torch.arange(start, start + BLK)
        self._h2d(idx, self.in_idx, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        # mask: slots visible if within the window of each query (block slots always are)
        qpos = torch.arange(start, start + BLK)
        kpos = self.pos.reshape(-1)  # lane-major = SDPA key order
        vis = (kpos[None, :] >= 0) & ((qpos[:, None] - kpos[None, :]).abs() < self.window)
        mask = torch.full((QPAD, KLEN), NEG, dtype=torch.float32)
        mask[:BLK][vis] = 0.0
        mask[BLK:, BROW] = 0.0  # padding queries see block row 0 (no all-masked rows)
        cb, sb = rope_cos_sin(qpos, self.theta)
        cc, sc = rope_cos_sin(torch.tensor(cpos), self.theta)
        if STAGE_PACK:
            blob = torch.zeros(2 * QPAD, KLEN, dtype=torch.float32)
            blob[:QPAD] = mask
            for i, t in enumerate((cb, sb, cc, sc)):
                blob[QPAD : QPAD + BLK, i * HD : (i + 1) * HD] = t
            blob[QPAD : QPAD + NCTX, 4 * HD : 4 * HD + NCTX] = perm.float()
            self._h2d(blob.to(torch.bfloat16).reshape(1, 1, 2 * QPAD, KLEN), self.in_blob)
        else:
            self._h2d(mask.to(torch.bfloat16).reshape(1, 1, QPAD, KLEN), self.in_mask)
            for t, dev in zip((cb, sb, cc, sc), self.in_rope):
                self._h2d(t.to(torch.bfloat16).reshape(1, 1, BLK, HD), dev)
        self._h2d(torch.tensor([int(anchor)] + [self.mask_id] * (BLK - 1), dtype=torch.int32), self.in_tok,
                  ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

    # ---------------------------------------------------------------- t3b DF_PRESTAGE: host staging during the verify
    def _parts(self, start, n, p_ctx, pos):
        """The host inputs of a draft step at `start` whose context rows are n rows from p_ctx (RING_POS +
        STAGE_PACK only); updates `pos` (a copy of self.pos) like _stage. Returns host ttnn tensors (idx, blob)."""
        idx = torch.full((NKV_L * 8,), TRASH, dtype=torch.int32)
        perm = torch.zeros(NCTX, NCTX, dtype=torch.bfloat16)
        cpos = []
        for lane in range(NCTX):
            j = (lane - p_ctx) % 8
            pp = p_ctx + j
            perm[lane, j] = 1
            cpos.append(pp)
            if j < n:
                r = (pp // 8) % CTX_ROWS
                pos[lane, r] = pp
                idx[torch.arange(NKV_L) * 8 + lane] = r
        pos[:, BROW] = torch.arange(start, start + BLK)
        qpos = torch.arange(start, start + BLK)
        kpos = pos.reshape(-1)
        vis = (kpos[None, :] >= 0) & ((qpos[:, None] - kpos[None, :]).abs() < self.window)
        mask = torch.full((QPAD, KLEN), NEG, dtype=torch.float32)
        mask[:BLK][vis] = 0.0
        mask[BLK:, BROW] = 0.0
        cb, sb = rope_cos_sin(qpos, self.theta)
        cc, sc = rope_cos_sin(torch.tensor(cpos), self.theta)
        blob = torch.zeros(2 * QPAD, KLEN, dtype=torch.float32)
        blob[:QPAD] = mask
        for i, t in enumerate((cb, sb, cc, sc)):
            blob[QPAD : QPAD + BLK, i * HD : (i + 1) * HD] = t
        blob[QPAD : QPAD + NCTX, 4 * HD : 4 * HD + NCTX] = perm.float()
        return (ttnn.from_torch(idx, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
                ttnn.from_torch(blob.to(torch.bfloat16).reshape(1, 1, 2 * QPAD, KLEN), dtype=ttnn.bfloat16,
                                layout=ttnn.TILE_LAYOUT))

    def prepare_all(self, start, taps):
        """While the verify of the block at `start` runs: the next step's host inputs for every accepted count a
        (next start = start + a + 1, context = the verify taps, a + 1 rows from start)."""
        if not (RING_POS and STAGE_PACK):
            return
        self.pre = {}
        for a in range(BLK):
            pos = self.pos.clone()
            self.pre[a] = (taps, pos, self._parts(start + a + 1, a + 1, start, pos))
            if getattr(self, "preup", False):
                ttnn.copy_host_to_device_tensor(self.pre[a][2][0], self.pre_idx[a])
                ttnn.copy_host_to_device_tensor(self.pre[a][2][1], self.pre_blob[a])

    def draft_async_pre(self, a, anchor):
        """DF_PRESTAGE: the next draft with the inputs prepared for accepted slot a (only device copies left)."""
        taps, pos, (idx_h, blob_h) = self.pre.pop(a)
        self.pre = None
        self.pending_ctx = None
        self.pos = pos
        ttnn.copy(taps, self.in_ctx)
        if getattr(self, "preup", False):
            ttnn.copy(self.pre_idx[a], self.in_idx)
            ttnn.copy(self.pre_blob[a], self.in_blob)
        else:
            ttnn.copy_host_to_device_tensor(idx_h, self.in_idx)
            ttnn.copy_host_to_device_tensor(blob_h, self.in_blob)
        self._h2d(torch.tensor([int(anchor)] + [self.mask_id] * (BLK - 1), dtype=torch.int32), self.in_tok,
                  ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.execute_trace(self.mesh, self.trace_id, cq_id=0, blocking=False)

    def _graph(self):
        """The device part of a draft step: persistent inputs -> (final hidden, top-k values/ids or RM logits)."""
        cos_b, sin_b, cos_c, sin_c = self.in_rope
        mask_t, perm_t = self.in_mask, self.in_perm
        cs1 = getattr(self, "cs1", False)
        if cs1:  # DF_CSTAGE1: rope rows, permutation and mask written on the card from the packed upload
            self.cs.window = int(self.window)
            self.cs.unpack()
            mask_t, perm_t = self.cs.mask, self.cs.perm
            cos_b, sin_b, cos_c, sin_c = self.cs.rope
        elif STAGE_PACK:
            b = self.in_blob
            mask_t = ttnn.slice(b, (0, 0, 0, 0), (1, 1, QPAD, KLEN))
            cos_b, sin_b, cos_c, sin_c = [ttnn.slice(b, (0, 0, QPAD, i * HD), (1, 1, QPAD + BLK, (i + 1) * HD)) for i in range(4)]
            perm_t = ttnn.slice(b, (0, 0, QPAD, 4 * HD), (1, 1, QPAD + NCTX, 4 * HD + NCTX))
        x = self._embed_dev(self.in_tok)
        ctx_h = self.ctx_hidden(self.in_ctx)
        if RING_POS:
            ctx_p = ttnn.matmul(perm_t, ctx_h, compute_kernel_config=self.hifi4)
            ttnn.deallocate(ctx_h)
            ctx_h = ctx_p
        for li, L in enumerate(self.layers):
            x = self._layer(li, L, x, ctx_h, self.cs if cs1 else self.in_idx, mask_t, cos_b, sin_b, cos_c, sin_c)
        ttnn.deallocate(ctx_h)
        if cs1:
            pass  # (persistent tensors)
        elif STAGE_PACK:
            for t in (mask_t, cos_b, sin_b, cos_c, sin_c, perm_t):
                ttnn.deallocate(t)
        hn = self._rms(x, self.norm)
        ttnn.deallocate(x)
        if getattr(self, "greedy", False):
            # DF_DRAFT_GREEDY: plain argmax drafts (no candidate selector): argmax + max per vocab shard, the host
            # picks the shard -- no top-k (the top-k over two 62,080-wide halves costs ~20 ms per step)
            _lw, _lsh, _lnd = self.lm_sel()
            _pc = self._pc1d(hn, _lw, key="lm")
            logits = ttnn.linear(hn, _lw, compute_kernel_config=self.hifi2,
                                 **({"program_config": _pc} if _pc is not None else {}))
            if ARGMAX_TILE:  # ep2 ccl DF_ARGMAX_TILE=1: argmax straight on the tile layout
                idx = ttnn.argmax(logits, dim=-1)
            else:
                rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
                idx = ttnn.argmax(rm, dim=-1)
            if MAX_GATHER and not ARGMAX_TILE:
                # ep2 ccl DF_DRAFT_MAX_GATHER=1: the shard max = the logit AT the argmax index (the devloop verify trick):
                # ttnn.max over the 124,160-wide shard was 1.62 ms per step, the gather is tiny (bit-identical value)
                gi = ttnn.reshape(idx, list(idx.shape) + [1]) if len(idx.shape) < len(rm.shape) else idx
                mx = ttnn.gather(rm, -1, gi)
            else:
                mx = ttnn.max(logits, dim=-1, keepdim=True)
            if getattr(self, "chain_dst", None) is not None:
                # ep2 t3b DF_CHAIN: [anchor, drafts] combined on the card straight into the verify's token input
                import df_chain

                blk = df_chain.combine_dev(self.mesh, self.target.tt_ccl, idx, mx, self.in_tok,
                                           _lsh, self.chain_row0, nd=_lnd)
                ttnn.copy(blk, self.chain_dst)
                ttnn.deallocate(blk)
            return hn, idx, mx
        if not self.topk_dev:
            logits = ttnn.linear(hn, self.target.lm_head_weight, compute_kernel_config=self.hifi2)
            rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(logits)
            return hn, rm
        # device top-k: rows padded to 32 (topk needs N*C*H % 32 == 0), vocab shard split in halves < 65536
        hp = ttnn.pad(hn, [1, 1, QPAD, H], [0, 0, 0, 0], 0.0)
        logits = ttnn.linear(hp, self.target.lm_head_weight, compute_kernel_config=self.hifi2)
        # no deallocate(hp): ttnn.pad to the tile-padded height can return hn itself (03:52 + 04:05 segfaults: hn freed)
        half = logits.shape[-1] // 2
        res = []
        for lo in (0, half):
            part = ttnn.slice(logits, (0, 0, 0, lo), (1, 1, QPAD, lo + half))
            v, i = ttnn.topk(part, self.top_k, dim=-1, largest=True, sorted=True)
            res += [v, i]
            ttnn.deallocate(part)
        ttnn.deallocate(logits)
        return (hn, *res)

    def stage_c(self, anchor, start):
        """DF_CSTAGE1: this step's inputs (CardStage.stage): one tile of integers (+ the 8 tokens)."""
        t0 = time.perf_counter()
        self.cs.stage([(0, self, anchor, start)], self.theta)
        a = _CT.setdefault("c1_stage", [0, 0.0])
        a[0] += 1
        a[1] += time.perf_counter() - t0

    def capture_trace(self, anchor, start):
        """Trace the device part (every program must have run eagerly first)."""
        self.stage_c(anchor, start) if getattr(self, "cs1", False) else self._stage(anchor, start)
        # ep2 ccl: some switches (DF_RMS_SH, the TP all-reduce) put drafter intermediates in L1. If the QWEN36_PF global
        # CB is freed right now (decode mode, after a prefill), those trace intermediates could land in its range and
        # the replays (between verify frames, GCB present) would overwrite it. Hold the GCB range (+64 KB for the
        # prefetcher own L1 just below it) with a placeholder during the capture, so they land below it.
        hold = None
        try:
            from models.demos.blackhole.qwen36.tt import weight_prefetch as _wp

            for pf in _wp._by_mesh.values():
                if pf.started and pf.gcb is None and not pf.broken:
                    hold = pf._hold_alloc(64 * 1024)
        except Exception as e:  # noqa: BLE001
            self.log(f"[dflash] drafter capture: no GCB placeholder ({e!r})")
        tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        try:
            self.outs = self._graph()
        finally:
            ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
        ttnn.synchronize_device(self.mesh)
        if hold is not None:
            ttnn.deallocate(hold)
        self.trace_id = tid
        self.log("[dflash] drafter trace captured")

    def release_trace(self):
        if self.trace_id is not None:
            ttnn.release_trace(self.mesh, self.trace_id)
            self.trace_id = None

    def _rows(self, t, d):
        nd = self.mesh.get_num_devices()
        return dev_rows(t, self.mesh)[d]

    def link_verify(self, dst):
        """ep2 t3b DF_CHAIN: every later drafter graph writes [anchor, drafts] into dst (the verify token input)."""
        self.chain_dst = dst
        self.chain_row0 = _up(torch.tensor([1.0] + [0.0] * (BLK - 1)).reshape(1, 1, BLK, 1), self.mesh, dtype=ttnn.float32)

    def draft_async(self, anchor, start):
        """ep2 t3b DF_CHAIN: stage + replay the drafter trace, no read back (the verify reads the block)."""
        assert self.trace_id is not None and getattr(self, "chain_dst", None) is not None
        self.stage_c(anchor, start) if getattr(self, "cs1", False) else self._stage(anchor, start)
        ttnn.execute_trace(self.mesh, self.trace_id, cq_id=0, blocking=False)

    def draft(self, anchor, start):
        """Propose 7 tokens after `anchor` (the last committed token, at position `start`)."""
        m = self.mesh
        nd = m.get_num_devices()
        _ts0 = time.perf_counter()
        self._stage(anchor, start)
        _ts1 = time.perf_counter()
        if self.trace_id is not None:
            ttnn.execute_trace(m, self.trace_id, cq_id=0, blocking=False)
            outs = self.outs
        else:
            if self.outs is not None:
                for t in self.outs:
                    ttnn.deallocate(t)
            outs = self.outs = self._graph()
        V = self.target.vocab_size
        if getattr(self, "greedy", False):
            nd = self.mesh.get_num_devices()
            ii = dev_rows(outs[1], self.mesh)
            vv = dev_rows(outs[2], self.mesh)
            shard = self.lm_shard
            ids = ii[0].reshape(-1)[:BLK].to(torch.int64) & 0xFFFFFFFF
            best = vv[0].float().reshape(-1)[:BLK]
            for d in range(1, nd):
                cand = vv[d].float().reshape(-1)[:BLK]
                better = cand > best
                ids = torch.where(better, (ii[d].reshape(-1)[:BLK].to(torch.int64) & 0xFFFFFFFF) + d * shard, ids)
                best = torch.where(better, cand, best)
            _ts2 = time.perf_counter()
            st = self.__dict__.setdefault("step_t", [0, 0.0, 0.0, 0.0])
            st[0] += 1; st[1] += _ts1 - _ts0; st[2] += _ts2 - _ts1
            return [int(t) for t in ids[1:BLK].tolist()]
        hid = self._rows(outs[0], 0).reshape(-1, H)[1:BLK].float()
        if not self.topk_dev:
            rm = outs[1]
            lg = ttnn.to_torch(rm, mesh_composer=ttnn.ConcatMeshToTensor(m, dim=-1)) if nd > 1 else ttnn.to_torch(rm)
            lg = lg.reshape(BLK, -1)[1:, :V].float()
            vals, ids = torch.topk(lg, self.top_k, dim=-1, sorted=False)
        else:
            shard = V // nd
            cv, ci = [], []
            for hi in range(2):
                for d in range(nd):
                    vv = self._rows(outs[1 + 2 * hi], d)
                    ii = self._rows(outs[2 + 2 * hi], d)
                    off = d * shard + hi * (shard // 2)
                    cv.append(vv.reshape(QPAD, -1)[1:BLK].float())
                    ii = ii.reshape(QPAD, -1)[1:BLK].to(torch.int64) & 0xFFFF  # UINT16 indices (shard half < 65536)
                    ci.append(ii + off)
            cv, ci = torch.cat(cv, dim=1), torch.cat(ci, dim=1)
            top = torch.topk(cv, self.top_k, dim=-1)
            vals, ids = top.values, torch.gather(ci, 1, top.indices)
        self.last_hidden, self.last_top = hid, (vals, ids)
        return self.selector.select(hid, vals, ids, anchor)

    def _embed_dev(self, tok):
        m = self.mesh
        x = self.target.embd(tok)
        x = ttnn.reshape(x, (1, 1, BLK, x.shape[-1]))
        if m.get_num_devices() > 1 and x.shape[-1] < H:  # TP embedding is fractured on the hidden dim
            from models.tt_transformers.tt.ccl import tt_all_gather

            x = tt_all_gather(x, m, self.target.tt_ccl, cluster_axis=None, dim=3, topology=ttnn.Topology.Linear)
        return ttnn.to_layout(x, ttnn.TILE_LAYOUT)

    def _layer(self, li, L, x, ctx_h, upd_idx, mask_t, cos_b, sin_b, cos_c, sin_c):
        # ---- attention block
        res = x
        hn = self._rms(x, L["in_norm"])
        da = self._conv_dyn(L, "attention_conv", hn)
        hc = self._conv_apply(hn, da[0])
        ttnn.deallocate(hn)
        q = self._lin(hc, L["q"], key="q")  # [1,1,8,4096]
        qh = self._heads(q, BLK, NH_L)
        ttnn.deallocate(q)
        q = self._rope(self._rms(qh, L["q_norm"]), cos_b, sin_b)  # [1,32,8,128]
        kvb = self._lin(hc, L["kv"], key="kv")
        ttnn.deallocate(hc)
        kb = ttnn.slice(kvb, (0, 0, 0, 0), (1, 1, BLK, NKV_L * HD))
        vb = ttnn.slice(kvb, (0, 0, 0, NKV_L * HD), (1, 1, BLK, 2 * NKV_L * HD))
        ttnn.deallocate(kvb)
        kb = self._rope(self._rms(self._heads(kb, BLK, NKV_L), L["k_norm"]), cos_b, sin_b)  # [1,8,8,128]
        vb = self._heads(vb, BLK, NKV_L)
        # context rows -> ring (one row per lane, invalid rows to the trash row); block rows -> row BROW
        kc, vc = self._ctx_kv(L, ctx_h, NCTX, cos_c, sin_c)  # [1,8,8,128]
        if RINGK:  # ep5 tp4d: the four ring writes as one program
            _cs = isinstance(upd_idx, CardStage)
            ring_write(self.mesh, ("d", id(self), li), (kc, vc, kb, vb), self.ring_k[li], self.ring_v[li],
                       [(h, lane, h * 8 + lane) + (upd_idx.idx_ref(0, lane) if _cs else (upd_idx, h * 8 + lane))
                        for h in range(NKV_L) for lane in range(8)], idx_page=2048 if _cs else None)
            for t in (kc, vc, kb, vb):
                ttnn.deallocate(t)
        for src, ring, ix in () if RINGK else (
                (kc, self.ring_k[li], upd_idx), (vc, self.ring_v[li], upd_idx),
                (kb, self.ring_k[li], self.blk_idx), (vb, self.ring_v[li], self.blk_idx)):
            r = ttnn.reshape(src, (1, NKV_L * 8, 1, HD))
            r = ttnn.pad(r, [1, NKV_L * 8, 32, HD], [0, 0, 0, 0], 0.0)
            r = ttnn.to_memory_config(r, self.kv_upd_cfg)
            ttnn.experimental.paged_update_cache(ring, r, update_idxs_tensor=ix)
            ttnn.deallocate(r)
            ttnn.deallocate(src)
        kfull = ttnn.reshape(self.ring_k[li], (1, NKV_L, RING, HD))
        vfull = ttnn.reshape(self.ring_v[li], (1, NKV_L, RING, HD))
        qp = ttnn.pad(q, [1, NH_L, QPAD, HD], [0, 0, 0, 0], 0.0)  # may alias q (padded height already 32): no free of q
        attn = ttnn.transformer.scaled_dot_product_attention(
            qp, kfull, vfull, attn_mask=mask_t, is_causal=False, scale=HD**-0.5,
            program_config=self.sdpa_cfg, compute_kernel_config=self.hifi2,
        )
        ttnn.deallocate(qp)
        a = ttnn.slice(attn, (0, 0, 0, 0), (1, NH_L, BLK, HD))
        ttnn.deallocate(attn)
        a = ttnn.reshape(ttnn.transpose(a, 1, 2), (1, 1, BLK, NH_L * HD))
        o = self._lin(a, L["o"], key="o")
        ttnn.deallocate(a)
        if TP:
            o = self._allreduce(o)
        o2 = self._conv_apply(o, da[1])
        ttnn.deallocate(o)
        x = ttnn.add(res, o2)
        ttnn.deallocate(o2)
        ttnn.deallocate(res)
        for row in da:
            for t in row:
                ttnn.deallocate(t)
        # ---- MLP block
        res = x
        hn = self._rms(x, L["post_norm"])
        dm = self._conv_dyn(L, "mlp_conv", hn)
        hc = self._conv_apply(hn, dm[0])
        ttnn.deallocate(hn)
        _pc = self._pc1d(hc, L["gate"], act=ttnn.UnaryOpType.SILU, key="gate")
        if _pc is not None:
            gt = ttnn.linear(hc, L["gate"], compute_kernel_config=self.hifi2, program_config=_pc)
        else:
            gt = ttnn.linear(hc, L["gate"], compute_kernel_config=self.hifi2, activation="silu")
        up = self._lin(hc, L["up"], key="up")
        ttnn.deallocate(hc)
        act = ttnn.multiply(gt, up)
        ttnn.deallocate(gt)
        ttnn.deallocate(up)
        dn = self._lin(act, L["down"], key="down")
        ttnn.deallocate(act)
        if TP:
            dn = self._allreduce(dn)
        m2 = self._conv_apply(dn, dm[1])
        ttnn.deallocate(dn)
        x = ttnn.add(res, m2)
        ttnn.deallocate(m2)
        ttnn.deallocate(res)
        for row in dm:
            for t in row:
                ttnn.deallocate(t)
        return x
