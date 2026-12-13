import os
import q4_presets as _q4p; _q4p.apply_defaults()
# flash1: Qwen Sparse Attention (QSA) layer for Qwen3.8-Flash-Next on tt-metal, sessions x long context.
#
# KV cache per layer: [sessions*2, 1, T, 512] ROW_MAJOR, one row per token and KV head, packed [V(256) | K(256)]
# (bf16, or fp8_e4m3 for the 8-bit option), so tt-metal's DeepSeek-DSA sparse_sdpa (V = leading v_dim columns)
# works unchanged: q is padded to [0(256) | q(256)] and 12 -> 32 heads per KV head.
# Index keys: one compressed key per 4 tokens (mean of the 4 raw index keys, k-layernorm, RoPE at the block start),
# [sessions, 1, Nb + 32, 128] TILE bf16; indexer_score_dsa computes sum_h relu(q.k) / sqrt(128) (QSA's score).
# Selection (HF Qwen4ExpTextQSAIndexer): top-512 complete blocks + the incomplete tail; for <= 512 complete blocks
# every token is attended (plain causal attention).
# Writes: tile-aligned 32-row slabs (update_padded_kv_cache); one-token decode keeps a 32-row window per slot and
# replaces one row with a one-hot blend, then rewrites the window's slab.
# This first version expands block ids to token ids on the host (one read of 512 ids per layer and step).
import math, os
import numpy as np
import torch
import ttnn

from models.experimental.gated_attention_gated_deltanet.tt.ttnn_gated_attention import (apply_rotary_pos_emb_ttnn,
    register_partial_rope, _PARTIAL_ROPE_P)

from flash_cfg import NH, NKV, HD, IDXH, IDXD
from flash_cfg import TOPB, CR            # top blocks (indexer budget / compress ratio), tokens per block
TOPK = 2048 + 128                         # sparse_sdpa index row: 2048 block tokens + up to 3 tail + sentinels
SENT = 0xFFFFFFFF
import os as _os
DEVIDX = _os.environ.get("FLASH_QSA_DEVIDX", "1") == "1"
QSA_BATCH = _os.environ.get("FLASH_QSA_BATCH", "1") == "1"   # verify: R rows of a QSA layer in one pass
DEVIDX_MIXED = _os.environ.get("FLASH_QSA_DEVIDX_MIXED", "1") == "1"
# P2h cut 1: decode RoPE as x*C + (x@P)*S (tt-metal register_partial_rope, 4 ops per tensor) with full-width tables
# C = [cos(64) | 1], S = [sin(64) | 0] (256 wide for q / k, the first 128 columns for the indexer's 128-wide q / key).
ROPE_FAST = _os.environ.get("FLASH_ROPE_FAST", "1") == "1"
ROT = 64   # partial rotary dims (cos / sin tables are 64 wide)
DPOS = _os.environ.get("Q4_DPOS", "1") == "1"   # pb42 lever: position-dependent device inputs from device tables (default off)
DEV1 = _os.environ.get("Q4_DEV1", "1") == "1"   # pb26 lever 2: cheaper per-step position writes (default off)
# MK2 (attention levers, default off; see research/qwen4-notes/mk2.md):
#   Q4_ATT_QKV: wq|wk|wv|wi (N 12288+512+512+640 = 13952, padded to 14080 = 110 x 4 tiles) as ONE matmul, sliced after.
#   Q4_ATT_ROPE: decode q and k rope in one call (26 heads stacked on dim 1).
#   Q4_ATT_OUT: the SDPA output gate's sigmoid fused into the multiply (input_tensor_b_activations).
ATT_QKV = _os.environ.get("Q4_ATT_QKV", "0") == "1"
ATT_ROPE = _os.environ.get("Q4_ATT_ROPE", "0") == "1"
ATT_OUT = _os.environ.get("Q4_ATT_OUT", "0") == "1"
# stkpa PFL_DENSE_ATT (default 1 since 7 Dec, Sebastian): prefill attention as stock dense SDPA over the chunk's prefix keys with an additive
# mask: causal (exact) while every row's keys are within the indexer budget, else the real indexer selection (scatter
# of the sparse index rows into a [S, Lk] mask) -- the same key set as sparse_sdpa.
PFL_DENSE_ATT = _os.environ.get("PFL_DENSE_ATT", "1") == "1"
PFL_BLOCKMASK = _os.environ.get("PFL_BLOCKMASK", "1") == "1"
PFL_SKIP_CAUSAL_IDX = _os.environ.get("PFL_SKIP_CAUSAL_IDX", "1") == "1"   # pfi: causal chunks under dense attention do not read idx
PFL_QSA_OPT = _os.environ.get("PFL_QSA_OPT", "0") == "1"   # p3_qsa: fused QKV/heads/RoPE + blk2mask + mean4 + inc TILE KV + HiFi2 2D-mcast (default OFF)
PFL_QSA_TURBO = _os.environ.get("PFL_QSA_TURBO", "0") == "1"   # p4_qsa: 110c fused QKV/kv_slab + FPU mean4/kc + fused idx_score + 4-way b4 blk2mask + 1-wave 4x1536 bf8 SDPA + fused post-gate (default OFF)
_PFL_QSA_OPT_SAID = False
_PFL_QSA_TURBO_SAID = False
_PF_MASK = {}
_PF_DBG = {}
# stkpa PFL_SEG=1 (diagnostic): device-synced segment timers inside prefill attention, keyed by (chunk start, name)
PFL_SEG = _os.environ.get('PFL_SEG') == '1'
SEG = {}
_SEG_CTX = {'start': -1}


def _seg(dev, name, t0):
    if not PFL_SEG:
        return t0
    import time as _tm
    ttnn.synchronize_device(dev)
    t1 = _tm.perf_counter()
    SEG.setdefault((_SEG_CTX['start'], name), []).append((t1 - t0) * 1e3)
    return t1


def _seg_start(dev):
    import time as _tm
    if PFL_SEG:
        ttnn.synchronize_device(dev)
    return _tm.perf_counter()
_PF_CFG = {}


def _pf_cfg():
    if 'c' not in _PF_CFG:
        _PF_CFG['c'] = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(8, 8), exp_approx_mode=False,
                                               q_chunk_size=128, k_chunk_size=128)
    return _PF_CFG['c']
# stk candidate 1 (Q4_DENSE_SDPA=1, default 0): decode attention with the dense scaled_dot_product_attention_decode over the
# V|K slab rows [0, DENSE_ROWS) in the short-context trace (kind A: p + 1 <= 2052). Above that the sparse path is used.
DENSE_SDPA = _os.environ.get("Q4_DENSE_SDPA", "0") == "1"
DENSE_ROWS = 2176                      # 17 x 128: covers p + 1 <= 2052 (the short-context limit), multiple of k_chunk 128
# s3 levers (default off):
#   Q4_QSA_FUSE=1: fused short-ctx dense QSA (DramLin wq|wk|wv + attnp2 + attnpo -> wod) + slim DPOS (cos64/sin64/curpos only).
#   Q4_DENSE_NOIDX=1: skip the unused 2176-uint32 host write_indices H2D upload at short context when Q4_DENSE_SDPA=1.
QSA_FUSE = _os.environ.get("Q4_QSA_FUSE", "0") == "1"
DENSE_NOIDX = (_os.environ.get("Q4_DENSE_NOIDX", "0") == "1") or QSA_FUSE
if DENSE_NOIDX and DENSE_SDPA:
    print("[LEVER DENSE_NOIDX active] skipping unused short-ctx host write_indices upload", flush=True)
# stk 3a (Q4_STK_ROPEHF=1, default 0): decode-only partial rope of q and k via ttnn.experimental.rotary_embedding_hf
ROPE_HF = _os.environ.get("Q4_STK_ROPEHF", "0") == "1"
ATT_PAD = _os.environ.get("Q4_AT2", "1") == "1"   # PB18: one pad op for the sparse-SDPA q layout
# pb50 Q4_ATTWIN (default off): the decode KV windows of both KV heads as one [1,nkv,32,512] tensor (win2):
#   one row concat, one blend + copy, one slab write per head (was per head: slices, concat, blend, copy).
ATT_WIN = _os.environ.get("Q4_ATTWIN", "1") == "1"
if ATT_WIN:
    print("[LEVER ATTWIN active] fused KV windows", flush=True)
# Q4_ATRW (default ON 9 Dec 2026 - Sebastian's yes; bit-identical, +3.15 % on top of the trio; Q4_ATRW=0
# restores the blend path): the three decode state writes (KV row of both heads, raw-key ring row, compressed-key
# row)
# as one-core device-position row writes (attn_row.py + kernels/attnrow): the row index is read on the card from the
# step's scalar row (word 3 = p, 4 = p % CR, 5 = p // CR), so no 32-row one-hot blend and no 32-row slab rewrite.
# Only row p changes in each buffer and every other row already holds its final value, so the cache bytes are the
# same as the blend path's. bf16 KV cache only: a non-bf16 config (the fp8 prefill gates) warns and keeps the blend path instead of
# building the row writers.
ATRW = _os.environ.get("Q4_ATRW", "1") == "1"
if ATRW:
    print("[LEVER ATRW active] device-position row writes", flush=True)
QKV_PAD = 14080


def _register_rope(dev):
    for hd in (256, 128):
        if hd not in _PARTIAL_ROPE_P:
            register_partial_rope(dev, hd, ROT)


ROPE2 = _os.environ.get("Q4_ROPE2", "1") == "1"   # pb21 lever B: 256-wide rope by slices + neg + concat (no matmul)


def _rot_sl(x):
    """(x @ P) on the first 64 columns of a 256-wide tensor = [-x[32:64], x[0:32], 0...] (measured on the device; the
    matmul is an exact 0/+-1 permutation, so the slice form gives bit-identical values). Columns 64.. are multiplied by
    the zero sin entries, so they are passed through as x[64:]."""
    r = len(x.shape)

    def sl(a, b):
        st, en = [0] * r, list(x.shape)
        st[-1], en[-1] = a, b
        return ttnn.slice(x, st, en)
    return ttnn.concat([ttnn.neg(sl(32, 64)), sl(0, 32), sl(64, 256)], dim=r - 1)


def _fma(a, b, c):
    """a + b * c: one addcmul with Q4_TO5 (pb14 lever 5), else the same two ops as before."""
    if os.environ.get("Q4_TO5", "1") == "1":
        return ttnn.addcmul(a, b, c, value=1.0)
    return ttnn.add(a, ttnn.multiply(b, c))


def _rope1(x, cos, sin):
    """One tensor, full-width tables (see _register_rope): x * C + (x @ P) * S, 4 ops."""
    if ROPE2 and x.shape[-1] == 256:
        return ttnn.add(ttnn.multiply(x, cos), ttnn.multiply(_rot_sl(x), sin))
    p, ckc = _PARTIAL_ROPE_P[x.shape[-1]]
    if os.environ.get("Q4_TO6", "1") == "1":   # pb14 lever 6: addcmul for the final multiply-add
        return ttnn.addcmul(ttnn.multiply(x, cos), ttnn.matmul(x, p, compute_kernel_config=ckc), sin, value=1.0)
    return ttnn.add(ttnn.multiply(x, cos), ttnn.multiply(ttnn.matmul(x, p, compute_kernel_config=ckc), sin))


def _rope_hf_qk(q, k, cos, sin):
    """stk 3a: partial rotary (first ROT dims, HF rotate-half) of q [1,NH,1,HD] and k [1,NKV,1,HD] in one
    rotary_embedding_hf call. The single decode row is padded to a 32-row tile (pad rows are zero and dropped).
    cos/sin: the step rows [1,1,1,W] (W = 256 with the [cos|1] layout or 64); the first ROT columns are used."""
    nq = q.shape[1]
    H = nq + k.shape[1]
    x = ttnn.concat([q, k], dim=1)                                          # [1,H,1,HD]
    pad = [(0, 0), (0, 0), (0, 31), (0, 0)]
    xt = ttnn.pad(ttnn.slice(x, [0, 0, 0, 0], [1, H, 1, ROT]), padding=pad, value=0.0)   # [1,H,32,ROT]
    c = ttnn.pad(ttnn.slice(cos, [0, 0, 0, 0], [1, 1, 1, ROT]), padding=pad, value=0.0)
    s = ttnn.pad(ttnn.slice(sin, [0, 0, 0, 0], [1, 1, 1, ROT]), padding=pad, value=0.0)
    ro = ttnn.experimental.rotary_embedding_hf(xt, c, s, is_decode_mode=False, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ro = ttnn.slice(ro, [0, 0, 0, 0], [1, H, 1, ROT])
    y = ttnn.concat([ro, ttnn.slice(x, [0, 0, 0, ROT], [1, H, 1, HD])], dim=-1)
    return ttnn.slice(y, [0, 0, 0, 0], [1, nq, 1, HD]), ttnn.slice(y, [0, nq, 0, 0], [1, H, 1, HD])


_DENSE_CFG = None


def _dense_cfg():
    global _DENSE_CFG
    if _DENSE_CFG is None:
        _DENSE_CFG = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(8, 8), exp_approx_mode=False,
                                            q_chunk_size=0, k_chunk_size=128)
    return _DENSE_CFG


def _up(dev, t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, cache=None):
    return ttnn.as_tensor(t.contiguous(), dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                          cache_file_name=str(cache) if cache else None)


class QSAStep:
    """Per-step inputs shared by every QSA layer of a device/mesh, packed into four persistent buffers that the host
    writes before a decode step: one-hot rows [1,1,32,4] (KV window row, raw-key ring row, compressed-key row),
    uint32 scalars [1,1,1,32] (KV slab base, compressed-key slab base, top-k valid length), RoPE rows [1,1,4,64]
    (cos, sin at p; cos, sin at the block start), and the all-tokens / selected index row [1,1,1,TOPK]."""

    def __init__(self, dev, sessions, rope_tab, rep=None):
        self.dev, self.rope_tab = dev, rope_tab
        mk = rep or (lambda t, dt, lay: ttnn.from_torch(t, dtype=dt, layout=lay, device=dev))
        T, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
        self.ohs = mk(torch.zeros(1, 1, 32, 32, dtype=torch.bfloat16), ttnn.bfloat16, T)
        self.scal = mk(torch.zeros(1, 1, 1, 32, dtype=torch.int32), ttnn.uint32, RM)
        self.curpos = mk(torch.zeros(1, dtype=torch.int32), ttnn.int32, RM)     # exact position p (dense SDPA cur_pos)
        self.rope4 = mk(torch.zeros(1, 1, 4, 256 if ROPE_FAST else 64, dtype=torch.bfloat16), ttnn.bfloat16, T)
        if QSA_FUSE:
            self.cos64 = mk(torch.zeros(1, 1, 1, ROT, dtype=torch.bfloat16), ttnn.bfloat16, T)
            self.sin64 = mk(torch.zeros(1, 1, 1, ROT, dtype=torch.bfloat16), ttnn.bfloat16, T)
        if ROPE_FAST:
            _register_rope(dev)
        u = lambda v: torch.tensor([[[[v]]]], dtype=torch.int32)
        self.slot = [mk(u(s), ttnn.uint32, RM) for s in range(sessions)]
        self.idx = mk(torch.zeros(1, 1, 1, TOPK, dtype=torch.int32), ttnn.uint32, RM)
        self.tail = mk(torch.zeros(1, 1, 1, TOPK - TOPB * CR, dtype=torch.int32), ttnn.uint32, RM)
        multi = hasattr(dev, "get_num_devices") and dev.get_num_devices() > 1
        self.hmk = (lambda t, dt, lay: ttnn.from_torch(t, dtype=dt, layout=lay, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))) if multi             else (lambda t, dt, lay: ttnn.from_torch(t, dtype=dt, layout=lay))

    def views_for(self, key):
        """G4d-1: the step views are built once per step and plan (eager: prepare() bumps self.gen, so one build per
        step; traced: built during the capture of the first full-attention layer, replayed by the later layers of the
        same plan in the same step). Exact: the views are slices of the same persistent buffers."""
        memo = self.__dict__.setdefault("_vmemo", {})
        gen = self.__dict__.get("gen", 0)
        c = memo.get(key)
        if c is None or c[0] != gen:
            c = (gen, self.views())
            memo[key] = c
        return c[1]

    def views(self):
        """Device-side slices of the packed buffers (ops: valid inside a trace)."""
        o = lambda c: ttnn.slice(self.ohs, [0, 0, 0, c], [1, 1, 32, c + 1])
        sc = lambda c: ttnn.slice(self.scal, [0, 0, 0, c], [1, 1, 1, c + 1])
        r = lambda c: ttnn.slice(self.rope4, [0, 0, c, 0], [1, 1, c + 1, 64])
        if ROPE_FAST:
            r = lambda c: ttnn.slice(self.rope4, [0, 0, c, 0], [1, 1, c + 1, 256])
            r128 = lambda c: ttnn.slice(self.rope4, [0, 0, c, 0], [1, 1, c + 1, 128])
        v = SimpleNS()
        v.oh_kv, v.oh_ring, v.oh_kc = o(0), o(1), o(2)
        v.inv_kv, v.inv_ring, v.inv_kc = (ttnn.add(ttnn.multiply(x, -1.0), 1.0) for x in (v.oh_kv, v.oh_ring, v.oh_kc))
        v.kvbase, v.kcbase, v.vlen = sc(0), sc(1), sc(2)
        if ROPE_FAST:
            v.cos, v.sin = r(0), r(1)                                   # [1,1,1,256] = [cos | 1], [sin | 0]
            v.cos128, v.sin128 = r128(0), r128(1)                       # first 128 columns: indexer q
            v.bcos, v.bsin = r128(2), r128(3)                           # block-start rows for the pooled key
        else:
            v.cos, v.sin, v.bcos, v.bsin = r(0), r(1), r(2), r(3)
            v.cos128 = v.sin128 = None
        v.slot, v.idx, v.tail = self.slot, self.idx, self.tail
        v.meta = self.scal                              # Q4_ATRW: the whole 32-word row (row writes read words 3-5)
        return v

    def prepare(self, p):
        self.gen = self.__dict__.get("gen", 0) + 1
        T, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
        h = self.hmk
        j = p // CR
        nb = (p + 1) // CR
        if DEV1 and ROPE_FAST:
            # pb26 lever 2 (Q4_DEV1): the same three device tensors, less host work per step: host buffers reused in
            # place, full-width rope rows from tables built once (bf16 values identical to the stack in the else branch).
            d = self.__dict__.get("_dev1")
            if d is None:
                cos, sin = self.rope_tab
                n = cos.shape[0]
                c = cos.float().reshape(n, -1)[:, :ROT]; s_ = sin.float().reshape(n, -1)[:, :ROT]
                d = self._dev1 = dict(
                    fc=torch.cat([c, torch.ones(n, 256 - ROT)], 1).to(torch.bfloat16),
                    fs=torch.cat([s_, torch.zeros(n, 256 - ROT)], 1).to(torch.bfloat16),
                    oh=torch.zeros(1, 1, 32, 32, dtype=torch.bfloat16),
                    sc=torch.zeros(1, 1, 1, 32, dtype=torch.int32),
                    r4=torch.zeros(1, 1, 4, 256, dtype=torch.bfloat16))
            oh, sc, r4 = d["oh"], d["sc"], d["r4"]
            oh.zero_(); sc.zero_()
            oh[0, 0, p % 32, 0] = 1; oh[0, 0, p % CR, 1] = 1; oh[0, 0, j % 32, 2] = 1
            sc[0, 0, 0, :6] = torch.tensor([p - p % 32, j - j % 32, max(nb, TOPB), p, p % CR, j])
            r4[0, 0, 0] = d["fc"][p]; r4[0, 0, 1] = d["fs"][p]
            r4[0, 0, 2] = d["fc"][j * CR]; r4[0, 0, 3] = d["fs"][j * CR]
        else:
            oh = torch.zeros(1, 1, 32, 32, dtype=torch.bfloat16)
            oh[0, 0, p % 32, 0] = 1; oh[0, 0, p % CR, 1] = 1; oh[0, 0, j % 32, 2] = 1
            sc = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
            sc[0, 0, 0, :6] = torch.tensor([p - p % 32, j - j % 32, max(nb, TOPB), p, p % CR, j])
            cos, sin = self.rope_tab
            if ROPE_FAST:
                def full(c, s_):
                    c = c.float().reshape(-1)[:ROT]; s_ = s_.float().reshape(-1)[:ROT]
                    return torch.cat([c, torch.ones(256 - ROT)]), torch.cat([s_, torch.zeros(256 - ROT)])
                (cp, sp), (cj, sj) = full(cos[p], sin[p]), full(cos[j * CR], sin[j * CR])
                r4 = torch.stack([cp, sp, cj, sj]).view(1, 1, 4, 256).to(torch.bfloat16)
            else:
                r4 = torch.stack([cos[p], sin[p], cos[j * CR], sin[j * CR]]).view(1, 1, 4, 64).to(torch.bfloat16)
        ttnn.copy_host_to_device_tensor(h(oh, ttnn.bfloat16, T), self.ohs)
        ttnn.copy_host_to_device_tensor(h(sc, ttnn.uint32, RM), self.scal)
        if DENSE_SDPA:
            ttnn.copy_host_to_device_tensor(h(torch.tensor([p], dtype=torch.int32), ttnn.int32, RM), self.curpos)
        ttnn.copy_host_to_device_tensor(h(r4, ttnn.bfloat16, T), self.rope4)
        if QSA_FUSE:
            cos_, sin_ = self.rope_tab
            ttnn.copy_host_to_device_tensor(h(cos_[p].reshape(1, 1, 1, -1)[..., :ROT].to(torch.bfloat16).contiguous(), ttnn.bfloat16, T), self.cos64)
            ttnn.copy_host_to_device_tensor(h(sin_[p].reshape(1, 1, 1, -1)[..., :ROT].to(torch.bfloat16).contiguous(), ttnn.bfloat16, T), self.sin64)
        long_ctx = nb > TOPB
        if not long_ctx:
            if not (DENSE_SDPA and DENSE_NOIDX):
                self.write_indices(p, None)
        elif QSA_BATCH:
            tl = np.full((1, TOPK - TOPB * CR), SENT, np.uint32)
            t_ = np.arange(nb * CR, p + 1)
            tl[0, : t_.size] = t_
            ttnn.copy_host_to_device_tensor(h(torch.from_numpy(tl.view(np.int32)).view(1, 1, 1, -1), ttnn.uint32, RM), self.tail)
        return long_ctx

    def write_indices(self, p, blocks):
        out = np.full((1, TOPK), SENT, dtype=np.uint32)
        nb = (p + 1) // CR
        if blocks is None:
            out[0, : p + 1] = np.arange(p + 1)
        else:
            b = blocks.reshape(-1)[:TOPB].astype(np.int64)
            tok = (b[:, None] * CR + np.arange(CR)).reshape(-1)
            out[0, : tok.size] = tok
            tail = np.arange(nb * CR, p + 1)
            out[0, tok.size: tok.size + tail.size] = tail
        ttnn.copy_host_to_device_tensor(self.hmk(torch.from_numpy(out.view(np.int32)).view(1, 1, 1, TOPK), ttnn.uint32,
                                                 ttnn.ROW_MAJOR_LAYOUT), self.idx)

    # pb42 Q4_DPOS (default off): the one-hot rows, the KV/indexer scalars and the RoPE rows are gathered on the card from
    # tables indexed by a device position counter (dp_pos), inside the trace; the counter is incremented in the trace.
    # The host writes the counter only when the position is not the one the previous step left (first step of a session),
    # and still writes the cache-update index row (short context: arange; long context: tail, as before).
    def build_dpos(self, rep, rope_tab, lim):
        cos, sin = rope_tab
        lim = min(int(lim), int(cos.shape[0]))
        self.dp_lim = lim
        W = 256 if ROPE_FAST else 64
        RM = ttnn.ROW_MAJOR_LAYOUT
        def full(c, s_):
            c = c.float().reshape(-1)[:ROT]; s_ = s_.float().reshape(-1)[:ROT]
            if ROPE_FAST:
                return torch.cat([c, torch.ones(256 - ROT)]), torch.cat([s_, torch.zeros(256 - ROT)])
            return c, s_
        oh = torch.zeros(lim, 32, 32, dtype=torch.bfloat16)
        sc = torch.zeros(lim, 32, dtype=torch.int64)
        r4 = torch.zeros(lim, 4 * W, dtype=torch.bfloat16)
        for p in range(lim):
            j = p // CR
            nb = (p + 1) // CR
            oh[p, p % 32, 0] = 1; oh[p, p % CR, 1] = 1; oh[p, j % 32, 2] = 1
            sc[p, :6] = torch.tensor([p - p % 32, j - j % 32, max(nb, TOPB), p, p % CR, j])
            (cp, sp), (cj, sj) = full(cos[p], sin[p]), full(cos[j * CR], sin[j * CR])
            r4[p] = torch.stack([cp, sp, cj, sj]).reshape(-1).to(torch.bfloat16)
        self.dp_oh = rep(oh.reshape(lim, 1024), ttnn.bfloat16, RM)
        self.dp_sch = rep((sc // 256).to(torch.bfloat16), ttnn.bfloat16, RM)   # hi/lo bytes: exact in bf16
        self.dp_scl = rep((sc % 256).to(torch.bfloat16), ttnn.bfloat16, RM)
        self.dp_r4 = rep(r4, ttnn.bfloat16, RM)
        if QSA_FUSE:
            self.dp_c64 = rep(cos[:lim, :ROT].to(torch.bfloat16).contiguous(), ttnn.bfloat16, RM)
            self.dp_s64 = rep(sin[:lim, :ROT].to(torch.bfloat16).contiguous(), ttnn.bfloat16, RM)
        self.dp_pos = rep(torch.zeros(1, 1, 1, 1, dtype=torch.int32), ttnn.uint32, RM)
        self.dp_expect = None

    def prepare_dpos(self, p):
        self.gen = self.__dict__.get("gen", 0) + 1
        h = self.hmk
        T, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
        if p >= self.dp_lim:
            raise RuntimeError(f"Q4_DPOS: position {p} beyond the device tables ({self.dp_lim}); raise Q4_DPOS_LIM")
        if self.dp_expect != p:
            ttnn.copy_host_to_device_tensor(h(torch.tensor(p, dtype=torch.int32).view(1, 1, 1, 1), ttnn.uint32, RM), self.dp_pos)
        self.dp_expect = p + 1
        nb = (p + 1) // CR
        long_ctx = nb > TOPB
        if QSA_FUSE and long_ctx:
            raise RuntimeError("Q4_QSA_FUSE: short-context (p + 1 <= 2052) dense SDPA only")
        if not long_ctx:
            if not (DENSE_SDPA and DENSE_NOIDX):
                self.write_indices(p, None)
        elif QSA_BATCH:
            tl = np.full((1, TOPK - TOPB * CR), SENT, np.uint32)
            t_ = np.arange(nb * CR, p + 1)
            tl[0, : t_.size] = t_
            ttnn.copy_host_to_device_tensor(h(torch.from_numpy(tl.view(np.int32)).view(1, 1, 1, -1), ttnn.uint32, RM), self.tail)
        return long_ctx

    def dpos_ops(self):
        """Trace ops (segment 0): gather the position-dependent inputs for the counter's position, then advance it."""
        W = 256 if ROPE_FAST else 64
        T, RM, F = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.float32
        pos = self.dp_pos
        if QSA_FUSE and DENSE_SDPA:
            ttnn.copy(ttnn.reshape(ttnn.embedding(pos, self.dp_c64, layout=T, dtype=ttnn.bfloat16), (1, 1, 1, ROT)), self.cos64)
            ttnn.copy(ttnn.reshape(ttnn.embedding(pos, self.dp_s64, layout=T, dtype=ttnn.bfloat16), (1, 1, 1, ROT)), self.sin64)
            ttnn.copy(ttnn.reshape(ttnn.typecast(pos, ttnn.int32), (1,)), self.curpos)
            ttnn.copy(ttnn.typecast(ttnn.add(ttnn.typecast(pos, F), 1.0), ttnn.uint32), pos)
            return
        ttnn.copy(ttnn.reshape(ttnn.embedding(pos, self.dp_oh, layout=T, dtype=ttnn.bfloat16), (1, 1, 32, 32)), self.ohs)
        ttnn.copy(ttnn.reshape(ttnn.embedding(pos, self.dp_r4, layout=T, dtype=ttnn.bfloat16), (1, 1, 4, W)), self.rope4)
        hi = ttnn.typecast(ttnn.embedding(pos, self.dp_sch, layout=RM, dtype=ttnn.bfloat16), F)
        lo = ttnn.typecast(ttnn.embedding(pos, self.dp_scl, layout=RM, dtype=ttnn.bfloat16), F)
        scv = ttnn.typecast(ttnn.add(ttnn.multiply(hi, 256.0), lo), ttnn.uint32)
        ttnn.copy(ttnn.reshape(scv, (1, 1, 1, 32)), self.scal)
        if DENSE_SDPA:
            ttnn.copy(ttnn.reshape(ttnn.typecast(pos, ttnn.int32), (1,)), self.curpos)
        ttnn.copy(ttnn.typecast(ttnn.add(ttnn.typecast(pos, F), 1.0), ttnn.uint32), pos)


def bump_views(steps):
    """G4d-1b: a trace capture runs the layers after an eager pass of the same step; the memo built by that pass must not
    be replayed as if it were captured. Call at the start of every _capture with the QSAStep(s) of that decoder."""
    for s in (steps if isinstance(steps, (list, tuple)) else [steps]):
        s.__dict__["gen"] = s.__dict__.get("gen", 0) + 1


class SimpleNS:
    pass


class QSAAttention:
    _short_idx_shared = {}
    # read-only device constants shared by every QSA layer (zero pads, block masks, indexer weights, block offsets).
    # prewarm() builds them before any trace capture: a buffer allocated while a trace exists can sit in memory the
    # trace's freed intermediates use, and a replay overwrites it (gate: KL 8k after golden's capture, GSM decodes,
    # then a corrupted needle prefill). Anything still built lazily after prewarm is logged once as [lazyalloc].
    _shared = {}
    _frozen = False
    _lazy_seen = set()
    def __init__(self, dev, sd, prefix, cdir, sessions=1, max_ctx=4096, kv_fmt="bf16", ckc=None, mm=None, rope_tab=None, chunk=1024,
                 nh=NH, nkv=NKV, proj_up=None, host=None, kv_axis=None):
        """nh / nkv: query and KV heads on this device (TP: 12 / 1 per card). proj_up(name, torch_weight_T) uploads the
        q/k/v/o projections (TP: per-card shards); host(t) reads a (replicated) device tensor to torch."""
        self.nh, self.nkv = nh, nkv
        self.kv_axis = kv_axis              # update_padded_kv_cache: None on one card; 0 on a (1,2) mesh = no sequence sharding
        self._host = host or ttnn.to_torch
        self.dev, self.sessions, self.T, self.kv_fmt = dev, sessions, max_ctx, kv_fmt
        self.rope_tab = rope_tab
        assert chunk % 128 == 0 and max_ctx % chunk == 0, (max_ctx, chunk)   # the slab writer needs cache seq % chunk == 0
        self.chunk = chunk
        self.ckc = ckc
        self.mm = mm or ttnn.matmul
        self.wod = None          # Q4_WODRAM: DramLin for the decode o projection (built before trace capture)
        g = lambda n: sd[prefix + n]
        self.wqkvi = None
        if proj_up is not None and ATT_QKV and getattr(proj_up, "qkv", False):
            self.wqkvi = proj_up("qkvi")                  # MK2 Q4_ATT_QKV: [2560, QKV_PAD] = wq | wk | wv | wi | pad
            self.wo = proj_up("o")
            self.wq = self.wk = self.wv = None
        elif proj_up is None:
            self.wq = _up(dev, g("q_proj.weight").T, ttnn.bfloat8_b, cache=cdir / "qsa.q")      # [2560, 12288]
            self.wk = _up(dev, g("k_proj.weight").T, ttnn.bfloat8_b, cache=cdir / "qsa.k")      # [2560, 512]
            self.wv = _up(dev, g("v_proj.weight").T, ttnn.bfloat8_b, cache=cdir / "qsa.v")
            self.wo = _up(dev, g("o_proj.weight").T, ttnn.bfloat8_b, cache=cdir / "qsa.o")      # [6144, 2560]
        else:
            self.wq, self.wk, self.wv, self.wo = (proj_up(n) for n in ("q", "k", "v", "o"))
        self.qn = _up(dev, (g("q_norm.weight").float() + 1).to(torch.bfloat16), cache=cdir / "qsa.qn")
        self.kn = _up(dev, (g("k_norm.weight").float() + 1).to(torch.bfloat16), cache=cdir / "qsa.kn")
        self.wi = None if self.wqkvi is not None else _up(dev, g("indexer.index_qk_proj.weight").T, ttnn.bfloat8_b, cache=cdir / "qsa.idx")   # [2560, 640]
        self.iqn = _up(dev, (g("indexer.q_layernorm.weight").float() + 1).to(torch.bfloat16), cache=cdir / "qsa.iqn")
        self.ikn = _up(dev, (g("indexer.k_layernorm.weight").float() + 1).to(torch.bfloat16), cache=cdir / "qsa.ikn")
        kvdt = {"bf16": ttnn.bfloat16, "fp8": ttnn.fp8_e4m3}[kv_fmt]
        self.kvdt = kvdt
        self.nb = max_ctx // CR
        self.kpad = chunk // CR                     # extra rows: chunk_start < T for the indexer, cache rows % (chunk/4) == 0
        self._long_bf8 = None
        if _os.environ.get("Q4_LONG_BF8", "0") == "1":
            import fl_long_bf8_hooks
            self._long_bf8 = fl_long_bf8_hooks.LongBF8Backend(self, dev, sessions, max_ctx, chunk)
            self.kv = None
            self.kc = None if self._long_bf8.has_idx_mod else ttnn.zeros(
                [sessions, 1, self.nb + self.kpad, IDXD], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev
            )
        else:
            kv = ttnn.zeros([sessions * self.nkv, 1, max_ctx, 2 * HD], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            self.kv = kv if kv_fmt == "bf16" else ttnn.typecast(kv, kvdt)
            self.kc = ttnn.zeros([sessions, 1, self.nb + self.kpad, IDXD], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        if DENSE_SDPA:   # stk candidate 1b: TILE-layout K and V caches beside the slab, written every step
            assert kv_fmt == "bf16" and DENSE_ROWS <= max_ctx
            self.kd = [ttnn.zeros([1, self.nkv, DENSE_ROWS, HD], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                       for _ in range(sessions)]
            self.vd = [ttnn.zeros([1, self.nkv, DENSE_ROWS, HD], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                       for _ in range(sessions)]
            self._dsh = ttnn.create_sharded_memory_config(shape=(ttnn.TILE_SIZE, HD), core_grid=ttnn.CoreGrid(x=1, y=1),
                                                          strategy=ttnn.ShardStrategy.HEIGHT,
                                                          orientation=ttnn.ShardOrientation.ROW_MAJOR,
                                                          use_height_and_width_as_shard_shape=True)
        # decode windows (32 rows) and raw-key rings, per slot
        self.win = [ttnn.zeros([1, 1, 32, 2 * HD], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) for _ in range(sessions * self.nkv)]
        self.win2 = [ttnn.zeros([1, self.nkv, 32, 2 * HD], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                     for _ in range(sessions)] if ATT_WIN else None
        self.kcw = [ttnn.zeros([1, 1, 32, IDXD], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) for _ in range(sessions)]
        self.ring = [ttnn.zeros([1, 1, 32, IDXD], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) for _ in range(sessions)]
        self.w_idx = ttnn.from_torch(torch.full((1, 1, 32, IDXH), 1 / math.sqrt(IDXD), dtype=torch.bfloat16),
                                     dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        self.atrw = None
        self._atrw = False                             # effective flag: requested AND kv_fmt bf16 (9 Dec default-on)
        if ATRW and kv_fmt != "bf16":
            # default-on 9 Dec: the fp8 prefill gates keep the blend path they always ran (ATT_WIN=1, ATRW=0)
            print(f"[LEVER ATRW off] kv_fmt={kv_fmt}: bf16 KV only, keeping the blend path", flush=True)
        if ATRW and kv_fmt == "bf16":
            if self._long_bf8 is None:
                from attn_row import KVRow, TRow            # worktree root (attn_row.py); builds kernels/attnrow/*.cpp
                self.atrw = dict(kv=[KVRow(dev, self.kv, nkv=self.nkv, T=max_ctx, slot=s * self.nkv, mw=3, nt=HD // 32)
                                     for s in range(sessions)],
                                 ring=[TRow(dev, self.ring[s], wt=IDXD // 32, mw=4) for s in range(sessions)],
                                 kc=TRow(dev, self.kc, wt=IDXD // 32, mw=5))
                self._atrw = True
            elif self.kc is not None:
                from attn_row import TRow
                self.atrw = dict(ring=[TRow(dev, self.ring[s], wt=IDXD // 32, mw=4) for s in range(sessions)],
                                 kc=TRow(dev, self.kc, wt=IDXD // 32, mw=5))
                self._atrw = True
            else:
                from attn_row import TRow
                self.atrw = dict(ring=[TRow(dev, self.ring[s], wt=IDXD // 32, mw=4) for s in range(sessions)])
                self._atrw = True
        self.zpad = {}
        self.scale = HD ** -0.5
        self._pf_wall = None
        self._pf_ks = [[] for _ in range(sessions)]
        self._pf_vs = [[] for _ in range(sessions)]
        if (PFL_QSA_OPT or PFL_QSA_TURBO) and self.wqkvi is None:
            global _PFL_QSA_OPT_SAID, _PFL_QSA_TURBO_SAID
            import fl_qsa_pf
            self._pf_wall = fl_qsa_pf.build_pf_wall(dev, sd, prefix, self.nh, self.nkv, HD, cdir=cdir)
            if PFL_QSA_TURBO and not _PFL_QSA_TURBO_SAID:
                _PFL_QSA_TURBO_SAID = True
                print("[LEVER PFL_QSA_TURBO active] 110c fused qkv_prep+idx_k+idx_score+blk2mask_b4+1wave_bf8_sdpa+post_gate", flush=True)
            elif PFL_QSA_OPT and not _PFL_QSA_OPT_SAID:
                _PFL_QSA_OPT_SAID = True
                print(f"[LEVER PFL_QSA_OPT active] fid={_os.environ.get('PFL_QSA_FID', 'HiFi2')} blk2mask+mean4+nlp_heads+inc_tile_kv", flush=True)
        self.reset()

    # ---------- helpers ----------
    def _const(self, key, make):
        d = QSAAttention._shared
        key = (id(self.dev),) + key                  # one set per device / mesh (the pipeline path has two devices)
        if key not in d:
            if QSAAttention._frozen and key not in QSAAttention._lazy_seen:
                QSAAttention._lazy_seen.add(key)
                print(f"[lazyalloc] QSA constant {key} built after prewarm", flush=True)
            d[key] = make()
        return d[key]

    def _zeros(self, shape):
        return self._const(("z",) + tuple(shape), lambda: ttnn.from_torch(torch.zeros(shape, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                                                           layout=ttnn.TILE_LAYOUT, device=self.dev))

    def _mask(self, S):
        nbc = S // CR

        def make():
            r = torch.arange(S).view(-1, 1); j = torch.arange(nbc).view(1, -1)
            m = torch.where(j * CR + CR - 1 <= r, 0.0, float("-inf")).view(1, 1, S, nbc).to(torch.bfloat16)
            return ttnn.from_torch(m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
        return self._const(("mask", S), make)

    def _off4(self):
        return self._const(("off4",), lambda: ttnn.from_torch(torch.arange(CR).repeat(TOPB).view(1, 1, 1, TOPB * CR).float(),
                                                              dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.dev))

    def prewarm(self, C):
        """Build the shared prefill/decode constants for chunk C now (call before the first trace capture)."""
        self._zeros([1, 32 - self.nh // self.nkv, C, HD]); self._zeros([1, 32, C, HD])
        self._zeros([1, IDXH, 31, IDXD])
        self._mask(C); self._w(C); self._w(32); self._off4()
        # 32-row pads of _prime (KV window, raw/pooled index keys) and the one-row pads of the decode attend
        self._zeros([1, 1, 32, 2 * HD]); self._zeros([1, 1, 32, IDXD])
        self._zeros([1, 32 - self.nh // self.nkv, 1, HD]); self._zeros([1, 32, 1, HD])
        if QSA_BATCH:
            for R in (2, 3, 4):
                self._zeros([1, 32 - self.nh // self.nkv, R, HD]); self._zeros([1, 32, R, HD]); self._zeros([1, IDXH, 32 - R, IDXD])

    def _qkv(self, x, cos, sin, cos128=None, sin128=None):
        """x [1,1,S,2560] -> q [1,24,S,256] (normed, rope), gate [1,1,S,6144], k [1,2,S,256], v [1,2,S,256],
        index q [1,4,S,128] (normed, rope), raw index key [1,1,S,128]."""
        c, S = self.ckc, x.shape[-2]
        if self.wqkvi is not None:                        # MK2 Q4_ATT_QKV: one matmul, the four outputs are slices
            nq, nk = self.nh * 2 * HD, self.nkv * HD
            f = self.mm(x, self.wqkvi, compute_kernel_config=c)                                # [1,1,S,QKV_PAD]
            qg = ttnn.reshape(ttnn.slice(f, [0, 0, 0, 0], [1, 1, S, nq]), (1, S, self.nh, 2 * HD))
            kf = ttnn.slice(f, [0, 0, 0, nq], [1, 1, S, nq + nk])
            vf = ttnn.slice(f, [0, 0, 0, nq + nk], [1, 1, S, nq + 2 * nk])
            qk = ttnn.slice(f, [0, 0, 0, nq + 2 * nk], [1, 1, S, nq + 2 * nk + IDXH * IDXD + IDXD])   # [1,1,S,640]
        else:
            qg = ttnn.reshape(self.mm(x, self.wq, compute_kernel_config=c), (1, S, self.nh, 2 * HD))
            kf = self.mm(x, self.wk, compute_kernel_config=c)
            vf = self.mm(x, self.wv, compute_kernel_config=c)
            qk = None
        q = ttnn.slice(qg, [0, 0, 0, 0], [1, S, self.nh, HD])
        gate = ttnn.reshape(ttnn.slice(qg, [0, 0, 0, HD], [1, S, self.nh, 2 * HD]), (1, 1, S, self.nh * HD))
        q = ttnn.transpose(ttnn.rms_norm(q, weight=self.qn, epsilon=1e-6), 1, 2)               # [1,24,S,256]
        k = ttnn.reshape(kf, (1, S, self.nkv, HD))
        k = ttnn.transpose(ttnn.rms_norm(k, weight=self.kn, epsilon=1e-6), 1, 2)               # [1,2,S,256]
        v = ttnn.transpose(ttnn.reshape(vf, (1, S, self.nkv, HD)), 1, 2)
        if cos128 is None:
            q, k = apply_rotary_pos_emb_ttnn(q, k, cos, sin)
        elif ROPE_HF and S == 1:                          # stk 3a: decode rows only (prefill and verify rows keep _rope1)
            q, k = _rope_hf_qk(q, k, cos, sin)
        elif ATT_ROPE:                                    # MK2 Q4_ATT_ROPE: q and k rope in one call
            qk2 = _rope1(ttnn.concat([q, k], dim=1), cos, sin)
            q = ttnn.slice(qk2, [0, 0, 0, 0], [1, self.nh, S, HD])
            k = ttnn.slice(qk2, [0, self.nh, 0, 0], [1, self.nh + self.nkv, S, HD])
        else:
            q, k = _rope1(q, cos, sin), _rope1(k, cos, sin)
        if qk is None:
            qk = self.mm(x, self.wi, compute_kernel_config=c)                                   # [1,1,S,640]
        qi = ttnn.reshape(ttnn.slice(qk, [0, 0, 0, 0], [1, 1, S, IDXH * IDXD]), (1, S, IDXH, IDXD))
        qi = ttnn.transpose(ttnn.rms_norm(qi, weight=self.iqn, epsilon=1e-6), 1, 2)            # [1,4,S,128]
        ki = ttnn.slice(qk, [0, 0, 0, IDXH * IDXD], [1, 1, S, (IDXH + 1) * IDXD])                # raw [1,1,S,128]
        if cos128 is None:
            qi, _ = apply_rotary_pos_emb_ttnn(qi, qi, cos, sin)
        else:
            qi = _rope1(qi, cos128, sin128)
        return q, gate, k, v, qi, ki

    def _attend(self, q, gate, idx_t, session):
        """q [1,24,S,256], indices [1,1,S,TOPK] uint32 -> o_proj output [1,1,S,2560]."""
        S = q.shape[-2]
        _t0_att = _seg_start(self.dev) if (PFL_SEG and S > 1) else 0
        outs = []
        zh = self._zeros([1, 32 - self.nh // self.nkv, S, HD])
        zv = self._zeros([1, 32, S, HD])
        fmt = ttnn.transformer.SparseKVFormat.BF16 if self.kv_fmt == "bf16" else ttnn.transformer.SparseKVFormat.FP8_E4M3
        for g in range(self.nkv):
            qg = ttnn.slice(q, [0, g * self.nh // self.nkv, 0, 0], [1, (g + 1) * self.nh // self.nkv, S, HD])
            if ATT_PAD:   # PB18 Q4_AT2: head pad + [zeros | q] pad in one op (row-major: tile pad has no front padding)
                qp = ttnn.pad(ttnn.to_layout(qg, ttnn.ROW_MAJOR_LAYOUT), padding=[(0, 0), (0, 32 - self.nh // self.nkv), (0, 0), (HD, 0)], value=0.0)
            else:
                qp = ttnn.concat([zv, ttnn.concat([qg, zh], dim=1)], dim=-1)                   # [1,32,S,512]
            o = ttnn.transformer.sparse_sdpa(ttnn.to_layout(qp, ttnn.ROW_MAJOR_LAYOUT), self.kv, idx_t, v_dim=HD,
                                             kv_format=fmt, scale=self.scale, k_chunk_size=128,
                                             cache_batch_idx=session * self.nkv + g)
            o = ttnn.to_layout(o, ttnn.TILE_LAYOUT)
            outs.append(ttnn.slice(o, [0, 0, 0, 0], [1, self.nh // self.nkv, S, HD]))
        o = ttnn.transpose(ttnn.concat(outs, dim=1), 1, 2)                                      # [1,S,24,256]
        _tg = _seg(self.dev, 'sparse_sdpa_core', _t0_att) if (PFL_SEG and S > 1) else 0
        if ATT_OUT:                                       # MK2 Q4_ATT_OUT: sigmoid of the gate fused into the multiply
            o = ttnn.multiply(ttnn.reshape(o, (1, 1, S, self.nh * HD)), gate, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
        else:
            o = ttnn.multiply(ttnn.reshape(o, (1, 1, S, self.nh * HD)), ttnn.sigmoid(gate))
        if self.wod is not None and o.shape[-2] <= 32:   # Q4_WODRAM: decode rows only (prefill keeps the interleaved copy)
            return self.wod(o)
        if PFL_SEG and S > 1:
            _tw = _seg(self.dev, 'sparse_gate', _tg)
            r_ = self.mm(o, self.wo, compute_kernel_config=self.ckc)
            _seg(self.dev, 'wo_out_proj', _tw)
            return r_
        return self.mm(o, self.wo, compute_kernel_config=self.ckc)

    def _sync_dense(self, session, end):
        """stk: rebuild this session's TILE dense K/V caches from the slab rows [0, DENSE_ROWS) after a prefill chunk
        (one copy per chunk; decode writes the dense rows itself). Chunks ending past the dense window are skipped."""
        if end > DENSE_ROWS:
            return
        ks, vs = [], []
        for g in range(self.nkv):
            r = session * self.nkv + g
            s = ttnn.to_layout(ttnn.slice(self.kv, [r, 0, 0, 0], [r + 1, 1, DENSE_ROWS, 2 * HD]), ttnn.TILE_LAYOUT)
            vs.append(ttnn.slice(s, [0, 0, 0, 0], [1, 1, DENSE_ROWS, HD]))           # slab = [V | K]
            ks.append(ttnn.slice(s, [0, 0, 0, HD], [1, 1, DENSE_ROWS, 2 * HD]))
        ttnn.copy(ttnn.concat(ks, dim=1), self.kd[session])
        ttnn.copy(ttnn.concat(vs, dim=1), self.vd[session])

    def _dense_write(self, k, v, session, curpos):
        """stk candidate 1b: write this step's K and V rows (already roped k, raw v; [1,NKV,1,HD]) into the TILE dense
        caches at the device position (paged_update_cache, trace-safe). Heads go on tile rows, padded to 32 and sharded
        one user per core as the stock op requires (qwen36 tp.py _kv_shard_cfg pattern)."""
        # k / v are [1,NKV,1,HD] (heads on dim 1); reshape (row-major order is the same) gives [1,1,NKV,HD], whose
        # TILE physical shape already has the 32-row tile the sharded update needs: no transpose, no pad.
        for cache, x in ((self.kd[session], k), (self.vd[session], v)):
            r = ttnn.to_memory_config(ttnn.reshape(x, (1, 1, self.nkv, HD)), self._dsh)
            ttnn.experimental.paged_update_cache(cache, r, update_idxs_tensor=curpos)

    def _attend_dense(self, q, gate, session, curpos):
        """stk candidate 1 (Q4_DENSE_SDPA): decode (S = 1) attention through scaled_dot_product_attention_decode over the
        TILE dense caches kd / vd (written by _dense_write every step): all 24 query heads unpadded in one call
        (the op groups them by the cache's head count: PCC 1.0 vs torch on the bench; padding to 32 breaks it).
        Output = _attend (gate and o_proj identical)."""
        assert self.kv_fmt == "bf16"
        o = ttnn.transformer.scaled_dot_product_attention_decode(
            ttnn.reshape(q, (1, 1, self.nh, HD)), self.kd[session], self.vd[session], cur_pos_tensor=curpos, scale=self.scale,
            program_config=_dense_cfg())                                         # [1,1,NH,HD]
        o = ttnn.reshape(o, (1, 1, 1, self.nh * HD))
        if ATT_OUT:                                       # Q4_ATT_OUT (3b): sigmoid fused into the gate multiply
            o = ttnn.multiply(o, gate, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
        else:
            o = ttnn.multiply(o, ttnn.sigmoid(gate))
        if self.wod is not None:
            return self.wod(o)
        return self.mm(o, self.wo, compute_kernel_config=self.ckc)

    def _write_kv_slab(self, k, v, session, start, valid_end):
        for g in range(self.nkv):
            vg = ttnn.slice(v, [0, g, 0, 0], [1, g + 1, v.shape[-2], HD])
            kg = ttnn.slice(k, [0, g, 0, 0], [1, g + 1, k.shape[-2], HD])
            slab = ttnn.to_layout(ttnn.concat([vg, kg], dim=-1), ttnn.ROW_MAJOR_LAYOUT)        # [1,1,S,512]
            if self.kv_fmt != "bf16":
                slab = ttnn.typecast(slab, self.kvdt)
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                self.kv, slab, slot_idx=session, layer_idx=g, num_layers=self.nkv, kv_actual_global=start,
                cluster_axis=self.kv_axis, valid_global=valid_end)

    def _indices_host(self, positions, blocks=None):
        """positions: query positions; blocks: [S, 512] selected block ids (long contexts) -> [1,1,S,TOPK] uint32.
        Rows that see <= 512 complete blocks attend every token 0..p; the others the selected blocks' tokens plus
        the incomplete tail. Sentinels form a contiguous tail of each row."""
        pos = np.asarray(positions, np.int64)
        S = len(pos)
        out = np.full((S, TOPK), SENT, dtype=np.uint32)
        nb = (pos + 1) // CR
        short = nb <= TOPB
        if short.any():
            cols = np.arange(TOPK)
            ps = pos[short][:, None]
            out[short] = np.where(cols[None, :] <= ps, cols[None, :], SENT).astype(np.uint32)
        if (~short).any():
            b = blocks[~short].astype(np.int64)
            tok = (b[:, :, None] * CR + np.arange(CR)).reshape(b.shape[0], -1)          # [n, 2048]
            out[~short, : tok.shape[1]] = tok
            tail = nb[~short][:, None] * CR + np.arange(CR - 1)                           # up to 3 tail tokens
            ok = tail <= pos[~short][:, None]
            out[~short, tok.shape[1]: tok.shape[1] + CR - 1] = np.where(ok, tail, SENT)
        return ttnn.from_torch(torch.from_numpy(out.view(np.int32)).view(1, 1, S, TOPK), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)

    # ---------- prefill: S rows at positions start .. start+S-1 (start % 128 == 0, S % 128 == 0) ----------
    def prefill(self, x, session, start, valid, cos, sin):
        """x [1,1,S,2560] (rows >= valid are padding), cos/sin [1,1,S,64] for the rows' positions."""
        S = x.shape[-2]
        assert start % 128 == 0 and S % 128 == 0
        if self._long_bf8 is not None:
            return self._long_bf8.prefill(x, session, start, valid, cos, sin)
        if PFL_QSA_TURBO and PFL_DENSE_ATT and self._pf_wall is not None and self.kv_fmt == "bf16" and _os.environ.get('PFL_DENSE_MODE', 'all') == 'all':
            import fl_qsa_turbo
            _dmax = int(_os.environ.get("PFL_DENSE_MAX_LK", "1000000000"))
            if start + S <= _dmax:
                out = fl_qsa_turbo.prefill_turbo(self, x, session, start, valid, cos, sin)
            else:
                out = fl_qsa_turbo.prefill_turbo_sparse(self, x, session, start, valid, cos, sin)
            if DENSE_SDPA:
                self._sync_dense(session, start + valid)
            return out
        if PFL_QSA_OPT and PFL_DENSE_ATT and self._pf_wall is not None and _os.environ.get('PFL_DENSE_MODE', 'all') == 'all':
            out = self._prefill_opt(x, session, start, valid, cos, sin)
            if DENSE_SDPA:
                self._sync_dense(session, start + valid)
            return out
        _SEG_CTX['start'] = start
        _t = _seg_start(self.dev)
        q, gate, k, v, qi, ki = self._qkv(x, cos, sin)
        _t = _seg(self.dev, 'qkv', _t)
        self._write_kv_slab(k, v, session, start, start + valid)
        _t = _seg(self.dev, 'kv_slab_write', _t)
        if DENSE_SDPA:
            self._sync_dense(session, start + valid)
        # compressed index keys of this chunk's blocks: mean of 4 raw keys, k-norm, rope at the block start
        kb = ttnn.reshape(ttnn.to_layout(ki, ttnn.ROW_MAJOR_LAYOUT), (1, S // CR, CR, IDXD))
        kb = ttnn.to_layout(kb, ttnn.TILE_LAYOUT)
        pooled = ttnn.reshape(ttnn.mean(kb, dim=2, keepdim=True), (1, 1, S // CR, IDXD))
        pooled = ttnn.rms_norm(pooled, weight=self.ikn, epsilon=1e-6)
        bc, bs = self._block_rope(start, S // CR)
        pooled, _ = apply_rotary_pos_emb_ttnn(pooled, pooled, bc, bs)
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(self.kc, pooled, slot_idx=session, layer_idx=0,
                                                                  num_layers=1, kv_actual_global=start // CR,
                                                                  cluster_axis=self.kv_axis)
        _t = _seg(self.dev, 'indexer_keys', _t)
        positions = list(range(start, start + S))
        nb_end = (start + S) // CR
        if nb_end <= TOPB and PFL_SKIP_CAUSAL_IDX and PFL_DENSE_ATT and _os.environ.get('PFL_DENSE_MODE', 'all') in ('all', 'causal'):
            idx_t = None                # causal chunk, dense attention: the mask is the causal triangle; idx is not read
        elif nb_end <= TOPB:                                                 # every row sees <= 512 blocks
            idx_t = self._indices_host(positions)
        elif DEVIDX and DEVIDX_MIXED and start < TOPB * CR + CR - 1 < start + S:
            # first chunk(s): rows before position 2048 are short rows (all tokens 0..p): a constant per (start, rows),
            # built on the host once and reused by every layer; rows from 2048 on use the on-card expansion
            r0 = TOPB * CR + CR - 1 - start           # short rows: (p + 1) // 4 <= 512, i.e. p <= 2050 (row-major: any row)
            kshort = (start, r0)
            cache = QSAAttention._short_idx_shared          # a pure function of the positions: one copy for all layers
            if kshort not in cache:
                cache[kshort] = self._indices_host(positions[:r0])
            self._want_dev_blocks = True
            tb = self._topk_blocks(qi, session, start, S, nb_end)
            self._want_dev_blocks = False
            full = self._indices_dev(tb, positions)
            idx_t = ttnn.concat([cache[kshort], ttnn.slice(full, [0, 0, r0, 0], [1, 1, S, TOPK])], dim=2)
        elif DEVIDX and (start + 1) // CR > TOPB:                                # every row sees > 512 blocks
            self._want_dev_blocks = True
            tb = self._topk_blocks(qi, session, start, S, nb_end)
            self._want_dev_blocks = False
            idx_t = self._indices_dev(tb, positions)
        else:
            blocks = self._topk_blocks(qi, session, start, S, nb_end)
            idx_t = self._indices_host(positions, blocks)
        _eps = float(_os.environ.get('PFL_NOISE_EPS', '0'))   # null experiment: random relative noise on the QSA output
        _mode = _os.environ.get('PFL_DENSE_MODE', 'all')   # debug: 'causal' = only chunks within budget, 'masked' = only later chunks
        _is_causal = nb_end <= TOPB
        _t = _seg(self.dev, 'indexer_topk_and_index', _t)
        if PFL_DENSE_ATT and (_mode == 'all' or (_mode == 'causal' and _is_causal) or (_mode == 'masked' and not _is_causal)):
            out = self._attend_prefill_dense(q, gate, idx_t, session, start, S, causal=_is_causal)
        else:
            out = self._attend(q, gate, idx_t, session)
        _t = _seg(self.dev, 'attend_total', _t)
        if _eps > 0:
            out = ttnn.multiply(out, ttnn.add(ttnn.rand(out.shape, dtype=ttnn.bfloat16, device=self.dev, low=-1.7320508 * _eps, high=1.7320508 * _eps), 1.0))
        self._prime(k, v, ki, pooled, session, start, start + valid)
        _t = _seg(self.dev, 'prime', _t)
        self.pos[session] = start + valid
        return out

    def _prefill_opt(self, x, session, start, valid, cos, sin):
        """p3_qsa fast prefill path (opt-in PFL_QSA_OPT=1): fused QKV+gate+indexer 2D-mcast matmul,
        nlp_create_qkv_heads, partial rotary_embedding_hf, mean4_tile_dm, blk2mask_dm, incremental TILE KV,
        and 8x8 q256/k128 HiFi2 SDPA (pure causal on chunk 0). Decode KV/windows remain 100% compatible."""
        import fl_qsa_pf as pf
        S = int(x.shape[-2])
        H_ = int(x.shape[-1])
        _SEG_CTX['start'] = start
        _t = _seg_start(self.dev)

        # 1. Fused QKV + gate + indexer matmul + tile-native head split + norm + partial RoPE
        ck = pf.ck_pf(self.dev)
        N_all = int(self._pf_wall.shape[-1])
        f = ttnn.matmul(x, self._pf_wall, program_config=pf.cfg2d(self.dev, S, H_, N_all, bw=8), compute_kernel_config=ck)
        nqkv = (self.nh + 2 * self.nkv) * HD
        ng = self.nh * HD
        nqi = IDXH * IDXD
        qkv_sl = ttnn.slice(f, [0, 0, 0, 0], [1, 1, S, nqkv])
        gate = ttnn.slice(f, [0, 0, 0, nqkv], [1, 1, S, nqkv + ng])
        qi_sl = ttnn.slice(f, [0, 0, 0, nqkv + ng], [1, 1, S, nqkv + ng + nqi])
        ki = ttnn.slice(f, [0, 0, 0, nqkv + ng + nqi], [1, 1, S, nqkv + ng + nqi + IDXD])
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv_sl, num_heads=self.nh, num_kv_heads=self.nkv, transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        q = ttnn.rms_norm(q, weight=self.qn, epsilon=1e-6)
        k = ttnn.rms_norm(k, weight=self.kn, epsilon=1e-6)
        qk = pf.partial_rope_hf(ttnn.concat([q, k], dim=1), cos, sin, rot=ROT)
        q = ttnn.slice(qk, [0, 0, 0, 0], [1, self.nh, S, HD])
        k = ttnn.slice(qk, [0, self.nh, 0, 0], [1, self.nh + self.nkv, S, HD])
        qi, _, _ = ttnn.experimental.nlp_create_qkv_heads(
            qi_sl, num_heads=IDXH, num_kv_heads=0, transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        qi = pf.partial_rope_hf(ttnn.rms_norm(qi, weight=self.iqn, epsilon=1e-6), cos, sin, rot=ROT)
        _t = _seg(self.dev, 'qkv', _t)

        # 2. Write RM KV slab for decode compatibility (1 fused concat + to_layout RM across KV heads)
        vk_rm = ttnn.to_layout(ttnn.concat([v, k], dim=-1), ttnn.ROW_MAJOR_LAYOUT)
        if self.kv_fmt != "bf16":
            vk_rm = ttnn.typecast(vk_rm, self.kvdt)
        for g in range(self.nkv):
            slab = ttnn.slice(vk_rm, [0, g, 0, 0], [1, g + 1, S, 2 * HD])
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                self.kv, slab, slot_idx=session, layer_idx=g, num_layers=self.nkv, kv_actual_global=start,
                cluster_axis=self.kv_axis, valid_global=start + valid,
            )
        if start == 0:
            self._pf_ks[session] = [k]
            self._pf_vs[session] = [v]
        else:
            self._pf_ks[session].append(k)
            self._pf_vs[session].append(v)
        _t = _seg(self.dev, 'kv_slab_write', _t)

        # 3. Compressed indexer keys via custom mean4_tile_dm + cached block RoPE + rotary_embedding_hf
        pooled = pf.mean4_tile(self.dev, ki)
        pooled = ttnn.rms_norm(pooled, weight=self.ikn, epsilon=1e-6)
        bc, bs = self._const(("brope", start, S // CR), lambda: self._block_rope(start, S // CR))
        pooled = pf.partial_rope_hf(pooled, bc, bs, rot=ROT)
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            self.kc, pooled, slot_idx=session, layer_idx=0, num_layers=1,
            kv_actual_global=start // CR, cluster_axis=self.kv_axis,
        )
        _t = _seg(self.dev, 'indexer_keys', _t)

        # 4 & 5. Indexer top-k + Dense SDPA (with optional PFL_QSA_SPLIT=1 sub-chunking for S > 2048!)
        _t_att = _t
        if len(self._pf_ks[session]) == 1:
            K, V = k, v
        else:
            K = ttnn.concat(self._pf_ks[session], dim=2)
            V = ttnn.concat(self._pf_vs[session], dim=2)
        _t = _seg(self.dev, 'dense_prefix_kv', _t)

        sdpa_pc, sdpa_ck = pf.sdpa_cfg_pf(self.dev)
        B_sub = TOPB * CR  # 2048
        if _os.environ.get("PFL_QSA_SPLIT", "0") == "1" and S > B_sub and (S % B_sub == 0):
            o_parts = []
            for off in range(0, S, B_sub):
                st_sub = start + off
                end_sub = st_sub + B_sub
                nb_sub = end_sub // CR
                q_sub = ttnn.slice(q, [0, 0, off, 0], [1, self.nh, off + B_sub, HD])
                K_sub = K if end_sub == start + S else ttnn.slice(K, [0, 0, 0, 0], [1, self.nkv, end_sub, HD])
                V_sub = V if end_sub == start + S else ttnn.slice(V, [0, 0, 0, 0], [1, self.nkv, end_sub, HD])
                if nb_sub <= TOPB:
                    o_sub = ttnn.transformer.scaled_dot_product_attention(
                        q_sub, K_sub, V_sub, is_causal=True, scale=self.scale, program_config=sdpa_pc, compute_kernel_config=sdpa_ck,
                    )
                else:
                    qi_sub = ttnn.slice(qi, [0, 0, off, 0], [1, IDXH, off + B_sub, IDXD])
                    self._want_dev_blocks = True
                    tb_sub = self._topk_blocks(qi_sub, session, st_sub, B_sub, nb_sub)
                    self._want_dev_blocks = False
                    mask_sub = pf.blk2mask(self.dev, tb_sub, st_sub, end_sub, topb=TOPB)
                    o_sub = ttnn.transformer.scaled_dot_product_attention(
                        q_sub, K_sub, V_sub, attn_mask=mask_sub, is_causal=False, scale=self.scale, program_config=sdpa_pc, compute_kernel_config=sdpa_ck,
                    )
                o_parts.append(o_sub)
            o = ttnn.concat(o_parts, dim=2)
        else:
            nb_end = (start + S) // CR
            is_causal = nb_end <= TOPB
            if is_causal:
                tb = None
            else:
                self._want_dev_blocks = True
                tb = self._topk_blocks(qi, session, start, S, nb_end)
                self._want_dev_blocks = False
            _t = _seg(self.dev, 'indexer_topk_and_index', _t)

            mask = None if is_causal else pf.blk2mask(self.dev, tb, start, start + S, topb=TOPB)
            _t = _seg(self.dev, 'dense_mask_build', _t)

            if is_causal:
                o = ttnn.transformer.scaled_dot_product_attention(
                    q, K, V, is_causal=True, scale=self.scale, program_config=sdpa_pc, compute_kernel_config=sdpa_ck,
                )
            else:
                o = ttnn.transformer.scaled_dot_product_attention(
                    q, K, V, attn_mask=mask, is_causal=False, scale=self.scale, program_config=sdpa_pc, compute_kernel_config=sdpa_ck,
                )
        _t = _seg(self.dev, 'dense_sdpa', _t)

        o = ttnn.experimental.nlp_concat_heads(o)
        o = ttnn.multiply(o, gate, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
        _t = _seg(self.dev, 'dense_gate', _t)

        out = ttnn.matmul(
            o, self.wo,
            program_config=pf.cfg2d(self.dev, S, int(o.shape[-1]), int(self.wo.shape[-1]), bw=4),
            compute_kernel_config=ck,
        )
        _t = _seg(self.dev, 'wo_out_proj', _t)
        _seg(self.dev, 'attend_total', _t_att)

        # 6. Fast decode window priming (zero full-chunk pad32 on full chunks)
        self._prime_opt(k, v, ki, pooled, session, start, start + valid)
        _t = _seg(self.dev, 'prime', _t)
        self.pos[session] = start + valid
        return out

    def _prime_opt(self, k, v, ki, pooled, session, start, P):
        S = int(k.shape[-2])
        off = (P - P % 32) - start
        if off == S:
            z512 = self._zeros([1, 1, 32, 2 * HD])
            for g in range(self.nkv):
                ttnn.copy(z512, self.win[session * self.nkv + g])
            if ATT_WIN:
                ttnn.copy(self._zeros([1, self.nkv, 32, 2 * HD]), self.win2[session])
        else:
            take = min(32, S - off)
            for g in range(self.nkv):
                vg = ttnn.slice(v, [0, g, off, 0], [1, g + 1, off + take, HD])
                kg = ttnn.slice(k, [0, g, off, 0], [1, g + 1, off + take, HD])
                sl = ttnn.concat([vg, kg], dim=-1)
                if take < 32:
                    sl = ttnn.slice(self._pad32(sl), [0, 0, 0, 0], [1, 1, 32, 2 * HD])
                ttnn.copy(sl, self.win[session * self.nkv + g])
            self._win2_sync(session)

        j0 = P // CR
        offk = (j0 - j0 % 32) - start // CR
        Sp = int(pooled.shape[-2])
        z128 = self._zeros([1, 1, 32, IDXD])
        if offk == Sp:
            ttnn.copy(z128, self.kcw[session])
        else:
            take = min(32, Sp - offk)
            sl = ttnn.slice(pooled, [0, 0, offk, 0], [1, 1, offk + take, IDXD])
            if take < 32:
                sl = ttnn.slice(self._pad32(sl), [0, 0, 0, 0], [1, 1, 32, IDXD])
            ttnn.copy(sl, self.kcw[session])

        rr = P % CR
        o2 = P - rr - start
        if o2 == S:
            ttnn.copy(z128, self.ring[session])
        else:
            take = min(32, S - o2)
            sl = ttnn.slice(ki, [0, 0, o2, 0], [1, 1, o2 + take, IDXD])
            if take < 32:
                sl = ttnn.slice(self._pad32(sl), [0, 0, 0, 0], [1, 1, 32, IDXD])
            ttnn.copy(sl, self.ring[session])

    def _prefill_mask(self, idx_t, start, S, Lk, causal):
        """additive mask [1, 1, S, Lk] bf16: 0 where the row may attend, -1e9 elsewhere."""
        if causal:
            key = (start, S, Lk)
            if key not in _PF_MASK:
                pos = torch.arange(start, start + S).view(S, 1)
                kk = torch.arange(Lk).view(1, Lk)
                _PF_MASK[key] = ttnn.from_torch(torch.where(kk <= pos, 0.0, -1e9).view(1, 1, S, Lk).to(torch.bfloat16),
                                                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev,
                                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
            return _PF_MASK[key]
        if PFL_BLOCKMASK:
            mb = self._prefill_mask_blocks(idx_t, start, S, Lk)
            if _os.environ.get('PFL_BM_CHECK') == '1' and _PF_DBG.get(('bm', start), 0) < 2:
                _PF_DBG[('bm', start)] = _PF_DBG.get(('bm', start), 0) + 1
                idx_f = ttnn.clamp(ttnn.typecast(idx_t, ttnn.float32), min=0.0, max=float(Lk))
                idx_i = ttnn.typecast(idx_f, ttnn.uint32)
                sel_tok = ttnn.slice(ttnn.scatter(self._zeros_pf(S, Lk + 1), dim=-1, index=idx_i, src=self._ones_pf(S, TOPK)), [0, 0, 0, 0], [1, 1, S, Lk])
                mt = ttnn.multiply(ttnn.subtract(sel_tok, 1.0), 1e9)
                a_ = ttnn.to_torch(mt).float().reshape(-1); b_ = ttnn.to_torch(mb).float().reshape(-1)
                allow_a, allow_b = a_ > -5e8, b_ > -5e8
                print(f'[bm-check] start {start} Lk {Lk} allowed-state mismatches {int((allow_a != allow_b).sum())} '
                      f'allowed(token) {int(allow_a.sum())} allowed(block) {int(allow_b.sum())} of {a_.numel()}; '
                      f'raw value diffs {int((a_ != b_).sum())}', flush=True)
            return mb
        # the real selection: token ids of each row's sparse index row; sentinels (and anything >= Lk) go to a dummy column
        idx_f = ttnn.clamp(ttnn.typecast(idx_t, ttnn.float32), min=0.0, max=float(Lk))
        idx_i = ttnn.typecast(idx_f, ttnn.uint32)
        zeros = self._zeros_pf(S, Lk + 1)
        ones = self._ones_pf(S, TOPK)
        sel = ttnn.scatter(zeros, dim=-1, index=idx_i, src=ones)
        sel = ttnn.slice(sel, [0, 0, 0, 0], [1, 1, S, Lk])
        return ttnn.multiply(ttnn.subtract(sel, 1.0), 1e9)

    def _prefill_mask_blocks(self, idx_t, start, S, Lk):
        """Block-level selection mask (PFL_BLOCKMASK): the first 2048 index entries are 512 blocks x 4 consecutive tokens,
        the last 128 are tail tokens. Scatter 512 block ids per row (not 2176 token ids), expand x4, add the tails, and
        AND with the causal mask: short rows (contiguous arange index rows) are exact too, because tokens past the query
        are removed by the causal term. Returns the same additive mask as the token-level path."""
        nb = Lk // CR
        idx_f = ttnn.clamp(ttnn.typecast(idx_t, ttnn.float32), min=0.0, max=float(Lk))
        blk_e = ttnn.reshape(ttnn.slice(idx_f, [0, 0, 0, 0], [1, 1, S, TOPB * CR]), (1, 1, S * TOPB, CR))
        blk_e = ttnn.reshape(ttnn.slice(blk_e, [0, 0, 0, 0], [1, 1, S * TOPB, 1]), (1, 1, S, TOPB))
        blk_i = ttnn.typecast(ttnn.multiply(blk_e, 0.25), ttnn.uint32)                    # block ids; sentinel -> nb
        sel_b = ttnn.scatter(self._zeros_pf(S, nb + 1), dim=-1, index=blk_i, src=self._ones_pf(S, TOPB))
        sel_b = ttnn.slice(sel_b, [0, 0, 0, 0], [1, 1, S, nb])
        sel_b = ttnn.repeat_interleave(sel_b, CR, dim=-1)                                  # [S, Lk]
        tail_i = ttnn.typecast(ttnn.slice(idx_f, [0, 0, 0, TOPB * CR], [1, 1, S, TOPK]), ttnn.uint32)
        sel_t = ttnn.scatter(self._zeros_pf(S, Lk + 1), dim=-1, index=tail_i, src=self._ones_pf(S, TOPK - TOPB * CR))
        sel_t = ttnn.slice(sel_t, [0, 0, 0, 0], [1, 1, S, Lk])
        sel = ttnn.clamp(ttnn.add(sel_b, sel_t), min=0.0, max=1.0)
        # additive: (sel - 1) * 1e9 plus the causal additive mask (0 / -1e9): allowed = sel and causal
        causal = self._prefill_mask(None, start, S, Lk, True)
        return ttnn.add(ttnn.multiply(ttnn.subtract(sel, 1.0), 1e9), causal)

    def _zeros_pf(self, S, W):
        # cached per shape: a fresh 33 MB fill per call cost ~25 ms per call in the model (PFL_SEG, dense_mask_build)
        k = ('z', S, W)
        if k not in _PF_MASK:
            _PF_MASK[k] = ttnn.zeros([1, 1, S, W], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
        return _PF_MASK[k]

    def _ones_pf(self, S, W):
        k = ('o', S, W)
        if k not in _PF_MASK:
            _PF_MASK[k] = ttnn.ones([1, 1, S, W], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
        return _PF_MASK[k]

    def _attend_prefill_dense(self, q, gate, idx_t, session, start, S, causal):
        """q [1, NH, S, HD] (post rope), gate [1, 1, S, NH*HD], idx_t [1, 1, S, TOPK] -> o_proj output [1, 1, S, H]."""
        Lk = start + S
        r0 = session * self.nkv
        _t = _seg_start(self.dev)
        ks, vs = [], []
        for g in range(self.nkv):
            sl = ttnn.to_layout(ttnn.slice(self.kv, [r0 + g, 0, 0, 0], [r0 + g + 1, 1, Lk, 2 * HD]), ttnn.TILE_LAYOUT)
            vs.append(ttnn.slice(sl, [0, 0, 0, 0], [1, 1, Lk, HD]))          # slab = [V | K]
            ks.append(ttnn.slice(sl, [0, 0, 0, HD], [1, 1, Lk, 2 * HD]))
        K = ttnn.concat(ks, dim=1)
        V = ttnn.concat(vs, dim=1)
        _t = _seg(self.dev, 'dense_prefix_kv', _t)
        mask = self._prefill_mask(idx_t, start, S, Lk, causal)
        _t = _seg(self.dev, 'dense_mask_build', _t)
        o = ttnn.transformer.scaled_dot_product_attention(q, K, V, attn_mask=mask, is_causal=False, scale=self.scale,
                                                          program_config=_pf_cfg())            # [1, NH, S, HD]
        if _os.environ.get('PFL_DENSE_DBG') == '1' and _PF_DBG.get(('n', start), 0) < 3:
            _PF_DBG[('n', start)] = _PF_DBG.get(('n', start), 0) + 1
            mt = ttnn.to_torch(mask).float().reshape(S, Lk)
            it = ttnn.to_torch(idx_t).reshape(S, -1).to(torch.int64)
            ones_mask = (mt == 0).sum(-1)
            valid = ((it >= 0) & (it < Lk)).sum(-1)
            uniq = torch.tensor([len(set(r[(r >= 0) & (r < Lk)].tolist())) for r in it[:64]])
            print(f'[dbg] start {start} Lk {Lk} rows: mask ones {ones_mask[:4].tolist()} idx valid {valid[:4].tolist()} '
                  f'unique-valid {uniq[:4].tolist()} mask-ones==unique {bool((ones_mask[:64] == uniq).all())} '
                  f'idx row0 head {it[0,:6].tolist()} sentinel-count {int((it[0] >= Lk).sum())}', flush=True)
            so = self._attend(q, gate, idx_t, session)
            do = ttnn.reshape(ttnn.transpose(o, 1, 2), (1, 1, S, self.nh * HD))
            do = ttnn.multiply(do, ttnn.sigmoid(gate)) if not ATT_OUT else do
            do = self.mm(do, self.wo, compute_kernel_config=self.ckc) if not ATT_OUT else do
            a = ttnn.to_torch(so).float().reshape(-1); bb = ttnn.to_torch(do).float().reshape(-1)
            print(f'[dbg] start {start} causal {causal} PCC {float(((a-a.mean())*(bb-bb.mean())).sum()/((a-a.mean()).norm()*(bb-bb.mean()).norm())):.6f} '
                  f'norm ratio dense/sparse {float(bb.norm()/a.norm()):.5f} max|diff|/max|sparse| {float((a-bb).abs().max()/a.abs().max()):.5f} '
                  f'rel L2 {float((a-bb).norm()/a.norm()):.5f}', flush=True)
        _t = _seg(self.dev, 'dense_sdpa', _t)
        o = ttnn.reshape(ttnn.transpose(o, 1, 2), (1, 1, S, self.nh * HD))
        if ATT_OUT:
            o = ttnn.multiply(o, gate, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
        else:
            o = ttnn.multiply(o, ttnn.sigmoid(gate))
        _t = _seg(self.dev, 'dense_gate', _t)
        r_ = self.mm(o, self.wo, compute_kernel_config=self.ckc)
        _seg(self.dev, 'wo_out_proj', _t)
        return r_

    def _pad32(self, t):
        return ttnn.concat([t, self._zeros([1, t.shape[1], 32, t.shape[-1]])], dim=2)

    def _prime(self, k, v, ki, pooled, session, start, P):
        """After a prefill chunk ending at position P: load the decode windows (32-row KV window, compressed-key
        window, raw-key ring) with the rows of the blocks that P falls into."""
        off = (P - P % 32) - start
        for g in range(self.nkv):
            vg = ttnn.slice(v, [0, g, 0, 0], [1, g + 1, v.shape[-2], HD])
            kg = ttnn.slice(k, [0, g, 0, 0], [1, g + 1, k.shape[-2], HD])
            pk = self._pad32(ttnn.concat([vg, kg], dim=-1))
            ttnn.copy(ttnn.slice(pk, [0, 0, off, 0], [1, 1, off + 32, 2 * HD]), self.win[session * self.nkv + g])
        j0 = P // CR
        offk = (j0 - j0 % 32) - start // CR
        pp = self._pad32(pooled)
        ttnn.copy(ttnn.slice(pp, [0, 0, offk, 0], [1, 1, offk + 32, IDXD]), self.kcw[session])
        rr = P % CR
        kr = self._pad32(ki)
        o2 = P - rr - start
        ttnn.copy(ttnn.slice(kr, [0, 0, o2, 0], [1, 1, o2 + 32, IDXD]), self.ring[session])

        self._win2_sync(session)

    def _win2_sync(self, session):
        """pb50 Q4_ATTWIN: the per-head windows loaded by _prime -> the fused window tensor."""
        if ATT_WIN:
            ttnn.copy(ttnn.concat([self.win[session * self.nkv + g] for g in range(self.nkv)], dim=1), self.win2[session])

    def _block_rope(self, start, nblk):
        p = torch.arange(nblk) * CR + start
        cos, sin = self.rope_tab
        c = cos[p].view(1, 1, nblk, -1).to(torch.bfloat16)
        s = sin[p].view(1, 1, nblk, -1).to(torch.bfloat16)
        return (ttnn.from_torch(c, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev),
                ttnn.from_torch(s, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev))

    def _topk_blocks(self, qi, session, start, S, nb_end):
        """Scores over all blocks < nb_end with block causality per row (block j visible to the row at position p
        iff 4j + 3 <= p), top-512 per row, on the card. Returns [S, 512] numpy block ids (sentinels for rows that
        see fewer than 512 blocks; those rows use the all-tokens path)."""
        sc = ttnn.experimental.indexer_score_dsa(qi, self.kc, self._w(S), chunk_start_idx=nb_end,
                                                  cache_batch_idx=session)                     # [1,1,S,T_k] RM
        if sc.dtype != ttnn.bfloat16:
            sc = ttnn.typecast(sc, ttnn.bfloat16)
        # in-chunk block causality: columns [start/4, start/4 + S/4) get a constant -inf/0 mask
        nb0, nbc = start // CR, S // CR
        reg = ttnn.to_layout(ttnn.slice(sc, [0, 0, 0, nb0], [1, 1, S, nb0 + nbc]), ttnn.TILE_LAYOUT)
        reg = ttnn.to_layout(ttnn.add(reg, self._mask(S)), ttnn.ROW_MAJOR_LAYOUT)
        ttnn.experimental.slice_write(reg, sc, [0, 0, 0, nb0], [1, 1, S, nb0 + nbc], [1, 1, 1, 1])
        tb = ttnn.experimental.topk_large_indices(sc, k=TOPB, valid_length=nb_end)
        if getattr(self, "_want_dev_blocks", False):
            return tb
        return self._host(tb).to(torch.int64).numpy().reshape(S, TOPB)

    def _indices_dev(self, tb, positions):
        """On-card block -> token expansion for chunks whose rows all see > 512 blocks: [S,512] block ids (uint32,
        on the card) -> [1,1,S,TOPK] = 4b + 0..3 (2048 tokens), the incomplete tail (<= 3 tokens) and sentinels.
        Exact: ids < 2^24 survive the fp32 round trip. Saves the [S,512] read and the [S,2176] upload per layer."""
        S = len(positions)
        key = (positions[0], S)
        if getattr(self, "_tp_key", None) != key:
            if getattr(self, "_tp", None) is not None:
                ttnn.deallocate(self._tp)
            pos = np.asarray(positions, np.int64)
            nb = (pos + 1) // CR
            tail = nb[:, None] * CR + np.arange(CR - 1)
            tp = np.full((S, TOPK - TOPB * CR), SENT, np.uint32)
            tp[:, : CR - 1] = np.where(tail <= pos[:, None], tail, SENT)
            self._tp = ttnn.from_torch(torch.from_numpy(tp.view(np.int32)).view(1, 1, S, -1), dtype=ttnn.uint32,
                                       layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
            self._tp_key = key
        f = ttnn.multiply(ttnn.typecast(ttnn.to_layout(tb, ttnn.TILE_LAYOUT), ttnn.float32), float(CR))
        f = ttnn.add(ttnn.repeat_interleave(f, CR, dim=-1), self._off4())
        tok = ttnn.to_layout(ttnn.typecast(f, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
        return ttnn.concat([tok, self._tp], dim=-1)

    def _w(self, S):
        return self._const(("w", S), lambda: ttnn.from_torch(torch.full((1, 1, S, IDXH), 1 / math.sqrt(IDXD), dtype=torch.bfloat16),
                                              dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev))

    # ---------- decode: one token at position p ----------
    def _win_fused(self, k, v, session, inv, oh, slot, kvbase):
        """pb50 Q4_ATTWIN: the KV row of every head blended into the fused window in one pass, then one slab write per head."""
        row = ttnn.concat([v, k], dim=-1)                                    # [1,nkv,1,512]
        W = self.win2[session]
        ttnn.copy(_fma(ttnn.multiply(W, inv), row, oh), W)
        for g in range(self.nkv):
            slab = ttnn.to_layout(ttnn.slice(W, [0, g, 0, 0], [1, g + 1, 32, 2 * HD]), ttnn.ROW_MAJOR_LAYOUT)
            if self.kv_fmt != "bf16":
                slab = ttnn.typecast(slab, self.kvdt)
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(self.kv, slab, slot_idx=slot, layer_idx=g,
                num_layers=self.nkv, kv_actual_global=kvbase, cluster_axis=self.kv_axis)

    def decode(self, x, session, p, cos, sin):
        if DENSE_SDPA:
            raise NotImplementedError("Q4_DENSE_SDPA: this path does not write the dense K/V caches yet")
        """x [1,1,1,2560]; cos/sin [1,1,1,64] for position p. Host-driven version (eager)."""
        q, gate, k, v, qi, ki = self._qkv(x, cos, sin)
        r = p % 32
        oh = torch.zeros(1, 1, 32, 1, dtype=torch.bfloat16); oh[0, 0, r, 0] = 1
        oh_t = ttnn.from_torch(oh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
        inv = ttnn.from_torch(1 - oh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
        base = p - r
        if ATT_WIN:
            self._win_fused(k, v, session, inv, oh_t, session, base)
        for g in (range(self.nkv) if not ATT_WIN else ()):
            row = ttnn.concat([ttnn.slice(v, [0, g, 0, 0], [1, g + 1, 1, HD]), ttnn.slice(k, [0, g, 0, 0], [1, g + 1, 1, HD])], dim=-1)
            w = self.win[session * self.nkv + g]
            nw = ttnn.add(ttnn.multiply(w, inv), ttnn.multiply(row, oh_t))
            ttnn.copy(nw, w)
            slab = ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT)
            if self.kv_fmt != "bf16":
                slab = ttnn.typecast(slab, self.kvdt)
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                self.kv, slab, slot_idx=session, layer_idx=g, num_layers=self.nkv, kv_actual_global=base, cluster_axis=self.kv_axis)
        # raw index key ring (row p % 4) -> compressed key of the current block (complete when p % 4 == 3)
        rr = p % CR
        ohr = torch.zeros(1, 1, 32, 1, dtype=torch.bfloat16); ohr[0, 0, rr, 0] = 1
        ring = self.ring[session]
        nr = ttnn.add(ttnn.multiply(ring, ttnn.from_torch(1 - ohr, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)),
                      ttnn.multiply(ki, ttnn.from_torch(ohr, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)))
        ttnn.copy(nr, ring)
        if rr == CR - 1:
            j = p // CR
            pooled = ttnn.mean(ttnn.slice(ring, [0, 0, 0, 0], [1, 1, CR, IDXD]), dim=2, keepdim=True)
            pooled = ttnn.rms_norm(pooled, weight=self.ikn, epsilon=1e-6)
            bc, bs = self._block_rope(j * CR, 1)
            pooled, _ = apply_rotary_pos_emb_ttnn(pooled, pooled, bc, bs)
            jr = j % 32
            ohk = torch.zeros(1, 1, 32, 1, dtype=torch.bfloat16); ohk[0, 0, jr, 0] = 1
            kw = self.kcw[session]
            nk = ttnn.add(ttnn.multiply(kw, ttnn.from_torch(1 - ohk, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)),
                          ttnn.multiply(pooled, ttnn.from_torch(ohk, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)))
            ttnn.copy(nk, kw)
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(self.kc, kw, slot_idx=session, layer_idx=0,
                                                                      num_layers=1, kv_actual_global=j - jr,
                                                                      cluster_axis=self.kv_axis)
        nb = (p + 1) // CR
        if nb <= TOPB:
            idx_t = self._indices_host([p])
        else:
            qi1 = ttnn.concat([qi, self._zeros([1, IDXH, 31, IDXD])], dim=2)          # the op needs Sq % 32 == 0
            sc = ttnn.experimental.indexer_score_dsa(qi1, self.kc, self._w(32), chunk_start_idx=(getattr(self, '_score_nb_override', None) or (self.nb + self.kpad - 32)),
                                                      cache_batch_idx=session)
            if sc.dtype != ttnn.bfloat16:
                sc = ttnn.typecast(sc, ttnn.bfloat16)
            tb = ttnn.experimental.topk_large_indices(sc, k=TOPB, valid_length=nb)
            blocks = self._host(tb).to(torch.int64).numpy().reshape(-1, TOPB)[:1]
            idx_t = self._indices_host([p], blocks)
        out = self._attend(q, gate, idx_t, session)
        self.pos[session] = p + 1
        return out

    # ---------- trace-friendly decode: every per-step value lives in persistent buffers (QSAStep) ----------
    def decode_part1(self, x, session, step, long_ctx):
        """KV row, raw-key ring and compressed-key window updates (unconditional: an incomplete block's compressed key
        is written too, excluded by valid_length, and rewritten when the block completes). Long contexts also score
        and select blocks on the card; returns (q, gate, block ids tensor or None)."""
        st = step.views_for(long_ctx)
        q, gate, k, v, qi, ki = self._qkv(x, st.cos, st.sin, st.cos128, st.sin128)
        if DENSE_SDPA and not long_ctx:          # short steps only: past the budget the dense cache is not read or written
            self._dense_write(k, v, session, step.curpos)
        if self._atrw:
            self.atrw["kv"][session](k, v, st.meta)
        elif ATT_WIN:
            self._win_fused(k, v, session, st.inv_kv, st.oh_kv, st.slot[session], st.kvbase)
        for g in (range(self.nkv) if not (ATT_WIN or self._atrw) else ()):
            row = ttnn.concat([ttnn.slice(v, [0, g, 0, 0], [1, g + 1, 1, HD]), ttnn.slice(k, [0, g, 0, 0], [1, g + 1, 1, HD])], dim=-1)
            w = self.win[session * self.nkv + g]
            ttnn.copy(_fma(ttnn.multiply(w, st.inv_kv), row, st.oh_kv), w)
            slab = ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT)
            if self.kv_fmt != "bf16":
                slab = ttnn.typecast(slab, self.kvdt)
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(self.kv, slab, st.slot[session], st.kvbase, layer_idx=g,
                                                                      num_layers=self.nkv, cluster_axis=self.kv_axis)
        ring = self.ring[session]
        if self._atrw:
            self.atrw["ring"][session](ki, st.meta)
        else:
            ttnn.copy(_fma(ttnn.multiply(ring, st.inv_ring), ki, st.oh_ring), ring)
        pooled = ttnn.mean(ttnn.slice(ring, [0, 0, 0, 0], [1, 1, CR, IDXD]), dim=2, keepdim=True)
        pooled = ttnn.rms_norm(pooled, weight=self.ikn, epsilon=1e-6)
        pooled = _rope1(pooled, st.bcos, st.bsin) if ROPE_FAST else apply_rotary_pos_emb_ttnn(pooled, pooled, st.bcos, st.bsin)[0]
        if self._atrw:
            self.atrw["kc"](pooled, st.meta)
        else:
            kw = self.kcw[session]
            ttnn.copy(_fma(ttnn.multiply(kw, st.inv_kc), pooled, st.oh_kc), kw)
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(self.kc, kw, st.slot[session], st.kcbase, layer_idx=0,
                                                                      num_layers=1, cluster_axis=self.kv_axis)
        tb = None
        if long_ctx:
            qi1 = ttnn.concat([qi, self._zeros([1, IDXH, 31, IDXD])], dim=2)
            sc = ttnn.experimental.indexer_score_dsa(qi1, self.kc, self._w(32), chunk_start_idx=(getattr(self, '_score_nb_override', None) or (self.nb + self.kpad - 32)),
                                                      cache_batch_idx=session)
            if sc.dtype != ttnn.bfloat16:
                sc = ttnn.typecast(sc, ttnn.bfloat16)
            tb = ttnn.experimental.topk_large_indices(sc, k=TOPB, valid_length_tensor=st.vlen)
        return q, gate, tb

    def _windows(self, k, v, ki, session, st):
        """decode_part1's state updates for one row (k / v [1,2,1,HD], ki [1,1,1,IDXD]; st = step views)."""
        if self._atrw:
            self.atrw["kv"][session](k, v, st.meta)
        elif ATT_WIN:
            self._win_fused(k, v, session, st.inv_kv, st.oh_kv, st.slot[session], st.kvbase)
        for g in (range(self.nkv) if not (ATT_WIN or self._atrw) else ()):
            row = ttnn.concat([ttnn.slice(v, [0, g, 0, 0], [1, g + 1, 1, HD]), ttnn.slice(k, [0, g, 0, 0], [1, g + 1, 1, HD])], dim=-1)
            w = self.win[session * self.nkv + g]
            ttnn.copy(_fma(ttnn.multiply(w, st.inv_kv), row, st.oh_kv), w)
            slab = ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT)
            if self.kv_fmt != "bf16":
                slab = ttnn.typecast(slab, self.kvdt)
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(self.kv, slab, st.slot[session], st.kvbase, layer_idx=g,
                                                                      num_layers=self.nkv, cluster_axis=self.kv_axis)
        ring = self.ring[session]
        if self._atrw:
            self.atrw["ring"][session](ki, st.meta)
        else:
            ttnn.copy(_fma(ttnn.multiply(ring, st.inv_ring), ki, st.oh_ring), ring)
        pooled = ttnn.mean(ttnn.slice(ring, [0, 0, 0, 0], [1, 1, CR, IDXD]), dim=2, keepdim=True)
        pooled = ttnn.rms_norm(pooled, weight=self.ikn, epsilon=1e-6)
        pooled = _rope1(pooled, st.bcos, st.bsin) if ROPE_FAST else apply_rotary_pos_emb_ttnn(pooled, pooled, st.bcos, st.bsin)[0]
        if self._atrw:
            self.atrw["kc"](pooled, st.meta)
        else:
            kw = self.kcw[session]
            ttnn.copy(_fma(ttnn.multiply(kw, st.inv_kc), pooled, st.oh_kc), kw)
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(self.kc, kw, st.slot[session], st.kcbase, layer_idx=0,
                                                                      num_layers=1, cluster_axis=self.kv_axis)

    def _windows_idx_kw(self, ki, session, st):
        """Update raw-key ring + compute compressed block key -> update 32-block kcw window (for IdxStoreBF8)."""
        ring = self.ring[session]
        if self._atrw and "ring" in self.atrw:
            self.atrw["ring"][session](ki, st.meta)
        else:
            ttnn.copy(_fma(ttnn.multiply(ring, st.inv_ring), ki, st.oh_ring), ring)
        pooled = ttnn.mean(ttnn.slice(ring, [0, 0, 0, 0], [1, 1, CR, IDXD]), dim=2, keepdim=True)
        pooled = ttnn.rms_norm(pooled, weight=self.ikn, epsilon=1e-6)
        pooled = _rope1(pooled, st.bcos, st.bsin) if ROPE_FAST else apply_rotary_pos_emb_ttnn(pooled, pooled, st.bcos, st.bsin)[0]
        kw = self.kcw[session]
        ttnn.copy(_fma(ttnn.multiply(kw, st.inv_kc), pooled, st.oh_kc), kw)
        return kw

    def _windows_idx(self, ki, session, st):
        """Raw-key ring + compressed-key kc update for one row (legacy fallback without self.kv)."""
        ring = self.ring[session]
        if self._atrw and "ring" in self.atrw:
            self.atrw["ring"][session](ki, st.meta)
        else:
            ttnn.copy(_fma(ttnn.multiply(ring, st.inv_ring), ki, st.oh_ring), ring)
        pooled = ttnn.mean(ttnn.slice(ring, [0, 0, 0, 0], [1, 1, CR, IDXD]), dim=2, keepdim=True)
        pooled = ttnn.rms_norm(pooled, weight=self.ikn, epsilon=1e-6)
        pooled = _rope1(pooled, st.bcos, st.bsin) if ROPE_FAST else apply_rotary_pos_emb_ttnn(pooled, pooled, st.bcos, st.bsin)[0]
        if self._atrw and "kc" in self.atrw:
            self.atrw["kc"](pooled, st.meta)
        else:
            kw = self.kcw[session]
            ttnn.copy(_fma(ttnn.multiply(kw, st.inv_kc), pooled, st.oh_kc), kw)
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(self.kc, kw, st.slot[session], st.kcbase, layer_idx=0,
                                                                      num_layers=1, cluster_axis=self.kv_axis)

    def decode_rows(self, x, session, steps, longs, after_row=None):
        if self._long_bf8 is not None:
            return self._long_bf8.decode_rows(x, session, steps, longs, after_row=after_row)
        if DENSE_SDPA and not all(longs):
            raise NotImplementedError("Q4_DENSE_SDPA: this path does not write the dense K/V caches yet")
        """R consecutive verify rows of one session (x [1,1,R,H], steps[r] prepared for position p+r, longs[r] = row r
        is long-context) -> o_proj output [1,1,R,H]. after_row(r) runs after row r's state updates (snapshots)."""
        R = x.shape[-2]
        vs = [st.views() for st in steps]
        cos = ttnn.concat([v.cos for v in vs], dim=2)
        sin = ttnn.concat([v.sin for v in vs], dim=2)
        cos128 = sin128 = None
        if ROPE_FAST:     # bf1: the indexer q is 128 wide; without its own tables _qkv applied the 256-wide cos to it
            cos128 = ttnn.concat([v.cos128 for v in vs], dim=2)
            sin128 = ttnn.concat([v.sin128 for v in vs], dim=2)
        q, gate, k, v, qi, ki = self._qkv(x, cos, sin, cos128, sin128)
        for r in range(R):
            self._windows(ttnn.slice(k, [0, 0, r, 0], [1, self.nkv, r + 1, HD]), ttnn.slice(v, [0, 0, r, 0], [1, self.nkv, r + 1, HD]),
                          ttnn.slice(ki, [0, 0, r, 0], [1, 1, r + 1, IDXD]), session, vs[r])
            if after_row is not None and r < R - 1:
                after_row(r)
        if R > 1 and all(longs[:R]) and _os.environ.get("FLASH_QSA_IDXB", "1") == "1":
            # flash2: per-row top-k (valid length per row), then ONE index assembly over the R rows (row-wise ops)
            qiR = ttnn.concat([qi, self._zeros([1, IDXH, 32 - R, IDXD])], dim=2)
            sc = ttnn.experimental.indexer_score_dsa(qiR, self.kc, self._w(32), chunk_start_idx=(getattr(self, '_score_nb_override', None) or (self.nb + self.kpad - 32)),
                                                      cache_batch_idx=session)
            if sc.dtype != ttnn.bfloat16:
                sc = ttnn.typecast(sc, ttnn.bfloat16)
            bs = []
            for r in range(R):
                tb = ttnn.experimental.topk_large_indices(ttnn.slice(sc, [0, 0, r, 0], [1, 1, r + 1, sc.shape[-1]]), k=TOPB,
                                                          valid_length_tensor=vs[r].vlen)
                bs.append(ttnn.slice(tb, [0, 0, 0, 0], [1, 1, 1, TOPB]))
            b = ttnn.concat(bs, dim=2)
            f = ttnn.multiply(ttnn.typecast(ttnn.to_layout(b, ttnn.TILE_LAYOUT), ttnn.float32), float(CR))
            f = ttnn.add(ttnn.repeat_interleave(f, CR, dim=-1), self._off4())
            tails = ttnn.concat([vs[r].tail for r in range(R)], dim=2)
            return self._attend(q, gate, ttnn.concat([ttnn.to_layout(ttnn.typecast(f, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT), tails], dim=-1),
                                session)
        idx = []
        sc = None
        for r in range(R):
            if not longs[r]:
                idx.append(vs[r].idx)
                continue
            if sc is None:
                qiR = ttnn.concat([qi, self._zeros([1, IDXH, 32 - R, IDXD])], dim=2)
                sc = ttnn.experimental.indexer_score_dsa(qiR, self.kc, self._w(32), chunk_start_idx=(getattr(self, '_score_nb_override', None) or (self.nb + self.kpad - 32)),
                                                          cache_batch_idx=session)
                if sc.dtype != ttnn.bfloat16:
                    sc = ttnn.typecast(sc, ttnn.bfloat16)
            tb = ttnn.experimental.topk_large_indices(ttnn.slice(sc, [0, 0, r, 0], [1, 1, r + 1, sc.shape[-1]]), k=TOPB,
                                                      valid_length_tensor=vs[r].vlen)
            b = ttnn.slice(tb, [0, 0, 0, 0], [1, 1, 1, TOPB])
            f = ttnn.multiply(ttnn.typecast(ttnn.to_layout(b, ttnn.TILE_LAYOUT), ttnn.float32), float(CR))
            f = ttnn.add(ttnn.repeat_interleave(f, CR, dim=-1), self._off4())
            idx.append(ttnn.concat([ttnn.to_layout(ttnn.typecast(f, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT), vs[r].tail], dim=-1))
        return self._attend(q, gate, ttnn.concat(idx, dim=2), session)

    def decode_part2(self, q, gate, session, idx_t, curpos=None):
        if DENSE_SDPA and curpos is not None:            # stk candidate 1: kind-A (short context) trace only
            return self._attend_dense(q, gate, session, curpos)
        return self._attend(q, gate, idx_t, session)

    def reset(self, session=None):
        self.pos = getattr(self, "pos", [0] * self.sessions)
        for s in ([session] if session is not None else range(self.sessions)):
            self.pos[s] = 0
            if hasattr(self, "_pf_ks"):
                self._pf_ks[s].clear(); self._pf_vs[s].clear()
            if getattr(self, "_long_bf8", None) is not None:
                self._long_bf8.reset(s)
