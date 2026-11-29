# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel full-attention for Qwen3.5 (validated 64k+ on 27B).

Q/K-norm: HF-correct (1+weight) uniformly at prefill and decode.
Keep Q bf16 into SDPA unless bf8 mode (QWEN_SDPA_BF8=1).
Weights interleaved per device; x replicated in, output reduce-scattered on dim=3.
"""
import os

import torch

import ttnn
import os as _os_ep1  # ep1 patch
_W8 = ttnn.bfloat4_b if _os_ep1.environ.get("QWEN36_NAIVE_BF4") == "1" else ttnn.bfloat8_b  # ep1 naive BF4

from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.blackhole.qwen36.tt.attention.rope_tp import apply_partial_rope_decode, apply_partial_rope_prefill
from models.tt_transformers.tt.ccl import tt_all_reduce


def _rows_slice(t, off, n, dim):
    """Rows [off, off+n) along `dim` of a device tensor, as a new tensor."""
    lo = [0] * len(t.shape)
    hi = [int(s) for s in t.shape]
    lo[dim], hi[dim] = off, off + n
    return ttnn.slice(t, lo, hi)


def load_attention_weights_tp(mesh, state_dict, args, cache_dir=None):
    """Shard one full-attention layer's weights across the mesh."""
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)

    def c(n):
        return str(cache_dir / n) if cache_dir is not None else None

    tw = {}
    # Column-parallel q/k/v: fused [q+gate|k|v] per device, or separate DRAM-sharded weights.
    # Distinct cache names — as_tensor reload ignores requested memcfg.
    fused_qkv = getattr(args, "attn_qkv_fused_weight_memcfg", None) is not None
    # De-interleave [q,gate] per head → contiguous q/gate slices (avoids ~5.3ms relayout).
    qg_deint = fused_qkv

    # TP > n_kv_heads (e.g. 27B's 4 KV heads on TP=8): there is no whole KV head per device, so
    # pre-expand K/V to tp*head_dim rows where device d holds the head its GQA query group maps
    # to (devices 2d, 2d+1 share head d at TP=8). The per-device slicing below is then uniform.
    # No-op when tp <= n_kv_heads, so TP=4 weights stay bit-identical.
    kv_rep = lambda w: tpc.replicate_kv_weight(w, args.n_kv_heads, args.num_devices, args.head_dim)
    k_proj, v_proj = kv_rep(state_dict["k_proj.weight"]), kv_rep(state_dict["v_proj.weight"])

    if fused_qkv:
        if qg_deint:
            fused = tpc.prepare_attn_qkv_deint(
                state_dict["q_proj.weight"],
                k_proj,
                v_proj,
                args.n_local_heads,
                args.head_dim,
                args.n_local_kv_heads * args.head_dim,
                args.num_devices,
            )
        else:
            fused = tpc.prepare_attn_qkv(
                state_dict["q_proj.weight"],
                k_proj,
                v_proj,
                args.n_local_heads * args.head_dim * 2,
                args.n_local_kv_heads * args.head_dim,
                args.num_devices,
            )
        # proj_1d_decode: interleaved weight (fast small-grid 1D decode matmul; prefill AGMM verified
        # bit-identical on interleaved — test_agmm_accepts_interleaved_weight). Distinct cache suffix.
        _proj1d = getattr(args, "proj_1d_decode", False)
        _base = "wqkv_fused_qkvg" if qg_deint else "wqkv_fused"
        tw["wqkv_fused"] = tpc.shard_w(
            fused,
            mesh,
            dim=-1,
            memory_config=ttnn.DRAM_MEMORY_CONFIG if _proj1d else args.attn_qkv_fused_weight_memcfg,
            cache_path=c(_base + (".il" if _proj1d else ".dramshard")),
            dtype=_W8,
        )
    else:
        qkv_sharded = getattr(args, "attn_qg_weight_memcfg", None) is not None
        qg_mc = args.attn_qg_weight_memcfg if qkv_sharded else ttnn.DRAM_MEMORY_CONFIG
        k_mc = args.attn_k_weight_memcfg if qkv_sharded else ttnn.DRAM_MEMORY_CONFIG
        v_mc = args.attn_v_weight_memcfg if qkv_sharded else ttnn.DRAM_MEMORY_CONFIG
        tag = ".dramshard" if qkv_sharded else ""
        tw["wqkv"] = tpc.shard_w(
            state_dict["q_proj.weight"],
            mesh,
            dim=-1,
            memory_config=qg_mc,
            cache_path=c("wqkv" + tag),
            dtype=_W8,
        )
        # k_proj/v_proj are the KV-replicated weights: shard_w splits tp*head_dim rows evenly, so
        # each device lands on its GQA-assigned head instead of a fraction of one.
        tw["wk"] = tpc.shard_w(
            k_proj,
            mesh,
            dim=-1,
            memory_config=k_mc,
            cache_path=c("wk" + tag),
            dtype=_W8,
        )
        tw["wv"] = tpc.shard_w(
            v_proj,
            mesh,
            dim=-1,
            memory_config=v_mc,
            cache_path=c("wv" + tag),
            dtype=_W8,
        )
    # Row-parallel wo (reduce-scatter after): DRAM-width-sharded like the in-proj — decode tput win.
    wo_sharded = getattr(args, "attn_wo_weight_memcfg", None) is not None
    tw["wo"] = tpc.shard_w(
        state_dict["o_proj.weight"],
        mesh,
        dim=0,
        memory_config=args.attn_wo_weight_memcfg if wo_sharded else ttnn.DRAM_MEMORY_CONFIG,
        cache_path=c("wo.dramshard" if wo_sharded else "wo"),
        dtype=_W8,
    )
    # QK norms: HF-correct zero-centered (1+weight), used uniformly at prefill AND decode
    tw["q_norm"] = tpc.replicate(state_dict["q_norm.weight"].to(torch.float32) + 1.0, mesh, None)
    tw["k_norm"] = tpc.replicate(state_dict["k_norm.weight"].to(torch.float32) + 1.0, mesh, None)
    return tw


class TPAttention:
    """Standalone TP full-attention with internal per-head KV caches (decode)."""

    def __init__(self, mesh, args, tw, tt_ccl):
        self.mesh = mesh
        self.args = args
        self.tw = tw
        self.tt_ccl = tt_ccl
        self.B = args.max_batch_size
        self._kv_shard_cfg_cache = {}  # active-width B -> KV-update height shard cfg (bucketed decode)
        self.NH = args.n_local_heads
        self.NKV = args.n_local_kv_heads
        self.HD = args.head_dim
        self.scale = self.HD**-0.5
        self.rope_dim = args.rope_head_dim
        self.compute_cfg = tpc.proj_cfg()
        # bf8 SDPA (QWEN_SDPA_BF8=1): bf8 Q + bf8 KV; keeps HiFi2 (HiFi4 was slower)
        self._sdpa_bf8 = os.environ.get("QWEN_SDPA_BF8", "0") == "1"
        # Must match load_attention_weights_tp gates
        self._dram_sharded = getattr(args, "attn_qg_weight_memcfg", None) is not None
        self._wo_sharded = getattr(args, "attn_wo_weight_memcfg", None) is not None
        self._fused_qkv = getattr(args, "attn_qkv_fused_weight_memcfg", None) is not None
        self._qg_deint = self._fused_qkv
        # Fuse prefill norm-allgather + fused-QKV in-proj (all_gather_minimal_matmul_async).
        # Norm's prefill post-AG disabled in layer.py; decode path unchanged.
        self._fuse_agmm = self._fused_qkv
        # Decode head split/merge via nlp_create/concat_heads_decode (the batched-decode idiom).
        self._use_nlp_decode_heads = True
        self.k_caches = None
        self.v_caches = None
        # External paged KV cache (vLLM/contract path); internal caches kept for demo fallback
        self.paged_k = None
        self.paged_v = None
        self.use_paged = False
        # ep2: QWEN36_ATTN_FUSED=1 -> fused pre / post SDPA programs for the paged decode (built before any trace)
        from models.demos.blackhole.qwen36.tt.attention import fused_decode as _afd

        self._fused_attn = _afd.AttnFusedTP(self) if (_afd.enabled() and self._fused_qkv) else None

    def set_paged_kv_cache(self, k_cache, v_cache):
        """Attach an externally-allocated paged KV cache (one call after allocate_kv_caches)."""
        self.paged_k = k_cache
        self.paged_v = v_cache
        self.use_paged = True

    def _qkv(self, x):
        """Q+gate/K/V projections → (qg, kp, vp). Fused path: one matmul, then slice."""
        tw = self.tw
        if not self._fused_qkv:
            return (
                self._col_proj(x, tw["wqkv"], self.args.attn_qg_progcfg),
                self._col_proj(x, tw["wk"], self.args.attn_k_progcfg),
                self._col_proj(x, tw["wv"], self.args.attn_v_progcfg),
            )
        # Prefill: x is K-sharded (norm skipped its AG) -> fused all-gather + QKV matmul. Output stays
        # DRAM: L1 clashes with a downstream matmul's CBs (verified; full-attn has more L1 pressure here).
        if self._fuse_agmm and tpc.prefill_rows(x.shape[-2], "attn.qkv.agmm"):
            qkv = tpc.all_gather_matmul_prefill(
                x, tw["wqkv_fused"], self.tt_ccl, tpc.pf_proj_cfg(self.compute_cfg, "ain"), self.args.ccl_topology()
            )
        elif getattr(self.args, "proj_1d_decode", False) and tpc.decode_rows(x.shape[-2], "attn.qkv.1d"):
            # Decode: small-grid 1D matmul (interleaved weight). Output DRAM so _make_heads_decode's
            # to_memory_config(.,L1) stays a real copy before it deallocates the source.
            qkv = tpc.matmul_1d_decode(
                x,
                tw["wqkv_fused"],
                self.args.decode_1d_progcfg("qkv", x.shape[-2]),
                self.compute_cfg,
                out_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            # ep2 QWEN36_PF_QKV_WIDE=1: the prefetched output stays N-padded (the slices below read by offset); in a
            # frame that does not prefetch (the skipped eager frame) pad it the same way, so the slices compile with
            # the shape the decode trace sees
            if os.environ.get("QWEN36_PF_QKV_WIDE") == "1":
                from models.demos.blackhole.qwen36.tt import weight_prefetch as _wp

                _wn = _wp.wide_n(self.mesh, tw["wqkv_fused"])
                if _wn is not None and qkv.shape[-1] != _wn:
                    _qp = ttnn.pad(qkv, padding=[(0, 0)] * (len(qkv.shape) - 1) + [(0, _wn - qkv.shape[-1])], value=0.0)
                    ttnn.deallocate(qkv)
                    qkv = _qp
        else:
            qkv = self._col_proj(x, tw["wqkv_fused"], self.args.attn_qkv_fused_progcfg)
        # Fused weight is [q|k|v|gate] (prepare_attn_qkv_deint): the q|k|v block is contiguous, so
        # return it whole (no gate wedged between q and k → no re-concat in _make_heads*). Gate is
        # the trailing block. Sentinel: vp=None flags the fused/contiguous layout to _make_heads*.
        qkv3_dim = self.NH * self.HD + 2 * self.NKV * self.HD
        gate_dim = self.NH * self.HD
        sh = list(qkv.shape)
        # qkv3 short-lived (split by _make_heads then freed) -> L1 in PREFILL only; decode keeps DRAM
        # (L1 qkv3 breaks the decode trace). gate lives across SDPA (post-concat) -> always DRAM.
        _qkv3_mc = ttnn.L1_MEMORY_CONFIG if tpc.prefill_rows(sh[2], "attn.qkv3.mc") else ttnn.DRAM_MEMORY_CONFIG
        qkv3 = ttnn.slice(qkv, (0, 0, 0, 0), (sh[0], sh[1], sh[2], qkv3_dim), memory_config=_qkv3_mc)
        gate = ttnn.slice(qkv, (0, 0, 0, qkv3_dim), (sh[0], sh[1], sh[2], qkv3_dim + gate_dim))
        ttnn.deallocate(qkv)
        return qkv3, gate, None

    def _col_proj(self, x, weight, decode_progcfg):
        """Column-parallel projection; DRAM-sharded decode matmul when enabled."""
        if not self._dram_sharded:
            return ttnn.linear(x, weight, compute_kernel_config=self.compute_cfg, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return tpc.sharded_decode_matmul(
            x,
            weight,
            self.compute_cfg,
            decode_progcfg,
            self.args.act_shard_hidden,
            self.args.prefill_progcfg,
            self.args.dim,
        )

    def _wo_proj(self, x, weight):
        """Row-parallel output projection: DRAM-sharded decode/prefill matmul (K=attn_out_dim_tp),
        matching the in-proj. Falls back to plain interleaved when no sharded memcfg."""
        # ep5 tp4 QWEN36_ROWSPLIT (default 2048): longer prefill segments run the o-proj per row block (L1 fit; exact)
        _rs = int(os.environ.get("QWEN36_ROWSPLIT", "2048"))
        if _rs and int(x.shape[-2]) > _rs and tpc.prefill_rows(x.shape[-2], "attn.wo.rowsplit"):
            sh = list(x.shape)
            outs = []
            for r0 in range(0, sh[-2], _rs):
                xs = ttnn.slice(x, [0] * (len(sh) - 2) + [r0, 0], sh[:-2] + [min(sh[-2], r0 + _rs), sh[-1]],
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
                outs.append(self._wo_proj(xs, weight))
                ttnn.deallocate(xs)
            out = ttnn.concat(outs, dim=len(sh) - 2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for o in outs:
                ttnn.deallocate(o)
            return out
        if getattr(self.args, "proj_1d_decode", False) and tpc.decode_rows(x.shape[-2], "attn.wo.1d"):
            # Decode: tuned ~32-core 1D matmul (interleaved weight) -> DRAM for the reduce-scatter.
            return tpc.matmul_1d_decode(
                x,
                weight,
                self.args.decode_1d_progcfg("wo", x.shape[-2]),
                self.compute_cfg,
                out_memory_config=tpc.ar_partial_mc(),
            )
        if not self._wo_sharded:
            if tpc.prefill_rows(x.shape[-2], "attn.wo.prefill"):
                # Prefill: FPU-tuned 2D config beats ttnn-auto's 1x1 stall; L1 output (gated stays DRAM)
                # feeds the separate RS. max_cols = device width (11 on BH): wide grid (~10-wide) + the
                # existing L1-out. See test_mlp_matmul_sweep_prefill.
                pc = tpc.ring_prefill_mlp_progcfg(
                    weight,
                    x.shape[-2],
                    weight.shape[-2],
                    weight.shape[-1],
                    max_cols=getattr(self.args, "decode_grid_w", 8),
                    tuning=getattr(self.args, "prefill_tuning", None),
                )
                return ttnn.linear(
                    x,
                    weight,
                    compute_kernel_config=tpc.pf_proj_cfg(self.compute_cfg, "aout"),
                    program_config=pc,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                )
            return ttnn.linear(x, weight, compute_kernel_config=self.compute_cfg, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return tpc.sharded_decode_matmul(
            x,
            weight,
            self.compute_cfg,
            self.args.attn_wo_progcfg,
            self.args.act_shard_attn_out,
            self.args.prefill_progcfg,
            self.args.attn_out_dim_tp,
        )

    def _make_heads(self, qg, kp, vp, S):
        """Split qg into heads; returns (q, gate_flat, k, v) via fused nlp_create_qkv_heads.

        gate_flat stays flat [1,1,S,NH*HD] (col h*HD+d = head h, dim d), matching nlp_concat_heads'
        column order. Gate is applied AFTER concat_heads (see forward_prefill*), so no head-major
        reshape/transpose is needed; bit-identical to per-head gating, saves ~1 ms/attn-layer at S=2048.
        """
        NH, NKV, HD = self.NH, self.NKV, self.HD
        if vp is None:
            # Fused [q|k|v|gate] weight (_qkv sentinel vp=None): qg is the contiguous [q|k|v] block,
            # kp is the gate. Slice q and (already-contiguous) kv directly — no concat needed.
            gate_flat = kp
            if os.environ.get("QWEN36_PF_DM5") == "1" and S > tpc.TILE_SIZE:
                # pf5: one fused [q|k|v] input (no q / kv slices; data movement only)
                q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                    qg, num_heads=NH, num_kv_heads=NKV, transpose_k_heads=False, memory_config=ttnn.L1_MEMORY_CONFIG
                )
                ttnn.deallocate(qg)
                return q, gate_flat, k, v
            # q_flat, kv feed nlp_create_qkv_heads then free immediately -> L1 (short-lived, no clash).
            q_flat = ttnn.slice(qg, (0, 0, 0, 0), (1, 1, S, NH * HD), memory_config=ttnn.L1_MEMORY_CONFIG)
            kv = ttnn.slice(
                qg, (0, 0, 0, NH * HD), (1, 1, S, NH * HD + 2 * NKV * HD), memory_config=ttnn.L1_MEMORY_CONFIG
            )
            ttnn.deallocate(qg)
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                q_flat,
                kv,
                num_heads=NH,
                num_kv_heads=NKV,
                transpose_k_heads=False,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            ttnn.deallocate(q_flat)
            ttnn.deallocate(kv)
            return q, gate_flat, k, v
        # Interleaved qg: split [q;gate] per head; gate flattened to [1,1,S,NH*HD] (applied post-concat).
        qg = ttnn.reshape(qg, (1, S, NH, 2 * HD))
        q_part, gate_part = ttnn.chunk(qg, 2, dim=-1)
        ttnn.deallocate(qg)
        gate_flat = ttnn.reshape(gate_part, (1, 1, S, NH * HD))
        ttnn.deallocate(gate_part)
        q_flat = ttnn.reshape(q_part, (1, 1, S, NH * HD))
        ttnn.deallocate(q_part)
        kv = ttnn.concat([kp, vp], dim=-1)
        ttnn.deallocate(kp)
        ttnn.deallocate(vp)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            q_flat,
            kv,
            num_heads=NH,
            num_kv_heads=NKV,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(q_flat)
        ttnn.deallocate(kv)
        return q, gate_flat, k, v

    def _concat_heads(self, gated):
        """Prefill concat-heads via nlp_concat_heads (post-gate). L1 output: short-lived post-SDPA temp,
        no kernel-CB clash."""
        return ttnn.experimental.nlp_concat_heads(gated, memory_config=ttnn.L1_MEMORY_CONFIG)

    def _make_heads_decode(self, qg, kp, vp, B):
        """Stage A2 (r64b): decode head-split above one tile row.

        nlp_create_qkv_heads_decode is a one-tile-row op (segfault at B=64, SCOREBOARD-night-ms.md failure 6), so a
        wider step runs it per 32-row chunk and concatenates along the batch axis. The op is per-row, and a 32-row
        chunk is exactly the shape today's served path uses, so every row keeps today's value. Consumes qg/kp/vp."""
        if B <= ttnn.TILE_SIZE:
            return self._make_heads_decode_32(qg, kp, vp, B)
        chunks = []
        for off in range(0, B, ttnn.TILE_SIZE):
            n = min(ttnn.TILE_SIZE, B - off)
            chunks.append(
                self._make_heads_decode_32(
                    _rows_slice(qg, off, n, 2),
                    _rows_slice(kp, off, n, 2),
                    None if vp is None else _rows_slice(vp, off, n, 2),
                    n,
                )
            )
        for t in (qg, kp, vp):
            if t is not None:
                ttnn.deallocate(t)
        out = tuple(
            ttnn.concat([c[i] for c in chunks], dim=1, memory_config=ttnn.L1_MEMORY_CONFIG) for i in range(4)
        )
        for c in chunks:
            for t in c:
                ttnn.deallocate(t)
        return out

    def _make_heads_decode_32(self, qg, kp, vp, B):
        """Decode head-split via nlp_create_qkv_heads_decode (the batched-decode idiom), one tile row.

        Returns (q, gate, k, v): q [1,B,NH,HD], gate [1,B,NH,HD], k/v [1,B,NKV,HD], all L1-interleaved.
        The kernel only shuffles a fused Q|K|V, so the gate half of qg is split off first and applied
        post-SDPA exactly like the reshape path. The fused tensor is kept in L1 to dodge the Blackhole
        interleaved-reader bug (tt-metal #16667: DRAM input zeros odd-indexed Q rows). The height-sharded
        output is returned to L1-interleaved so the existing rms_norm / partial-rope / SDPA-decode path
        is unchanged.
        """
        NH, NKV, HD = self.NH, self.NKV, self.HD
        _L1 = ttnn.L1_MEMORY_CONFIG
        if vp is None:
            # Fused [q|k|v|gate] weight (_qkv sentinel vp=None): qg is already the contiguous [q|k|v]
            # the decode head-split wants — feed it directly, no concat. kp is the gate. qkv must be
            # L1 (tt-metal #16667: DRAM input zeros odd Q rows); one to_memory_config replaces the
            # old 3-way concat (which had also served to land qkv in L1).
            qkv = ttnn.to_memory_config(qg, _L1)
            ttnn.deallocate(qg)
            gate_flat = kp
        else:
            # Interleaved qg: [q;gate] per head -> split then re-flatten to [1,1,B,NH*HD].
            qg_r = ttnn.reshape(qg, (1, B, NH, 2 * HD), memory_config=_L1)
            ttnn.deallocate(qg)
            q_part = ttnn.slice(qg_r, (0, 0, 0, 0), (1, B, NH, HD), memory_config=_L1)
            gate_part = ttnn.slice(qg_r, (0, 0, 0, HD), (1, B, NH, 2 * HD), memory_config=_L1)
            ttnn.deallocate(qg_r)
            q_flat = ttnn.reshape(q_part, (1, 1, B, NH * HD), memory_config=_L1)
            ttnn.deallocate(q_part)
            gate_flat = ttnn.reshape(gate_part, (1, 1, B, NH * HD), memory_config=_L1)
            ttnn.deallocate(gate_part)
            qkv = ttnn.concat([q_flat, kp, vp], dim=-1, memory_config=_L1)
            ttnn.deallocate(q_flat)
            ttnn.deallocate(kp)
            ttnn.deallocate(vp)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(
            qkv, num_heads=NH, num_kv_heads=NKV, memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG
        )
        ttnn.deallocate(qkv)
        q = ttnn.sharded_to_interleaved(q, _L1)
        k = ttnn.sharded_to_interleaved(k, _L1)
        v = ttnn.sharded_to_interleaved(v, _L1)
        gate = ttnn.reshape(gate_flat, (1, B, NH, HD), memory_config=_L1)
        ttnn.deallocate(gate_flat)
        return q, gate, k, v

    def _concat_heads_decode(self, gated, B):
        """Stage A2 (r64b): decode concat-heads above one tile row, per 32-row chunk.

        nlp_concat_heads_decode asserts input_shape[1] <= 32 (one tile row), and a chunk is exactly today's shape,
        so each row keeps today's value. Consumes gated."""
        if B <= ttnn.TILE_SIZE:
            return self._concat_heads_decode_32(gated, B)
        parts = [_rows_slice(gated, off, min(ttnn.TILE_SIZE, B - off), 1)
                 for off in range(0, B, ttnn.TILE_SIZE)]
        ttnn.deallocate(gated)
        outs = [self._concat_heads_decode_32(t, int(t.shape[1])) for t in parts]
        out = ttnn.concat(outs, dim=1, memory_config=ttnn.L1_MEMORY_CONFIG)
        for t in outs:
            ttnn.deallocate(t)
        return out

    def _concat_heads_decode_32(self, gated, B):
        """Decode concat-heads via nlp_concat_heads_decode. gated [1,B,NH,HD] L1 -> [1,B,NH*HD] L1.

        The op wants a height-sharded input ([1,B,heads-padded-to-32,HD], one core per user), so the
        gated SDPA output is resharded across `B` cores first (a grid-width-aligned rectangle — a
        ragged core set is rejected by the height-sharded mem config). Output is width-sharded, then
        returned to L1-interleaved so the downstream o_proj matmul is unchanged.
        """
        from models.tt_transformers.tt.model_config import num_to_corerange

        NH, HD = self.NH, self.HD
        _L1 = ttnn.L1_MEMORY_CONFIG
        grid = self.mesh.compute_with_storage_grid_size()
        gx = min(B, grid.x)
        if B >= gx and B % gx != 0:
            gx = max(x for x in range(gx, 0, -1) if B % x == 0 and B // x <= grid.y)
        core_grid = ttnn.CoreRangeSet({num_to_corerange(B, grid_x=gx, grid_y=grid.y)})
        shard_cfg = ttnn.create_sharded_memory_config(
            shape=(ttnn.TILE_SIZE, HD),
            core_grid=core_grid,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        gated_sh = ttnn.to_memory_config(gated, shard_cfg)
        ttnn.deallocate(gated)
        out_sh = ttnn.experimental.nlp_concat_heads_decode(gated_sh, num_heads=NH)
        ttnn.deallocate(gated_sh)
        out = ttnn.sharded_to_interleaved(out_sh, _L1)  # [1, 1, 32, NH*HD] (batch padded to 32)
        ttnn.deallocate(out_sh)
        # nlp_concat_heads_decode always emits batch padded to 32; slice back to the real B before
        # the reshape (a no-op at B=32, required for B<32 e.g. the B=1 demo/vLLM path).
        if out.shape[-2] != B:
            out = ttnn.slice(out, (0, 0, 0, 0), (1, 1, B, NH * HD), memory_config=_L1)
        return ttnn.reshape(out, (1, B, NH * HD), memory_config=_L1)

    def reset_state(self):
        def z():
            return ttnn.from_torch(
                torch.zeros(self.B, 1, self.args.max_seq_len, self.HD, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )

        self.k_caches = [z() for _ in range(self.NKV)]
        self.v_caches = [z() for _ in range(self.NKV)]

    def forward_prefill(self, x, cos_tt, sin_tt):
        """Causal prefill. x [1,1,S,dim]: K-sharded (dim/tp per device) when the fused in-proj
        AG-matmul path is active (``_fuse_agmm`` and S>TILE — the norm skips its post-AG); replicated
        otherwise. Output reduce-scattered on dim=3."""
        tw, NH, NKV, HD = self.tw, self.NH, self.NKV, self.HD
        S = x.shape[-2]

        qg, kp, vp = self._qkv(x)

        q, gate_flat, k, v = self._make_heads(qg, kp, vp, S)

        q = ttnn.multiply(
            ttnn.rms_norm(q, epsilon=1e-6, memory_config=ttnn.L1_MEMORY_CONFIG),
            tw["q_norm"],
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        k = ttnn.multiply(
            ttnn.rms_norm(k, epsilon=1e-6, memory_config=ttnn.L1_MEMORY_CONFIG),
            tw["k_norm"],
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        q = apply_partial_rope_prefill(q, cos_tt, sin_tt, NH, self.rope_dim)
        k = apply_partial_rope_prefill(k, cos_tt, sin_tt, NKV, self.rope_dim)

        # Fill per-head KV cache for decode (stateful path only)
        if self.k_caches is not None:
            # Don't deallocate slices — for NKV==1 they alias k/v used by SDPA
            for h in range(NKV):
                ttnn.fill_cache(self.k_caches[h], ttnn.slice(k, (0, h, 0, 0), (1, h + 1, S, HD)), 0)
                ttnn.fill_cache(self.v_caches[h], ttnn.slice(v, (0, h, 0, 0), (1, h + 1, S, HD)), 0)

        q8, k8, v8 = q, k, v
        padded = max(32, ((S + 31) // 32) * 32)
        # SDPA flash chunk: 128 for S>=2048, 64 below. (256 wins in ISOLATION at S=3072/4096
        # -- test_sdpa_prefill_opt -- but in the full model its larger CBs clash with the resident
        # attn-input L1 buffer during a single-pass prefill of S>2048 (prefill_tp/generate_tp;
        # program.cpp "circular buffers ... clash with L1 buffers"). Production serving chunks
        # prefill at <=2048, so this path never sees S>2048 and 256 has no reachable win.)
        ch = min(128 if S >= 2048 else 64, padded)
        sdpa_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(8, 8), exp_approx_mode=False, q_chunk_size=ch, k_chunk_size=ch
        )
        attn = ttnn.transformer.scaled_dot_product_attention(
            q8, k8, v8, is_causal=True, scale=self.scale, memory_config=ttnn.DRAM_MEMORY_CONFIG, program_config=sdpa_cfg
        )
        ttnn.deallocate(q8)
        ttnn.deallocate(k8)
        ttnn.deallocate(v8)

        # Concat heads first, then gate: concat col h*HD+d == gate_flat col h*HD+d, so this is
        # bit-identical to per-head gating but skips the gate reshape+transpose to head-major.
        attn = self._concat_heads(attn)
        # concat(attn)+sigmoid(gate) in L1; gated stays DRAM (feeds the wo matmul_reduce_scatter — an L1
        # CCL activation risks clashing with its CBs).
        gated = ttnn.multiply(
            attn, ttnn.sigmoid(gate_flat, memory_config=ttnn.L1_MEMORY_CONFIG), memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.deallocate(attn)
        ttnn.deallocate(gate_flat)
        partial = tpc.trim_dim(self._wo_proj(gated, tw["wo"]), self.args.dim)  # ep5 tp3: ring-only N padding
        ttnn.deallocate(gated)
        if tpc.pf_rs4_enabled():  # pf4: 4-link prefill reduce-scatter (bit-identical)
            return tpc.prefill_reduce_scatter(partial, self.mesh, self.tt_ccl, self.args.ccl_topology())
        return tt_all_reduce(
            partial,
            self.mesh,
            self.tt_ccl,
            cluster_axis=0,
            dim=3,
            topology=self.args.ccl_topology(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _kv_shard_cfg(self, B):
        """Height shard for paged_update_cache (one user per core), sized to the ACTIVE width B.
        Returns the precomputed max-batch config unchanged when B==self.B (byte-identical prod path);
        builds a width-B config (B cores) for bucketed decode. Mirrors model_config.kv_update_shard_cfg."""
        if B == self.B:
            return self.args.kv_update_shard_cfg
        cfg = self._kv_shard_cfg_cache.get(B)
        if cfg is None:
            cols = next(c for c in range(min(8, B), 0, -1) if B % c == 0)
            cfg = ttnn.create_sharded_memory_config(
                shape=(ttnn.TILE_SIZE, self.HD),
                core_grid=ttnn.CoreGrid(x=cols, y=B // cols),
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            self._kv_shard_cfg_cache[B] = cfg
        return cfg

    @staticmethod
    def _rows_slice(t, off, n, dim):
        lo = [0] * len(t.shape)
        hi = [int(s) for s in t.shape]
        lo[dim], hi[dim] = off, off + n
        return ttnn.slice(t, lo, hi)

    def _sdpa_decode_paged(self, q, keys, values, page_table, cur_pos_tt, cfg, out_mc):
        """Stage A2 (r64b): paged SDPA decode. Above one tile row it runs per 32-row chunk, because the op hands
        each row a share of the grid that depends on B (sdpa_rows.py: B=64 costs 2x B=32, and a row's value in a
        B=64 call differs from the B=32 call by ~5e-3) -- only a chunk keeps every row at exactly the value the
        32-row served path produces. Chunks concatenate in DRAM; the caller's gate multiply re-materializes L1."""
        B = int(q.shape[1])
        fn = ttnn.transformer.paged_scaled_dot_product_attention_decode
        if os.environ.get("R64B_SDPA_PAD", "0") == "1" and B < ttnn.TILE_SIZE:
            # A3.2: pad a narrow step to one 32-row chunk so every width runs the same per-row core split
            # (dfm: B=64 reads ~5e-3 off a B=32 call). Rows B..31 are dead: their outputs are sliced off.
            n = ttnn.TILE_SIZE - B
            qp = ttnn.pad(q, [(0, 0), (0, n), (0, 0), (0, 0)], value=0.0)
            ptp = ttnn.pad(page_table, [(0, n), (0, 0)], value=0)
            cp = ttnn.pad(cur_pos_tt, [(0, n)] + [(0, 0)] * (len(cur_pos_tt.shape) - 1), value=0)
            y = fn(qp, keys, values, page_table_tensor=ptp, cur_pos_tensor=cp,
                   scale=self.scale, program_config=cfg, memory_config=out_mc)
            for t in (qp, ptp, cp):
                ttnn.deallocate(t)
            ys = list(y.shape)
            y2 = ttnn.slice(y, [0] * len(ys), ys[:1] + [B] + ys[2:], memory_config=y.memory_config())
            ttnn.deallocate(y)
            return y2
        if B <= ttnn.TILE_SIZE:
            return fn(q, keys, values, page_table_tensor=page_table, cur_pos_tensor=cur_pos_tt,
                      scale=self.scale, program_config=cfg, memory_config=out_mc)
        outs = []
        for off in range(0, B, ttnn.TILE_SIZE):
            n = min(ttnn.TILE_SIZE, B - off)
            qt = self._rows_slice(q, off, n, 1)
            pt = self._rows_slice(page_table, off, n, 0)
            ct = self._rows_slice(cur_pos_tt, off, n, 0)
            outs.append(fn(qt, keys, values, page_table_tensor=pt, cur_pos_tensor=ct,
                           scale=self.scale, program_config=cfg, memory_config=out_mc))
            for t in (qt, pt, ct):
                ttnn.deallocate(t)
        out = ttnn.concat(outs, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for t in outs:
            ttnn.deallocate(t)
        return out

    def _sdpa_decode_full(self, q, k_full, v_full, cur_pos_tt, cfg, out_mc):
        """Stage A2 (r64b): full-cache SDPA decode (the test/generate_tp oracle path), per 32-row chunk above one
        tile row, for the same reason as _sdpa_decode_paged."""
        B = int(q.shape[1])
        fn = ttnn.transformer.scaled_dot_product_attention_decode
        if B <= ttnn.TILE_SIZE:
            return fn(q, k_full, v_full, cur_pos_tensor=cur_pos_tt, scale=self.scale,
                      program_config=cfg, memory_config=out_mc)
        outs = []
        for off in range(0, B, ttnn.TILE_SIZE):
            n = min(ttnn.TILE_SIZE, B - off)
            qt = self._rows_slice(q, off, n, 1)
            ct = self._rows_slice(cur_pos_tt, off, n, 0)
            outs.append(fn(qt, k_full, v_full, cur_pos_tensor=ct, scale=self.scale,
                           program_config=cfg, memory_config=out_mc))
            for t in (qt, ct):
                ttnn.deallocate(t)
        out = ttnn.concat(outs, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for t in outs:
            ttnn.deallocate(t)
        return out

    def forward_decode(self, x, cur_pos_tt, cos_tt, sin_tt, page_table=None):
        tw, NH, NKV, HD = self.tw, self.NH, self.NKV, self.HD
        # Active decode width, taken from the input (x is [1,1,B,dim_frac]). Normally == self.B.
        # BUCKETED decode: a request feeds B<self.B users; every shape/reshape/rope/head-split and
        # the KV-update shard config below run at this width, and the paged SDPA reads only these B
        # users' pages via the width-B page_table. The B==self.B path is byte-identical to before.
        B = x.shape[-2]
        _L1 = ttnn.L1_MEMORY_CONFIG  # keep decode head-prep + attn output L1-resident
        use_paged = self.use_paged and page_table is not None
        if not use_paged and self.k_caches is None:
            self.reset_state()

        qg, kp, vp = self._qkv(x)

        if (
            self._fused_attn is not None
            and use_paged
            and vp is None
            and B <= int(os.environ.get("QWEN36_ATTN_FUSED_MAXB", "32"))  # t3c: B 16 (QS 2 fits the grid), B 32 = 2 pre programs
            and self._fused_attn.ok_tp(qg, kp, cos_tt)
        ):
            # ep2: QWEN36_ATTN_FUSED=1 -> head packing, q/k norms and rotary in one program, the gate in another
            if not getattr(self, "_fused_logged", False):
                self._fused_logged = True
                from loguru import logger

                logger.info(f"ep2 QWEN36_ATTN_FUSED: fused TP attention pre / post SDPA active (B={B}, NH={NH})")
            F = self._fused_attn
            q, k_sh, v_sh, gate = F.pre_tp(qg, kp, cos_tt, sin_tt, B, self._kv_shard_cfg(B))
            ttnn.deallocate(qg)
            ttnn.deallocate(kp)
            ttnn.experimental.paged_update_cache(self.paged_k, k_sh, update_idxs_tensor=cur_pos_tt, page_table=page_table)
            ttnn.experimental.paged_update_cache(self.paged_v, v_sh, update_idxs_tensor=cur_pos_tt, page_table=page_table)
            ttnn.deallocate(k_sh)
            ttnn.deallocate(v_sh)
            _sdpa_grid = self.mesh.compute_with_storage_grid_size()
            # Stage A5 (r64f): chunk the fused path's paged SDPA per 32 rows, exactly as the generic chain
            # (_sdpa_decode_paged) does. The op hands each row a share of the grid that depends on B
            # (num_heads_per_core 1 -> 2 at 64 rows), so one unchunked 64-row call gives rows 32..63 a different
            # attention value than a 32-row call, which cost 64-worker GSM8K 60/60 -> 32/60 (Stage A4 phase B).
            # B <= chunk is a single call, bit-identical to the pre-A5 fused path. Default 64 = one call up to the
            # full 64-row bucket: the A5 kernel fixes (attnp2_reader / attntpo3_writer, the real defect) make the
            # 64-row paged SDPA row-exact (ophunt13: both tile rows bit-identical over 16 steps; served gate a5b:
            # binv 64 5/5, GSM8K 64 workers 60/60), so the chunk is only a fallback knob.
            _fsdpa_cfg = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(_sdpa_grid.x, _sdpa_grid.y),
                exp_approx_mode=False,
                q_chunk_size=0,
                k_chunk_size=0,
            )
            _fchunk = int(os.environ.get("QWEN36_ATTN_FUSED_SDPA_CHUNK", "64"))
            if B <= _fchunk:
                attn_out = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                    q,
                    self.paged_k,
                    self.paged_v,
                    page_table_tensor=page_table,
                    cur_pos_tensor=cur_pos_tt,
                    scale=self.scale,
                    program_config=_fsdpa_cfg,
                    memory_config=_L1,
                )
            else:
                _outs = []
                for _off in range(0, B, _fchunk):
                    _n = min(_fchunk, B - _off)
                    _qt = self._rows_slice(q, _off, _n, 1)
                    _pt = self._rows_slice(page_table, _off, _n, 0)
                    _ct = self._rows_slice(cur_pos_tt, _off, _n, 0)
                    _outs.append(ttnn.transformer.paged_scaled_dot_product_attention_decode(
                        _qt,
                        self.paged_k,
                        self.paged_v,
                        page_table_tensor=_pt,
                        cur_pos_tensor=_ct,
                        scale=self.scale,
                        program_config=_fsdpa_cfg,
                        memory_config=_L1,
                    ))
                    ttnn.deallocate(_qt)
                    ttnn.deallocate(_pt)
                    ttnn.deallocate(_ct)
                attn_out = ttnn.concat(_outs, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                for _t in _outs:
                    ttnn.deallocate(_t)
            ttnn.deallocate(q)
            gated_flat = F.post_tp(attn_out, gate, B)
            ttnn.deallocate(attn_out)
            ttnn.deallocate(gate)
        else:
            if self._use_nlp_decode_heads:
                q, gate, k, v = self._make_heads_decode(qg, kp, vp, B)
            elif vp is None:
                # Fused [q|k|v|gate] weight (_qkv sentinel vp=None): qg is contiguous [q|k|v], kp is gate.
                # Slice q/k/v heads directly from qg; gate is the separate block.
                q = ttnn.reshape(
                    ttnn.slice(qg, (0, 0, 0, 0), (1, 1, B, NH * HD), memory_config=_L1), (1, B, NH, HD), memory_config=_L1
                )
                k = ttnn.reshape(
                    ttnn.slice(qg, (0, 0, 0, NH * HD), (1, 1, B, NH * HD + NKV * HD), memory_config=_L1),
                    (1, B, NKV, HD),
                    memory_config=_L1,
                )
                v = ttnn.reshape(
                    ttnn.slice(qg, (0, 0, 0, NH * HD + NKV * HD), (1, 1, B, NH * HD + 2 * NKV * HD), memory_config=_L1),
                    (1, B, NKV, HD),
                    memory_config=_L1,
                )
                ttnn.deallocate(qg)
                gate = ttnn.reshape(kp, (1, B, NH, HD), memory_config=_L1)
                ttnn.deallocate(kp)
            else:
                qg_r = ttnn.reshape(qg, (1, B, NH, HD * 2), memory_config=_L1)
                ttnn.deallocate(qg)
                q = ttnn.slice(qg_r, (0, 0, 0, 0), (1, B, NH, HD), memory_config=_L1)
                gate = ttnn.slice(qg_r, (0, 0, 0, HD), (1, B, NH, HD * 2), memory_config=_L1)
                ttnn.deallocate(qg_r)
                k = ttnn.reshape(kp, (1, B, NKV, HD), memory_config=_L1)
                ttnn.deallocate(kp)
                v = ttnn.reshape(vp, (1, B, NKV, HD), memory_config=_L1)
                ttnn.deallocate(vp)

            # QK norm — (1+w), matching prefill/HF (the prior "flat" no-+1 decode band-aided the reshape scramble).
            q = ttnn.multiply(ttnn.rms_norm(q, epsilon=1e-6, memory_config=_L1), tw["q_norm"], memory_config=_L1)
            k = ttnn.multiply(ttnn.rms_norm(k, epsilon=1e-6, memory_config=_L1), tw["k_norm"], memory_config=_L1)

            q = apply_partial_rope_decode(q, cos_tt, sin_tt, NH, B, self.rope_dim)
            k = apply_partial_rope_decode(k, cos_tt, sin_tt, NKV, B, self.rope_dim)

            # SDPA-decode grid: use the real device grid (11x10=110 cores on P150x4), not a
            # hardcoded 64. cores_per_head = grid_total/B (sdpa_decode_program_factory.cpp), so a
            # bigger grid gives each batch row more parallel cores for its KV-reduction. At SHORT
            # context (~4k) the reduction is shallow enough that fixed per-core overhead dominates
            # and this makes ~no difference (B=1: flat; B=8: ~3% worse, both within noise). At LONG
            # context (~64k) the reduction is deep enough that the extra cores are a real win:
            # SdpaDecodeDeviceOperation duration B=8: 1569.9us -> 1396.2us (-11%); B=1: 220.8us ->
            # 215.5us (-2.4%, no regression). Using the full grid unconditionally since it never hurts
            # and helps significantly at long context, where batched decode is otherwise slowest.
            _sdpa_grid = self.mesh.compute_with_storage_grid_size()
            sdpa_dec_cfg = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(_sdpa_grid.x, _sdpa_grid.y),
                exp_approx_mode=False,
                q_chunk_size=0,
                k_chunk_size=0,
            )
            if use_paged:
                # External paged KV: update at cur_pos, then paged SDPA-decode
                keys, values = self.paged_k, self.paged_v
                k_p = ttnn.pad(k, [1, B, 32, HD], [0, 0, 0, 0], 0.0, memory_config=_L1)
                v_p = ttnn.pad(v, [1, B, 32, HD], [0, 0, 0, 0], 0.0, memory_config=_L1)
                ttnn.deallocate(k)
                ttnn.deallocate(v)
                _kv_cfg = self._kv_shard_cfg(B)
                k_sh = ttnn.to_memory_config(k_p, _kv_cfg)
                v_sh = ttnn.to_memory_config(v_p, _kv_cfg)
                ttnn.deallocate(k_p)
                ttnn.deallocate(v_p)
                # paged_update_cache takes bf16/fp32 and casts to bf8 cache; decode K/V stay bf16 (prefill fill needs bf8)
                ttnn.experimental.paged_update_cache(keys, k_sh, update_idxs_tensor=cur_pos_tt, page_table=page_table)
                ttnn.experimental.paged_update_cache(values, v_sh, update_idxs_tensor=cur_pos_tt, page_table=page_table)
                ttnn.deallocate(k_sh)
                ttnn.deallocate(v_sh)
                # Emit to L1: consumed by the L1 sigmoid-gate multiply next (output-only, doesn't
                # change the SDPA reduction), before the wo matmul + all-reduce re-materialize to DRAM.
                attn_out = self._sdpa_decode_paged(q, keys, values, page_table, cur_pos_tt, sdpa_dec_cfg, _L1)
                ttnn.deallocate(q)
            else:
                # Internal per-head KV caches; pad NKV head dim to 32 for tile-aligned update
                for h in range(NKV):
                    k_h = ttnn.slice(k, (0, 0, h, 0), (1, B, h + 1, HD))
                    v_h = ttnn.slice(v, (0, 0, h, 0), (1, B, h + 1, HD))
                    k_hp = ttnn.pad(k_h, [1, B, 32, HD], [0, 0, 0, 0], 0.0)
                    v_hp = ttnn.pad(v_h, [1, B, 32, HD], [0, 0, 0, 0], 0.0)
                    ttnn.deallocate(k_h)
                    ttnn.deallocate(v_h)
                    _kv_cfg = self._kv_shard_cfg(B)
                    k_sh = ttnn.to_memory_config(k_hp, _kv_cfg)
                    v_sh = ttnn.to_memory_config(v_hp, _kv_cfg)
                    ttnn.deallocate(k_hp)
                    ttnn.deallocate(v_hp)
                    ttnn.experimental.paged_update_cache(self.k_caches[h], k_sh, update_idxs_tensor=cur_pos_tt)
                    ttnn.experimental.paged_update_cache(self.v_caches[h], v_sh, update_idxs_tensor=cur_pos_tt)
                    ttnn.deallocate(k_sh)
                    ttnn.deallocate(v_sh)
                ttnn.deallocate(k)
                ttnn.deallocate(v)

                if NKV == 1:
                    k_full, v_full = self.k_caches[0], self.v_caches[0]
                else:
                    k_full = ttnn.concat(self.k_caches, dim=1)
                    v_full = ttnn.concat(self.v_caches, dim=1)

                # Non-paged oracle path (test/generate_tp only): the full-cache SDPA-decode's static CBs
                # grow with max_seq_len and, unbounded (k_chunk_size=0), overrun into the persistent CCL
                # semaphore buffers at the top of L1. Bound the K-chunk to cap the CB footprint (the paged
                # production path reads bounded blocks, so it keeps the auto config).
                nonpaged_sdpa_cfg = ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=(8, 8), exp_approx_mode=False, q_chunk_size=0, k_chunk_size=128
                )
                # Emit to L1: consumed by the L1 sigmoid-gate multiply next (output-only, doesn't
                # change the SDPA reduction), before the wo matmul + all-reduce re-materialize to DRAM.
                attn_out = self._sdpa_decode_full(q, k_full, v_full, cur_pos_tt, nonpaged_sdpa_cfg, _L1)
                ttnn.deallocate(q)

            gated = ttnn.multiply(attn_out, ttnn.sigmoid(gate, memory_config=_L1), memory_config=_L1)
            ttnn.deallocate(attn_out)
            ttnn.deallocate(gate)

            if self._use_nlp_decode_heads:
                gated_flat = self._concat_heads_decode(gated, B)  # consumes + deallocates gated
            else:
                gated_flat = ttnn.reshape(gated, (1, B, NH * HD))
                ttnn.deallocate(gated)

        wo_partial = tpc.ar_ring(self._wo_proj(gated_flat, tw["wo"]))
        ttnn.deallocate(gated_flat)
        wo_partial = ttnn.reshape(wo_partial, (1, 1, B, wo_partial.shape[-1]))
        if tpc.ar_active():  # ep2 QWEN36_CCL_AR
            return tpc.decode_all_reduce(wo_partial, self.tt_ccl, "attn")
        return tt_all_reduce(
            wo_partial,
            self.mesh,
            self.tt_ccl,
            cluster_axis=0,
            dim=3,
            topology=self.args.ccl_topology(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def forward_prefill_paged(
        self,
        x,
        cos_tt,
        sin_tt,
        page_table,
        chunk_page_table=None,
        chunk_start_idx=0,
        chunk_start_idx_tensor=None,
        user_id=0,
    ):
        """Paged-KV prefill for one chunk: fill cache + chunked SDPA over prior chunks.

        x is K-sharded when the fused in-proj path is active (same contract as ``forward_prefill``).
        chunk_start_idx_tensor: optional device offset for FLEXIBLE chunked SDPA (one program
        per trace/bucket). chunk_start_idx (int) still sizes the page table host-side.
        """
        assert self.use_paged and self.paged_k is not None, "forward_prefill_paged requires a bound paged KV cache"
        tw, NH, NKV, HD = self.tw, self.NH, self.NKV, self.HD
        if chunk_start_idx is None:
            chunk_start_idx = 0
        S = x.shape[-2]

        qg, kp, vp = self._qkv(x)

        q, gate_flat, k, v = self._make_heads(qg, kp, vp, S)

        q = ttnn.multiply(
            ttnn.rms_norm(q, epsilon=1e-6, memory_config=ttnn.L1_MEMORY_CONFIG),
            tw["q_norm"],
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        k = ttnn.multiply(
            ttnn.rms_norm(k, epsilon=1e-6, memory_config=ttnn.L1_MEMORY_CONFIG),
            tw["k_norm"],
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        q = apply_partial_rope_prefill(q, cos_tt, sin_tt, NH, self.rope_dim)
        k = apply_partial_rope_prefill(k, cos_tt, sin_tt, NKV, self.rope_dim)

        # bf8 SDPA: paged_fill_cache doesn't cast — cast K/V to cache dtype before fill
        # ep2 t3c: cast to the CACHE dtype (QWEN_SDPA_KV4=1 makes it bfloat4_b; bf8 data in a bf4 cache was garbage)
        _kvd = self.paged_k.dtype if self.paged_k is not None else (ttnn.bfloat8_b if self._sdpa_bf8 else k.dtype)
        if self._sdpa_bf8 or _kvd != k.dtype:
            _k8 = ttnn.typecast(k, _kvd)
            ttnn.deallocate(k)
            k = _k8
            _v8 = ttnn.typecast(v, _kvd)
            ttnn.deallocate(v)
            v = _v8

        # Fill this chunk into the paged cache
        k_paged, v_paged = self.paged_k, self.paged_v
        block_size = k_paged.shape[2]
        fill_page_table = chunk_page_table if chunk_page_table is not None else page_table
        page_len = fill_page_table.shape[1] * block_size
        if page_len < S:
            k_fill = ttnn.slice(k, (0, 0, 0, 0), (1, NKV, page_len, HD))
            v_fill = ttnn.slice(v, (0, 0, 0, 0), (1, NKV, page_len, HD))
        else:
            k_fill, v_fill = k, v
        ttnn.experimental.paged_fill_cache(k_paged, k_fill, fill_page_table, batch_idx=user_id)
        ttnn.experimental.paged_fill_cache(v_paged, v_fill, fill_page_table, batch_idx=user_id)
        if page_len < S:
            ttnn.deallocate(k_fill)
            ttnn.deallocate(v_fill)
        ttnn.deallocate(k)
        ttnn.deallocate(v)

        # Chunked SDPA over paged cache; keep Q bf16 unless bf8 mode (QWEN_SDPA_BF8=1), which also
        # makes the KV cache bf8 -> full bf8 matmul
        if self._sdpa_bf8:
            q8 = ttnn.typecast(q, dtype=ttnn.bfloat8_b)
            ttnn.deallocate(q)
        else:
            q8 = q

        # chunk_start_idx % q_chunk_size == 0; FLEXIBLE path uses one program per trace.
        # q/k_chunk=128 is valid (chunk_start always divisible by 2048) and faster than 64/256.
        if chunk_start_idx_tensor is not None:
            qk_chunk = 128
        else:
            cap = 128 if S >= 2048 else 64  # 128 beats 256
            qk_chunk = cap if not chunk_start_idx else min(cap, chunk_start_idx & -chunk_start_idx)
        # Full BH grid for SDPA perf (bit-identical to 8×8; see test_tp_chunked_prefill_pcc_sweep)
        # pf4 QWEN36_SDPA_QCHUNK (flexible path only): a larger q chunk, k chunk unchanged (same online-softmax steps per row)
        _qc = int(os.environ.get("QWEN36_SDPA_QCHUNK", "0")) if chunk_start_idx_tensor is not None else 0
        # ep5 tp4b (default off, NUMERICS changes, measurement switches): QWEN36_SDPA_PF_EXPAPPROX=1 = the op's exp
        # approximation; QWEN36_SDPA_PF_FID=lofi = LoFi math for the chunked prefill SDPA (default HiFi2)
        _pf_fid = os.environ.get("QWEN36_SDPA_PF_FID", "")
        _pf_cc = self.compute_cfg
        if _pf_fid == "lofi":
            _pf_cc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True,
                                                      fp32_dest_acc_en=True, packer_l1_acc=True)
        sdpa_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.mesh.compute_with_storage_grid_size(),
            exp_approx_mode=os.environ.get("QWEN36_SDPA_PF_EXPAPPROX", "0") == "1",
            q_chunk_size=_qc if _qc and S % _qc == 0 else qk_chunk,
            k_chunk_size=qk_chunk,
        )

        # Pad page table to cover Q+offset and satisfy stick-size % 32 (extra blocks masked by causality)
        sdpa_page_table = page_table
        needed_blocks = (S + chunk_start_idx + block_size - 1) // block_size
        target_blocks = max(needed_blocks, page_table.shape[-1])
        target_blocks = ((target_blocks + 31) // 32) * 32
        if page_table.shape[-1] < target_blocks:
            zeros_pad = ttnn.zeros(
                (page_table.shape[0], target_blocks - page_table.shape[-1]),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            sdpa_page_table = ttnn.concat([page_table, zeros_pad], dim=-1)
            ttnn.deallocate(zeros_pad)

        if chunk_start_idx_tensor is not None:
            attn = ttnn.transformer.chunked_scaled_dot_product_attention(
                input_tensor_q=q8,
                input_tensor_k=k_paged,
                input_tensor_v=v_paged,
                page_table_tensor=sdpa_page_table,
                chunk_start_idx_tensor=chunk_start_idx_tensor,
                compute_kernel_config=_pf_cc,
                program_config=sdpa_cfg,
            )
        else:
            attn = ttnn.transformer.chunked_scaled_dot_product_attention(
                input_tensor_q=q8,
                input_tensor_k=k_paged,
                input_tensor_v=v_paged,
                page_table_tensor=sdpa_page_table,
                chunk_start_idx=chunk_start_idx,
                compute_kernel_config=_pf_cc,
                program_config=sdpa_cfg,
            )
        if sdpa_page_table is not page_table:
            ttnn.deallocate(sdpa_page_table)
        ttnn.deallocate(q8)

        # Concat heads first, then gate (flat gate matches concat column order); see forward_prefill.
        attn = self._concat_heads(attn)
        # concat(attn)+sigmoid(gate) in L1; gated stays DRAM (feeds the wo matmul_reduce_scatter — an L1
        # CCL activation risks clashing with its CBs).
        gated = ttnn.multiply(
            attn, ttnn.sigmoid(gate_flat, memory_config=ttnn.L1_MEMORY_CONFIG), memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.deallocate(attn)
        ttnn.deallocate(gate_flat)
        partial = tpc.trim_dim(self._wo_proj(gated, tw["wo"]), self.args.dim)  # ep5 tp3: ring-only N padding
        ttnn.deallocate(gated)
        if tpc.pf_rs4_enabled():  # pf4: 4-link prefill reduce-scatter (bit-identical)
            return tpc.prefill_reduce_scatter(partial, self.mesh, self.tt_ccl, self.args.ccl_topology())
        return tt_all_reduce(
            partial,
            self.mesh,
            self.tt_ccl,
            cluster_axis=0,
            dim=3,
            topology=self.args.ccl_topology(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
