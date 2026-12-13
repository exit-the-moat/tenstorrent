"""Q4_LONG_BF8=1 (default OFF): Unified 3-pillar zero-copy bfloat8_b 1M QSA integration adapter.

Connects ALL 3 Blackhole 1M-context bfloat8_b kernel modules into FlashQSA, TPDecoder (M=1),
and DF2Verify (R=8) with zero baseline regression when Q4_LONG_BF8=0:
  - Card 0 (`fl_qsa_long_bf8`):          LongKVStoreBF8(layout="blk4", 5.35 GiB/card @ 1M TP2) +
                                         qsa_write_decode_bf8 + qsa_sparse_verify_bf8 (0.44 ms M=1 / 1.35 ms R=8 x10L)
  - Card 1 (`fl_qsa_idx_turbo`):         IdxStoreBF8(340 MiB/card @ 1M) + 1-op qsa_idx_ring_pack_dm +
                                         zero-op LongStepViews + 1-pass bf8 decode indexer + 110c RISC-V Top-512 +
                                         SP2 110c SFPU bitmask prefill Top-512 (0 MB score scratch!)
  - Card 2 (`fl_qsa_prefill_sparse_bf8`): ZERO-COPY blk4 kv_write_bf8 + 110c prefill_sparse_qsa_bf8
                                         (40.9-42.7 ms x10L FLAT 16k -> 1M!)
"""
import importlib
import os
import ttnn

ENABLED = lambda: os.environ.get("Q4_LONG_BF8", "0") == "1"


def _load_mod(name, override=None, optional=False):
    if override is not None:
        return override
    try:
        return importlib.import_module(name)
    except ImportError as e:
        if optional:
            return None
        raise ImportError(
            f"Q4_LONG_BF8=1 requires module '{name}' (from the long-context bf8 merge): {e}"
        ) from e


def prepare_model_step(mdl, positions, R=None):
    """Update shared persistent LongKVGatherScratch (pos_dev, curpos_dev), IdxTurbo vlen_dev,
    AND LongStepViews (cos256/sin256/cos128/sin128/bcs_rm) ONCE per step outside trace.
    Zero-cost no-op when Q4_LONG_BF8=0.
    """
    info = getattr(mdl, "_long_bf8_step_info", None)
    if info is False:
        return None
    if info is None:
        info = False
        for lay in getattr(mdl, "layers", ()):
            if lay.get("type") == "full_attention":
                lb = getattr(lay["mix"], "_long_bf8", None)
                if lb is not None:
                    info = (lb.kv_store, lb.idx_mod, lb.dev)
                    break
        mdl._long_bf8_step_info = info
        if info is False:
            return None

    store0, idx_mod, dev = info
    import fl_qsa_long_bf8
    pos_dev, curpos_dev = fl_qsa_long_bf8.prepare_sparse_step(store0, positions, R=R)
    if idx_mod is not None:
        plist = [int(positions)] if isinstance(positions, int) else [int(p) for p in positions]
        R_eff = len(plist) if R is None else int(R)
        vlens = [(p + 1) // 4 for p in plist]
        idx_mod.prepare_vlen_step(dev, vlens, R=R_eff)
        sv = idx_mod.get_step_views(dev, R=R_eff)
        sv.prepare(plist, mdl.cos_all, mdl.sin_all)
    return pos_dev, curpos_dev


class LongBF8Backend:
    """Per-QSA-layer 3-pillar zero-copy blk4 bfloat8_b 1M KV + bf8 k_idx adapter."""

    def __init__(
        self,
        qsa,
        dev,
        sessions,
        max_ctx,
        chunk,
        kv_mod=None,
        idx_mod=None,
        pf_mod=None,
        layout=None,
    ):
        self.qsa = qsa
        self.dev = dev
        self.sessions = int(sessions)
        assert self.sessions == 1, f"LongBF8Backend currently supports sessions=1, got {sessions}"
        self.max_ctx = int(max_ctx)
        self.chunk = int(chunk)
        self.layout = (layout or os.environ.get("Q4_LONG_BF8_LAYOUT", "blk4")).lower()
        assert self.layout in ("blk4", "tile32"), f"Unknown Q4_LONG_BF8_LAYOUT={self.layout!r}"

        self.kv_mod = _load_mod("fl_qsa_long_bf8", kv_mod)
        self.pf_mod = _load_mod("fl_qsa_prefill_sparse_bf8", pf_mod)
        want_idx = os.environ.get("Q4_LONG_IDX_TURBO", "1") == "1"
        self.idx_mod = _load_mod("fl_qsa_idx_turbo", idx_mod, optional=True) if want_idx else None
        self.has_idx_mod = self.idx_mod is not None

        # Pillar 1 & 3 (Card 0 + Card 2): ONE shared zero-copy blk4 bfloat8_b 1M KV store (5.35 GiB/card @ 1M TP2)
        self.kv_store = self.kv_mod.LongKVStoreBF8(
            dev, max_ctx=self.max_ctx, nkv=qsa.nkv, hd=256, max_r=8, layout=self.layout
        )
        qsa._sbf8_ext_kv = (self.kv_store.k, self.kv_store.v, (self.layout == "tile32"))

        # Pillar 2 (Card 1): Compact bfloat8_b 1M k_idx store (340 MiB/card across 10L @ 1M!)
        if self.has_idx_mod:
            self.idx_store = self.idx_mod.IdxStoreBF8(dev, max_tokens=self.max_ctx + self.chunk, alloc_tail=False)
            # Cache ROW_MAJOR ikn [1, 1, 1, 128] (256 B) for 1-op qsa_idx_ring_pack_dm!
            ikn_t = ttnn.reshape(qsa.ikn, (1, 1, 1, 128))
            self.ikn_rm = ttnn.to_layout(ikn_t, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            self.idx_store = None
            self.ikn_rm = None

        self.sdpa_fid = os.environ.get("Q4_LONG_BF8_FID", "HiFi2")
        self.idx_dec_fid = os.environ.get("Q4_LONG_IDX_DEC_FID", "HiFi2")
        self.idx_pf_fid = os.environ.get("Q4_LONG_IDX_PF_FID", "LoFi")
        self.use_qkv_wall = os.environ.get("Q4_LONG_QKV_WALL", "1") == "1"
        self.score_nb_override = None

    def set_depth_cap(self, depth_pos):
        nb_cap = (((int(depth_pos) + 256) // 4 + 31) // 32) * 32
        nb_max = getattr(self.idx_store, "max_blocks", self.max_ctx // 4)
        self.score_nb_override = min(nb_cap, nb_max)
        return self.score_nb_override

    def reset(self, session=None):
        if hasattr(self.kv_store, "reset"):
            self.kv_store.reset(session)
        if self.idx_store is not None and hasattr(self.idx_store, "reset"):
            self.idx_store.reset()

    def prefill(self, x, session, start, valid, cos, sin):
        qsa = self.qsa
        S = int(x.shape[-2])
        dmax = int(os.environ.get("PFL_DENSE_MAX_LK", "8192"))
        if hasattr(self.pf_mod, "qsa_prefill_sparse_bf8"):
            if start + S <= dmax and hasattr(self.pf_mod, "prefill_dense_bf8"):
                out = self.pf_mod.prefill_dense_bf8(
                    qsa, self.kv_store, self.idx_store, x, session, start, valid, cos, sin
                )
            else:
                out = self.pf_mod.qsa_prefill_sparse_bf8(
                    qsa, self.kv_store, self.idx_store, self.kv_mod, self.idx_mod,
                    x, session, start, valid, cos, sin,
                )
            qsa.pos[session] = start + valid
            return out

        import fl_qsa_turbo
        if start + S <= dmax:
            return fl_qsa_turbo.prefill_turbo(qsa, x, session, start, valid, cos, sin)
        return fl_qsa_turbo.prefill_turbo_sparse(qsa, x, session, start, valid, cos, sin)

    def _qkv_fast(self, x, cos, sin, cos128, sin128):
        """1-matmul QKV+gate+indexer projection reusing qsa._pf_wall [H, 5248] (zero extra DRAM!)."""
        qsa = self.qsa
        from flash_qsa import HD, IDXH, IDXD, ROPE_FAST, _rope1, apply_rotary_pos_emb_ttnn
        S = int(x.shape[-2])
        nh, nkv = qsa.nh, qsa.nkv
        if (not self.use_qkv_wall) or (qsa._pf_wall is None) or (not ROPE_FAST):
            return qsa._qkv(x, cos, sin, cos128, sin128)
        f = qsa.mm(x, qsa._pf_wall, compute_kernel_config=qsa.ckc)
        c0 = 0
        c1 = nh * HD
        c2 = c1 + nkv * HD
        c3 = c2 + nkv * HD
        c4 = c3 + nh * HD
        c5 = c4 + IDXH * IDXD
        c6 = c5 + IDXD
        q_sl = ttnn.slice(f, [0, 0, 0, c0], [1, 1, S, c1])
        k_sl = ttnn.slice(f, [0, 0, 0, c1], [1, 1, S, c2])
        v_sl = ttnn.slice(f, [0, 0, 0, c2], [1, 1, S, c3])
        gate = ttnn.slice(f, [0, 0, 0, c3], [1, 1, S, c4])
        qi_sl = ttnn.slice(f, [0, 0, 0, c4], [1, 1, S, c5])
        ki = ttnn.slice(f, [0, 0, 0, c5], [1, 1, S, c6])
        if S == 1:
            q = ttnn.reshape(q_sl, (1, nh, 1, HD))
            k = ttnn.reshape(k_sl, (1, nkv, 1, HD))
            v = ttnn.reshape(v_sl, (1, nkv, 1, HD))
            qi = ttnn.reshape(qi_sl, (1, IDXH, 1, IDXD))
        else:
            q = ttnn.transpose(ttnn.reshape(q_sl, (1, S, nh, HD)), 1, 2)
            k = ttnn.transpose(ttnn.reshape(k_sl, (1, S, nkv, HD)), 1, 2)
            v = ttnn.transpose(ttnn.reshape(v_sl, (1, S, nkv, HD)), 1, 2)
            qi = ttnn.transpose(ttnn.reshape(qi_sl, (1, S, IDXH, IDXD)), 1, 2)
        q = _rope1(ttnn.rms_norm(q, weight=qsa.qn, epsilon=1e-6), cos, sin)
        k = _rope1(ttnn.rms_norm(k, weight=qsa.kn, epsilon=1e-6), cos, sin)
        qi = _rope1(ttnn.rms_norm(qi, weight=qsa.iqn, epsilon=1e-6), cos128, sin128)
        return q, gate, k, v, qi, ki

    def decode_rows(self, x, session, steps, longs, after_row=None):
        """Trace-safe unified M=1 (Plain decode) and R=8 (DFlash2 verify) 3-pillar zero-copy blk4 sparse QSA."""
        qsa = self.qsa
        R = int(x.shape[-2])
        from flash_qsa import ROPE_FAST, ATT_OUT, HD, IDXH, IDXD, TOPB

        if self.has_idx_mod:
            # ZERO-OP step views: cos256/sin256/cos128/sin128/bcs_rm already uploaded outside trace!
            sv = self.idx_mod.get_step_views(self.dev, R=R)
            q, gate, k, v, qi, ki = self._qkv_fast(x, sv.cos256, sv.sin256, sv.cos128, sv.sin128)

            # 1. Card 0: Zero-touch byte-patch decode write into shared blk4 1M KV store
            pos_dev, curpos_dev = self.kv_store.scratch.get_step_tensors(R)
            self.kv_mod.qsa_write_decode_bf8(self.kv_store, k, v, pos_dev, R=R)

            # 2. Card 1: 1-op fused ring + mean4 + ikn + RoPE + kcw + bf8 pack -> k_pages (~15 us!)
            self.idx_mod.idx_ring_pack_decode(self.dev, ki, self.idx_store, self.ikn_rm, sv.bcs_rm, pos_dev, r_rows=R)
            if after_row is not None and R > 1:
                for r in range(R - 1):
                    after_row(r)

            # 3. Card 1: 110c 1-pass bf8 indexer + Top-512
            vlen_dev = self.idx_mod.get_vlen_dev(self.dev, R)
            blk_ids = self.idx_mod.idx_topk_decode(
                self.dev, qi, self.idx_store, vlen_dev,
                r_rows=R, fid=self.idx_dec_fid, fp32_acc=True, topk=TOPB,
            )
        else:
            vs = [st.views() for st in steps]
            cos = vs[0].cos if R == 1 else ttnn.concat([v.cos for v in vs], dim=2)
            sin = vs[0].sin if R == 1 else ttnn.concat([v.sin for v in vs], dim=2)
            cos128 = sin128 = None
            if ROPE_FAST:
                cos128 = vs[0].cos128 if R == 1 else ttnn.concat([v.cos128 for v in vs], dim=2)
                sin128 = vs[0].sin128 if R == 1 else ttnn.concat([v.sin128 for v in vs], dim=2)
            q, gate, k, v, qi, ki = self._qkv_fast(x, cos, sin, cos128, sin128)
            pos_dev, curpos_dev = self.kv_store.scratch.get_step_tensors(R)
            self.kv_mod.qsa_write_decode_bf8(self.kv_store, k, v, pos_dev, R=R)
            for r in range(R):
                ki_r = ki if R == 1 else ttnn.slice(ki, [0, 0, r, 0], [1, 1, r + 1, IDXD])
                qsa._windows_idx(ki_r, session, vs[r])
                if after_row is not None and r < R - 1:
                    after_row(r)
            qiR = ttnn.concat([qi, qsa._zeros([1, IDXH, 32 - R, IDXD])], dim=2)
            sc_nb = self.score_nb_override or getattr(qsa, "_score_nb_override", None) or (qsa.nb + qsa.kpad - 32)
            sc = ttnn.experimental.indexer_score_dsa(
                qiR, qsa.kc, qsa._w(32), chunk_start_idx=sc_nb, cache_batch_idx=session
            )
            if sc.dtype != ttnn.bfloat16:
                sc = ttnn.typecast(sc, ttnn.bfloat16)
            if R == 1:
                sc0 = ttnn.slice(sc, [0, 0, 0, 0], [1, 1, 1, sc.shape[-1]])
                tb = ttnn.experimental.topk_large_indices(sc0, k=TOPB, valid_length_tensor=vs[0].vlen)
                blk_ids = ttnn.slice(tb, [0, 0, 0, 0], [1, 1, 1, TOPB])
            else:
                bs = []
                for r in range(R):
                    scr = ttnn.slice(sc, [0, 0, r, 0], [1, 1, r + 1, sc.shape[-1]])
                    tb = ttnn.experimental.topk_large_indices(scr, k=TOPB, valid_length_tensor=vs[r].vlen)
                    bs.append(ttnn.slice(tb, [0, 0, 0, 0], [1, 1, 1, TOPB]))
                blk_ids = ttnn.concat(bs, dim=2)

        # 4. Card 0: Zero-unpack blk4 sparse gather + compact bf8 PagedSDPA -> [1, R, NH, 256]
        q_dec = ttnn.reshape(q, (1, 1, qsa.nh, HD)) if R == 1 else ttnn.transpose(q, 1, 2)
        o = self.kv_mod.qsa_sparse_verify_bf8(
            self.kv_store,
            q_dec,
            blk_ids,
            pos_dev,
            curpos_dev,
            R=R,
            scale=qsa.scale,
            fid=self.sdpa_fid,
            out_mc=ttnn.DRAM_MEMORY_CONFIG,
        )
        o = ttnn.reshape(o, (1, 1, R, qsa.nh * HD))

        # 5. Output gate + wo projection (DramLin wod if built)
        if ATT_OUT:
            o = ttnn.multiply(o, gate, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
        else:
            o = ttnn.multiply(o, ttnn.sigmoid(gate))
        if qsa.wod is not None and R <= 32:
            return qsa.wod(o)
        return qsa.mm(o, qsa.wo, compute_kernel_config=qsa.ckc)
