# flash1: two consecutive decode rows of one GDN layer in one call (speculative-decode verify). Same op sequence as
# tt-metal's gated_deltanet_forward_ttnn decode path as flash_tp builds it (qkv projection -> fused causal conv in
# place -> split -> a/b projection -> beta, decay -> in-place recurrence -> gated RMSNorm -> clip -> out projection),
# but the projections, gates, norm and out projection run once on both rows; the conv and the recurrence run row 0,
# then copy the conv / recurrent state to the snapshot buffers (rollback point), then row 1.
#
# DF2_GDNFUSE=1 (fr1 lever): the per-row recurrence calls are replaced by ONE ttnn.transformer.
# fused_recurrent_gated_delta_rule over all R rows (one Tensix core per value head, state carried on-core,
# fp32/HiFi4), with output_per_token_state=True. The per-token state [1,R,nv,dk,dv] is held on the module
# (g._fused_states) and flash_tp_spec.restore() slices the accepted row from it — no per-row rec snapshot copies.
# The conv stays per row (its shift register is inherently sequential) and keeps the per-row conv snapshots.
# Decode (R=1) uses the same op via fl_gdnq.gdn_rows_q -> gdn_rows, so decode and verify share the math.
import os

import ttnn
import mmcfg
from models.experimental.gated_attention_gated_deltanet.tt.ttnn_gated_deltanet import (
    _causal_conv1d_decode_t1_inplace, _seq_memory_config, rms_norm_gated_ttnn)
from models.experimental.gated_attention_gated_deltanet.tt.ttnn_delta_rule_ops import (
    recurrent_gated_delta_rule_decode_inplace_ttnn, fused_recurrent_gated_delta_rule_ttnn)

GDN_FUSE = os.environ.get("DF2_GDNFUSE", "0") == "1"


def gdn_two_rows(g, x, snap_rec, snap_conv):
    return gdn_rows(g, x, [(snap_rec, snap_conv)])


def _copy_into(src, dst):
    """ttnn.copy with the dtype of dst (the module state buffer may be bf16)."""
    if src.dtype != dst.dtype:
        src = ttnn.typecast(src, dst.dtype)
    ttnn.copy(src, dst)


_SAID = {}


def fused_recurrence_rows(g, q, k, v, beta, dec):
    if not _SAID.get('f'):
        _SAID['f'] = 1; print('[fr1] fused_recurrence_rows active, R=%d' % q.shape[1], flush=True)
    """One fused recurrence over R rows of one GDN layer (DF2_GDNFUSE=1).

    q/k [1,R,nv,dk] (GQA-expanded), v [1,R,nv,dv], beta/dec [1,R,nv]; g.recurrent_state is advanced in place and
    the per-token state [1,R,nv,dk,dv] is kept on g._fused_states for rollback. Returns o [1,R,nv,dv]."""
    R = q.shape[1]
    nv, dk, dv = g.num_v_heads, g.head_k_dim, g.head_v_dim
    o, st = fused_recurrent_gated_delta_rule_ttnn(
        q, k, v, beta, dec, scale=dk ** -0.5, initial_state=g.recurrent_state, device=g.device,
        output_per_token_state=R > 1, high_precision=True)
    if R > 1:
        g._fused_states = st
        last = ttnn.reshape(ttnn.slice(st, [0, R - 1, 0, 0, 0], [1, R, nv, dk, dv]), [1, nv, dk, dv])
        _copy_into(last, g.recurrent_state)
    else:
        _copy_into(st, g.recurrent_state)
    if o.dtype == ttnn.float32:                 # composite returns bf16; keep the downstream dtypes identical
        o = ttnn.typecast(o, ttnn.bfloat16)
    return o


def gdn_rows(g, x, snaps):
    """x [1, 2, H] (rows = positions p, p+1 of one session) -> output [1, 2, H]. g.recurrent_state and
    g.fused_conv_state are updated in place to the state after row 1; the state after row 0 lands in the snapshots."""
    w, mc_row = g.weights, _seq_memory_config(1)
    mc = mc_row
    ckc = g.compute_kernel_config_decode
    nh, nv, dk, dv = g.num_heads, g.num_v_heads, g.head_k_dim, g.head_v_dim
    q_dim, k_dim = g.cfg.q_dim, g.cfg.k_dim
    R = x.shape[1]
    qkv2 = mmcfg._Proxy.linear(x, w.qkv_proj_weight, memory_config=mc, compute_kernel_config=ckc)          # [1, 2, 5120]
    ab2 = mmcfg._Proxy.linear(x, w.ab_proj_weight, memory_config=mc, compute_kernel_config=ckc)
    gate2 = mmcfg._Proxy.linear(x, w.g_proj_weight, memory_config=mc, compute_kernel_config=ckc)
    a2 = ttnn.to_layout(ab2[:, :, :nv], ttnn.TILE_LAYOUT)
    beta2 = ttnn.sigmoid(ttnn.to_layout(ab2[:, :, nv:], ttnn.TILE_LAYOUT), memory_config=mc)
    dec2 = ttnn.multiply(w.A_neg, ttnn.softplus(ttnn.add(a2, w.dt_bias, memory_config=mc), memory_config=mc), memory_config=mc)
    outs = []
    qs, ks, vs, bs, ds = [], [], [], [], []
    for r in range(R):
        qkv = qkv2[:, r:r + 1, :]
        qkv, _ = _causal_conv1d_decode_t1_inplace(qkv, g.fused_conv_state, g.conv_kernel_size, g.device, memory_config=mc,
                                                  weight_taps=w.fused_conv_weight_taps, bias_dev=w.fused_conv_bias_dev)
        q = ttnn.to_layout(qkv[:, :, :q_dim], ttnn.TILE_LAYOUT)
        k = ttnn.to_layout(qkv[:, :, q_dim:q_dim + k_dim], ttnn.TILE_LAYOUT)
        v = ttnn.to_layout(qkv[:, :, q_dim + k_dim:], ttnn.TILE_LAYOUT)
        q = ttnn.reshape(q, [1, 1, nh, dk], memory_config=mc)
        k = ttnn.reshape(k, [1, 1, nh, dk], memory_config=mc)
        v = ttnn.reshape(v, [1, 1, nv, dv], memory_config=mc)
        if nv > nh:
            q = ttnn.repeat_interleave(q, nv // nh, dim=2)
            k = ttnn.repeat_interleave(k, nv // nh, dim=2)
        beta = beta2[:, r:r + 1, :]
        dec = dec2[:, r:r + 1, :]
        if GDN_FUSE:
            qs.append(q); ks.append(k); vs.append(v); bs.append(beta); ds.append(dec)
            if r < R - 1:                               # conv state after row r (rec state comes from the fused op)
                ttnn.copy(g.fused_conv_state, snaps[r][1])
        else:
            o, _ = recurrent_gated_delta_rule_decode_inplace_ttnn(q=q, k=k, v=v, beta=beta, g=dec,
                                                                 state_buffer=g.recurrent_state, device=g.device)
            outs.append(o)
            if r < R - 1:                               # state after row r: the rollback point when r + 1 rows are kept
                ttnn.copy(g.recurrent_state, snaps[r][0])
                ttnn.copy(g.fused_conv_state, snaps[r][1])
    if GDN_FUSE:
        cat = (lambda xs: xs[0]) if R == 1 else (lambda xs: ttnn.concat(xs, dim=1, memory_config=mc))
        o = fused_recurrence_rows(g, cat(qs), cat(ks), cat(vs), cat(bs), cat(ds))                 # [1, R, nv, dv]
    else:
        o = ttnn.concat([ttnn.reshape(t, [1, 1, nv, dv], memory_config=mc) for t in outs], dim=1)  # [1, 2, nv, dv]
    gate = ttnn.reshape(gate2, [1, R, nv, dv], memory_config=mc)
    o = rms_norm_gated_ttnn(o, gate, w.o_norm_weight, eps=g.norm_eps, memory_config=mc)
    o = ttnn.clip(o, min=-1e4, max=1e4, memory_config=mc)
    o = ttnn.reshape(o, [1, R, nv * dv], memory_config=mc)
    o = ttnn.to_memory_config(o, mc)
    return mmcfg._Proxy.linear(o, w.o_proj_weight, memory_config=mc, compute_kernel_config=ckc)


def gdn_rows_bp(g, x, snaps):
    """Batched-prep variant of gdn_rows (DF2_GDNBP=1). Conv once over the R rows in the per-row tap order, the
    q/k/v split/layout/reshape/repeat once at R rows; the delta-rule recurrence stays per row and the snapshots keep
    the per-row semantics (conv state after row r = rows r+1..r+3 of the padded window)."""
    w, mc = g.weights, _seq_memory_config(1)
    ckc = g.compute_kernel_config_decode
    nh, nv, dk, dv = g.num_heads, g.num_v_heads, g.head_k_dim, g.head_v_dim
    q_dim, k_dim = g.cfg.q_dim, g.cfg.k_dim
    R = x.shape[1]
    qkv2 = mmcfg._Proxy.linear(x, w.qkv_proj_weight, memory_config=mc, compute_kernel_config=ckc)
    ab2 = mmcfg._Proxy.linear(x, w.ab_proj_weight, memory_config=mc, compute_kernel_config=ckc)
    gate2 = mmcfg._Proxy.linear(x, w.g_proj_weight, memory_config=mc, compute_kernel_config=ckc)
    a2 = ttnn.to_layout(ab2[:, :, :nv], ttnn.TILE_LAYOUT)
    beta2 = ttnn.sigmoid(ttnn.to_layout(ab2[:, :, nv:], ttnn.TILE_LAYOUT), memory_config=mc)
    dec2 = ttnn.multiply(w.A_neg, ttnn.softplus(ttnn.add(a2, w.dt_bias, memory_config=mc), memory_config=mc), memory_config=mc)
    K = g.conv_kernel_size
    xp = ttnn.concat([g.fused_conv_state, qkv2], dim=1, memory_config=mc)          # [1, K-1+R, D]
    co = ttnn.multiply(ttnn.to_layout(xp[:, K - 1:], ttnn.TILE_LAYOUT), w.fused_conv_weight_taps[K - 1], memory_config=mc)
    for k in range(K - 1):
        s_k = ttnn.to_layout(xp[:, k:k + R, :], ttnn.TILE_LAYOUT)
        co = ttnn.add(co, ttnn.multiply(s_k, w.fused_conv_weight_taps[k], memory_config=mc), memory_config=mc)
    if w.fused_conv_bias_dev is not None:
        co = ttnn.add(co, w.fused_conv_bias_dev, memory_config=mc)
    co = ttnn.silu(co, memory_config=mc)
    ns = ttnn.to_layout(xp[:, R:R + K - 1, :], ttnn.TILE_LAYOUT)
    ttnn.copy(ns, g.fused_conv_state)
    ttnn.deallocate(ns)
    q = ttnn.to_layout(co[:, :, :q_dim], ttnn.TILE_LAYOUT)
    k = ttnn.to_layout(co[:, :, q_dim:q_dim + k_dim], ttnn.TILE_LAYOUT)
    v = ttnn.to_layout(co[:, :, q_dim + k_dim:], ttnn.TILE_LAYOUT)
    q = ttnn.reshape(q, [1, R, nh, dk], memory_config=mc)
    k = ttnn.reshape(k, [1, R, nh, dk], memory_config=mc)
    v = ttnn.reshape(v, [1, R, nv, dv], memory_config=mc)
    if nv > nh:
        q = ttnn.repeat_interleave(q, nv // nh, dim=2)
        k = ttnn.repeat_interleave(k, nv // nh, dim=2)
    if GDN_FUSE:
        # DF2_GDNFUSE: one fused call over the R rows; the conv snapshots keep the per-row semantics for restore().
        o = fused_recurrence_rows(g, q, k, v, beta2, dec2)
        for r in range(R - 1):
            cs = ttnn.to_layout(xp[:, r + 1:r + K, :], ttnn.TILE_LAYOUT)
            ttnn.copy(cs, snaps[r][1])
            ttnn.deallocate(cs)
    else:
        outs = []
        for r in range(R):
            qr = q if R == 1 else ttnn.slice(q, [0, r, 0, 0], [1, r + 1, nv, dk], memory_config=mc)
            kr = k if R == 1 else ttnn.slice(k, [0, r, 0, 0], [1, r + 1, nv, dk], memory_config=mc)
            vr = v if R == 1 else ttnn.slice(v, [0, r, 0, 0], [1, r + 1, nv, dv], memory_config=mc)
            o, _ = recurrent_gated_delta_rule_decode_inplace_ttnn(q=qr, k=kr, v=vr, beta=beta2[:, r:r + 1, :],
                                                                 g=dec2[:, r:r + 1, :], state_buffer=g.recurrent_state,
                                                                 device=g.device)
            outs.append(o)
            if r < R - 1:
                ttnn.copy(g.recurrent_state, snaps[r][0])
                cs = ttnn.to_layout(xp[:, r + 1:r + K, :], ttnn.TILE_LAYOUT)            # conv state after row r
                ttnn.copy(cs, snaps[r][1])
                ttnn.deallocate(cs)
        o = ttnn.concat([ttnn.reshape(t, [1, 1, nv, dv], memory_config=mc) for t in outs], dim=1)
    gate = ttnn.reshape(gate2, [1, R, nv, dv], memory_config=mc)
    o = rms_norm_gated_ttnn(o, gate, w.o_norm_weight, eps=g.norm_eps, memory_config=mc)
    o = ttnn.clip(o, min=-1e4, max=1e4, memory_config=mc)
    o = ttnn.reshape(o, [1, R, nv * dv], memory_config=mc)
    o = ttnn.to_memory_config(o, mc)
    return mmcfg._Proxy.linear(o, w.o_proj_weight, memory_config=mc, compute_kernel_config=ckc)
