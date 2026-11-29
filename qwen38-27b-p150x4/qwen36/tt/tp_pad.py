# SPDX-License-Identifier: Apache-2.0
# vid3 (ep5): exact zero padding for tensor parallelism on meshes whose size does not divide a model's dimensions
# (any card count N: 3, 5, 6, 7, ... ; no padding when N already divides, e.g. 2, 4, 8). Every padded size is
# computed from N at load time. Model-agnostic helpers + small per-model specs.
#
# Method (every padded value is a zero, so the math is unchanged):
#   * Linear layers: zero rows (extra outputs) / zero columns (extra inputs). Extra outputs stay exactly 0 through
#     zero-bias paths, so the next layer's zero columns never see a non-zero value.
#   * Heads: whole dummy heads (zero q/k/v rows, zero out-projection columns, zero gate rows). With the dummy heads
#     appended at the end, a padded head dim and a padded channel dim share the same index map (append zeros).
#   * RMSNorm over a padded row: rms_p(x) uses the mean over Np >= N channels. Exact fix:
#       x / sqrt(S/N + eps) = sqrt(N/Np) * x / sqrt(S/Np + eps*N/Np)
#     i.e. eps' = eps * N/Np and a weight sqrt(N/Np) on the real channels (0 on the pads) -> rmsnorm_fold().
#   * LayerNorm over a padded row: centre with the logical mean (sum / N), mask the pads, then the folded RMSNorm.
#   * Chunked tensors (AdaLN linears producing k x D, fused qkv): pad every chunk separately -> pad_chunked().
#   * GQA attention: plan_gqa_slots() (same planner as our Qwen 3.8 TP=3 padding).
# Specs say which tensor dims are which logical size; pad_state_dict() applies them.
from __future__ import annotations

import math
import os
import re
from collections.abc import Callable

import torch


def round_up(x: int, m: int) -> int:
    return -(-x // m) * m


def padded_heads(n_heads: int, tp: int) -> int:
    """Smallest head count >= n_heads that divides by tp."""
    return round_up(n_heads, tp)


def pad_dim(t: torch.Tensor, dim: int, new: int) -> torch.Tensor:
    """Append zeros along `dim` up to size `new`."""
    old = t.shape[dim]
    assert new >= old, (tuple(t.shape), dim, new)
    if new == old:
        return t
    shape = list(t.shape)
    shape[dim] = new - old
    return torch.cat([t, torch.zeros(shape, dtype=t.dtype, device=t.device)], dim=dim)


def pad_chunked(t: torch.Tensor, dim: int, n_chunks: int, new_chunk: int) -> torch.Tensor:
    """t has n_chunks equal chunks along dim; append zeros to every chunk up to new_chunk."""
    assert t.shape[dim] % n_chunks == 0, (tuple(t.shape), dim, n_chunks)
    return torch.cat([pad_dim(c, dim, new_chunk) for c in torch.chunk(t, n_chunks, dim=dim)], dim=dim)


def pad_by_size(t: torch.Tensor, size_map: dict[int, int], dims: tuple[int, ...] | None = None) -> torch.Tensor:
    """Pad every dim (or the given dims) whose size is a key of size_map to the mapped size."""
    for d in range(t.dim()) if dims is None else dims:
        if t.shape[d] in size_map:
            t = pad_dim(t, d, size_map[t.shape[d]])
    return t


def tp_dim(d: int, tp: int, tile: int = 32) -> int:
    """Smallest size >= d whose per-device share is a whole number of tiles (d itself if it already splits)."""
    return d if tp <= 1 else round_up(d, tile * tp)


def splits(d: int, tp: int, tile: int = 32) -> bool:
    return tp <= 1 or d % (tile * tp) == 0


def rmsnorm_fold(logical: int, padded: int, eps: float, weight: torch.Tensor | None = None, offset: float = 0.0):
    """Exact RMSNorm over a zero-padded row: returns (padded weight, eps'). weight=None -> non-affine (ones).
    offset: weight convention y = norm(x) * (offset + w), e.g. offset=1.0 for zero-centred (1 + w) norms (Qwen,
    Gemma 3): the returned weight keeps that convention (real: (offset + w) * c - offset, pads: -offset)."""
    c = math.sqrt(logical / padded)
    w = torch.ones(logical) if weight is None else offset + weight.float().flatten()[:logical]
    return pad_dim(w * c, 0, padded) - offset, eps * logical / padded


def plan_head_slots(n_heads: int, tp: int) -> list[int | None]:
    """Head slots without GQA: real heads in order, dummies appended (same index map as appending zero channels)."""
    return list(range(n_heads)) + [None] * (padded_heads(n_heads, tp) - n_heads)


def plan_gqa_slots(n_q: int, n_kv: int, tp: int):
    """GQA: per device, the q heads a contiguous split gives it, grouped by their kv head; every device gets the same
    number of kv slots and of q slots per kv slot (dummies = None). kv heads that straddle devices are duplicated.
    Returns (q_slots, kv_slots)."""
    q_per = -(-n_q // tp)
    grp = n_q // n_kv
    per_dev = []
    for d in range(tp):
        groups: list[tuple[int, list[int]]] = []
        for h in range(d * q_per, min((d + 1) * q_per, n_q)):
            if groups and groups[-1][0] == h // grp:
                groups[-1][1].append(h)
            else:
                groups.append((h // grp, [h]))
        per_dev.append(groups)
    kv_per = max(len(g) for g in per_dev)
    gq = max((len(qs) for g in per_dev for _, qs in g), default=1)
    q_slots: list[int | None] = []
    kv_slots: list[int | None] = []
    for g in per_dev:
        g = g + [(None, [])] * (kv_per - len(g))
        for kv, qs in g:
            kv_slots.append(kv)
            q_slots += qs + [None] * (gq - len(qs))
    return q_slots, kv_slots


def take_slots(t: torch.Tensor, dim: int, slots: list[int | None], size: int) -> torch.Tensor:
    """Gather blocks of `size` along dim by slot (None -> zeros)."""
    blocks = []
    for s in slots:
        if s is None:
            shape = list(t.shape)
            shape[dim] = size
            blocks.append(torch.zeros(shape, dtype=t.dtype, device=t.device))
        else:
            blocks.append(t.narrow(dim, s * size, size))
    return torch.cat(blocks, dim=dim)


Rule = tuple[str, Callable[[str, torch.Tensor], torch.Tensor]]


def pad_state_dict(sd: dict[str, torch.Tensor], rules: list[Rule], default: Callable | None = None) -> dict:
    """Apply the first matching rule (regex on the key) to every tensor; `default` for the rest (None = unchanged)."""
    # in place, one tensor at a time: peak host memory = the state dict + one padded tensor (42 GB LTX checkpoint)
    for k in list(sd.keys()):
        fn = next((f for pat, f in rules if re.search(pat, k)), default)
        if fn is not None:
            sd[k] = fn(k, sd[k])
    return sd


# --------------------------------------------------------------------------------------------------------------------
# LTX-2.x DiT (AVTransformer3DModel): video 32 heads x 128, audio 32 x 64, FFN 4x, AdaLN singles with k chunks.
# Dummy heads appended -> every padded dim is "append zeros"; only the AdaLN linears and the scale/shift tables need
# chunk / axis awareness. Norm weights are padded with zeros here; DistributedRMSNorm(logical_dim=...) folds them.
# --------------------------------------------------------------------------------------------------------------------
def ltx_pad_config(tp: int, video_heads=32, video_head_dim=128, audio_heads=32, audio_head_dim=64, ffn_mult=4):
    """None if no padding is needed for this TP factor, else the padded sizes. LTX_TP_PAD=1 forces it, =0 disables;
    default: automatic when the head counts don't divide by tp."""
    mode = os.environ.get("LTX_TP_PAD", "auto")
    need = bool(video_heads % tp or audio_heads % tp
                or not splits(video_heads * video_head_dim, tp) or not splits(audio_heads * audio_head_dim, tp))
    if mode == "0" or (mode != "1" and not need):
        return None
    vh, ah = padded_heads(video_heads, tp), padded_heads(audio_heads, tp)
    V0, V1 = video_heads * video_head_dim, vh * video_head_dim
    A0, A1 = audio_heads * audio_head_dim, ah * audio_head_dim
    assert V1 % (32 * tp) == 0 and A1 % (32 * tp) == 0, (V1, A1, tp)
    return {
        "tp": tp,
        "video_heads": (video_heads, vh),
        "audio_heads": (audio_heads, ah),
        "video_dim": (V0, V1),
        "audio_dim": (A0, A1),
        "video_ffn": (V0 * ffn_mult, V1 * ffn_mult),
        "audio_ffn": (A0 * ffn_mult, A1 * ffn_mult),
    }


def pad_ltx_state(sd: dict[str, torch.Tensor], cfg: dict) -> dict[str, torch.Tensor]:
    """Pad an LTX-2.x transformer state dict (original key names, prefix stripped) for cfg = ltx_pad_config(...)."""
    (V0, V1), (A0, A1) = cfg["video_dim"], cfg["audio_dim"]
    (F0, F1), (G0, G1) = cfg["video_ffn"], cfg["audio_ffn"]
    h0, h1 = cfg["video_heads"]
    assert cfg["audio_heads"] == (h0, h1)  # LTX-2.x: same head count for video and audio
    size_map = {V0: V1, A0: A1, F0: F1, G0: G1, h0: h1}
    dmap = {V0: V1, A0: A1}
    adaln_D = {k.rsplit(".", 1)[0]: v.shape[1] for k, v in sd.items() if re.search(r"adaln_single\.linear\.weight$", k)}

    def adaln_linear(k, t):  # (n*D, D) weight / (n*D,) bias: chunk-pad dim 0, plain-pad dim 1
        D = adaln_D[k.rsplit(".", 1)[0]]
        t = pad_chunked(t, 0, t.shape[0] // D, dmap[D])
        return pad_dim(t, 1, dmap[D]) if t.dim() == 2 else t

    rules: list[Rule] = [
        (r"(embeddings_connector|caption_projection|keyframes_abs_pos)", lambda k, t: t),  # dropped by the model
        (r"adaln_single\.linear\.(weight|bias)$", adaln_linear),
        (r"adaln_single\.emb\.timestep_embedder\.linear_1\.(weight|bias)$", lambda k, t: pad_by_size(t, dmap, (0,))),
        (r"scale_shift_table(_a2v_ca_(audio|video))?$", lambda k, t: pad_by_size(t, dmap, (t.dim() - 1,))),
        (r"patchify_proj\.(weight|bias)$", lambda k, t: pad_by_size(t, dmap, (0,))),
        (r"proj_out\.weight$", lambda k, t: pad_by_size(t, dmap, (1,))),
        (r"proj_out\.bias$", lambda k, t: t),
    ]
    return pad_state_dict(sd, rules, default=lambda k, t: pad_by_size(t, size_map))


def ltx_pad_tag(cfg: dict | None) -> str:
    """Cache-name tag with N and the padded dims (so caches for different N never alias)."""
    if cfg is None:
        return ""
    return f"-tppad{cfg['tp']}-v{cfg['video_heads'][1]}x{cfg['video_dim'][1]}-a{cfg['audio_heads'][1]}x{cfg['audio_dim'][1]}"


# --------------------------------------------------------------------------------------------------------------------
# Gemma-style encoder (replicated residual, heads + MLP intermediate sharded): what a TP degree needs.
# --------------------------------------------------------------------------------------------------------------------
def encoder_tp_plan(tp: int, hidden: int, intermediate: int, n_q: int, n_kv: int) -> dict:
    """mode 'tp' (head slots + padded intermediate) when the replicated hidden splits by 32*tp (o_proj / down_proj
    outputs are gathered / reduce-scattered on it), else 'replicate' (whole encoder on every card, no TP)."""
    # V6: the replicated hidden is padded too (zero channels + folded norms), so the encoder always shards
    return {"mode": "tp", "hidden": tp_dim(hidden, tp), "intermediate": tp_dim(intermediate, tp)}


def connector_pad_dims(tp: int, dim: int, heads: int) -> tuple[int, int]:
    """(padded dim, padded heads) for a DiT-style block whose dim = heads x head_dim (LTX embeddings connectors)."""
    h1 = padded_heads(heads, tp)
    d1 = h1 * (dim // heads)
    if not splits(d1, tp):
        d1 = tp_dim(d1, tp)
    return d1, h1


# --------------------------------------------------------------------------------------------------------------------
# 1xN mesh graph descriptor (line of N chips; tt-metal needs one for a CUSTOM cluster such as 3 x p150a)
# --------------------------------------------------------------------------------------------------------------------
def mesh_graph_descriptor(n: int, channels: int = 2, ring: bool = False) -> str:
    topo = f"dims: [ 1, {n} ]" + (", dim_types: [ LINE, RING ]" if ring else "")
    lines = [
        f"# generated by tp_pad.mesh_graph_descriptor({n}, channels={channels}, ring={ring}): 1x{n} mesh",
        "mesh_descriptors {",
        '  name: "M0"',
        "  arch: BLACKHOLE",
        f"  device_topology {{ {topo} }}",
        "  host_topology   { dims: [ 1, 1 ] }",
        f"  channels {{ count: {channels} policy: RELAXED }}",
        "}",
        'top_level_instance { mesh { mesh_descriptor: "M0" mesh_id: 0 } }',
    ]
    return chr(10).join(lines) + chr(10)


# --------------------------------------------------------------------------------------------------------------------
# Qwen 3.5 / 3.6 / 3.8 text model (qwen3_5: Gated DeltaNet + gated full attention, e.g. Qwen3.8-27B), tp3 (ep5).
# HF key names (model.language_model.*, lm_head). A dimension that already splits into whole tiles per device stays;
# otherwise it is padded to whole multiples of `align` tiles per device (align 8 = what the TP=3 Blackhole serving run
# used: hidden 5120 -> 5376, MLP 17408 -> 17664, vocab 248320 -> 248832; the prefetcher's LM-head pieces then divide).
# Attention q/kv and GDN v/k use plan_gqa_slots (each device: whole kv groups, dummy heads with zero weights). Hidden
# RMSNorms are zero-centred (1 + w): rmsnorm_fold(offset=1.0); the per-head norms (q/k norm, GDN gated norm) and their
# eps are untouched (the model has one rms_norm_eps for both, so the hidden norms keep eps: |error| ~ eps * 0.05 / ms).
# --------------------------------------------------------------------------------------------------------------------
def qwen38_pad_config(tp: int, hidden=5120, intermediate=17408, n_q=24, n_kv=4, head_dim=256, gdn_k=16, gdn_v=48,
                      gdn_dk=128, gdn_dv=128, vocab=248320, align=8):
    """None if nothing needs padding for this TP degree, else the padded sizes + head slot plans."""
    def dim(d):
        return d if splits(d, tp) else round_up(d, 32 * tp * align)

    H1, I1, V1 = dim(hidden), dim(intermediate), dim(vocab)
    if n_q % tp == 0 and n_kv % tp == 0 and gdn_k % tp == 0 and gdn_v % tp == 0:
        q_slots, kv_slots = list(range(n_q)), list(range(n_kv))
        gv_slots, gk_slots = list(range(gdn_v)), list(range(gdn_k))
    else:
        q_slots, kv_slots = plan_gqa_slots(n_q, n_kv, tp)
        gv_slots, gk_slots = plan_gqa_slots(gdn_v, gdn_k, tp)
    if (H1, I1, V1) == (hidden, intermediate, vocab) and len(q_slots) == n_q and len(gv_slots) == gdn_v:
        return None
    return {
        "tp": tp, "hidden": (hidden, H1), "intermediate": (intermediate, I1), "vocab": (vocab, V1),
        "head_dim": head_dim, "q_slots": q_slots, "kv_slots": kv_slots,
        "gdn_dk": gdn_dk, "gdn_dv": gdn_dv, "gdn_k_slots": gk_slots, "gdn_v_slots": gv_slots,
        "n_q": (n_q, len(q_slots)), "n_kv": (n_kv, len(kv_slots)),
        "gdn_k": (gdn_k, len(gk_slots)), "gdn_v": (gdn_v, len(gv_slots)),
    }


def qwen38_text_config_update(cfg: dict) -> dict:
    """The HF text_config fields to overwrite for a padded checkpoint."""
    return dict(hidden_size=cfg["hidden"][1], intermediate_size=cfg["intermediate"][1], vocab_size=cfg["vocab"][1],
                num_attention_heads=cfg["n_q"][1], num_key_value_heads=cfg["n_kv"][1],
                linear_num_key_heads=cfg["gdn_k"][1], linear_num_value_heads=cfg["gdn_v"][1])


def pad_qwen38_state(sd: dict[str, torch.Tensor], cfg: dict) -> dict[str, torch.Tensor]:
    """Pad a Qwen 3.x text state dict (HF names) for cfg = qwen38_pad_config(...). In place, one tensor at a time."""
    (H0, H1), (I0, I1), (V0, V1) = cfg["hidden"], cfg["intermediate"], cfg["vocab"]
    hd, dk, dv = cfg["head_dim"], cfg["gdn_dk"], cfg["gdn_dv"]
    qs, kvs, gks, gvs = cfg["q_slots"], cfg["kv_slots"], cfg["gdn_k_slots"], cfg["gdn_v_slots"]
    nk0 = cfg["gdn_k"][0]

    def norm(k, t):  # hidden RMSNorm, zero-centred (1 + w)
        w, _ = rmsnorm_fold(H0, H1, 0.0, t, offset=1.0)
        return w.to(t.dtype)

    def gdn_qkv(t):  # rows [q (nk*dk) | k (nk*dk) | v (nv*dv)]
        kd = nk0 * dk
        return torch.cat([take_slots(t[:kd], 0, gks, dk), take_slots(t[kd:2 * kd], 0, gks, dk),
                          take_slots(t[2 * kd:], 0, gvs, dv)], 0)

    rules = [
        (r"(input_layernorm|post_attention_layernorm)\.weight$|(^|\.)model\.norm\.weight$|language_model\.norm\.weight$", norm),
        (r"embed_tokens\.weight$|^lm_head\.weight$", lambda k, t: pad_dim(pad_dim(t, 1, H1), 0, V1)),
        (r"mlp\.(gate_proj|up_proj)\.weight$", lambda k, t: pad_dim(pad_dim(t, 0, I1), 1, H1)),
        (r"mlp\.down_proj\.weight$", lambda k, t: pad_dim(pad_dim(t, 1, I1), 0, H1)),
        (r"self_attn\.q_proj\.weight$", lambda k, t: pad_dim(take_slots(t, 0, qs, 2 * hd), 1, H1)),  # [q | gate] per head
        (r"self_attn\.(k_proj|v_proj)\.weight$", lambda k, t: pad_dim(take_slots(t, 0, kvs, hd), 1, H1)),
        (r"self_attn\.o_proj\.weight$", lambda k, t: pad_dim(take_slots(t, 1, qs, hd), 0, H1)),
        (r"self_attn\.(q_norm|k_norm)\.weight$", None),
        (r"linear_attn\.in_proj_qkv\.weight$", lambda k, t: pad_dim(gdn_qkv(t), 1, H1)),
        (r"linear_attn\.in_proj_z\.weight$", lambda k, t: pad_dim(take_slots(t, 0, gvs, dv), 1, H1)),
        (r"linear_attn\.(in_proj_a|in_proj_b)\.weight$", lambda k, t: pad_dim(take_slots(t, 0, gvs, 1), 1, H1)),
        (r"linear_attn\.conv1d\.weight$", lambda k, t: gdn_qkv(t)),
        (r"linear_attn\.(A_log|dt_bias)$", lambda k, t: take_slots(t, 0, gvs, 1)),
        (r"linear_attn\.norm\.weight$", None),
        (r"linear_attn\.out_proj\.weight$", lambda k, t: pad_dim(take_slots(t, 1, gvs, dv), 0, H1)),
    ]
    rules = [(p, (lambda k, t: t)) for p, f in rules if f is None] + [(p, f) for p, f in rules if f is not None]  # per-head norms first
    return pad_state_dict(sd, rules, default=None)


if __name__ == "__main__":  # python tp_pad.py mgd N [channels] [ring] > file
    import sys

    if len(sys.argv) >= 3 and sys.argv[1] == "mgd":
        print(mesh_graph_descriptor(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 2,
                                    len(sys.argv) > 4 and sys.argv[4] == "ring"), end="")
