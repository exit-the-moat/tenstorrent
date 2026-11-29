"""ink2: Inkling-2-Mini checkpoint access for the Tenstorrent port (host side, no transformers).

Reads the single safetensors file by mmap, dequantises experts exactly like transformers'
Inkling2LoopDequantizeExperts (+ gate/up de-interleave), and gives the per-layer tensors under short names.
"""
import json, os
import torch
import torch.nn.functional as F
from safetensors import safe_open

# ink2: the counted multi-card configurations as defaults (23 Nov windows), set before any module reads its flags
# (ink_w is imported first by ink_tt / ink_bsfp4 / ink_tp / ink_ep). Only for INK_SCHEME=ep with INK_TP > 1 and only
# where the variable is unset; INK_MESH_DEFAULTS=0 turns it off.
#   EP=2: attention by heads + EMM8N/emm8x slot split + Q0DEEP/IN0SPLIT on the mesh + both exchanges folded into
#         their conv launches (FUSE_XC / FUSE_XCA), worker_l1 1250 (12.29 ms; replicated attention + XC: 12.43)
#   EP=4: attention by heads + the same expert flags, worker_l1 1250 (11.74 ms)
_NM = int(os.environ.get("INK_TP", "1") or 1)
if os.environ.get("INK_SCHEME") == "ep" and _NM > 1 and os.environ.get("INK_MESH_DEFAULTS", "1") == "1":
    for _k, _v in {"INK_TP_RED": "agcf", "INK_ATTD": "1", "INK_ARES4": "1", "INK_BSFP4_SLOTSYNC": "1", "INK_XAG": "1",
                   "INK_EP_EMM8N": "1", "INK_EP_EMM8X": "1", "INK_BSFP4_MESHQ0": "1",
                   "INK_EP_ATT": "tp", "INK_WORKER_L1_KB_MESH": "1250",
                   "INK_FUSE_XC": "1", "INK_FUSE_XCA": "1",
                   "INK_PF_MESH": "1", "INK_XC_RB": "1", **({"INK_BSFP4_IDLEZ": "1"} if _NM == 4 else {})}.items():
        os.environ.setdefault(_k, _v)

MD = os.environ.get("INK_MODEL", "/models/inkling-2-mini")
CFG = json.load(open(f"{MD}/config.json"))["text_config"]
H = CFG["hidden_size"]; NL = CFG["num_hidden_layers"]; NH = CFG["num_attention_heads"]; NKV = CFG["num_key_value_heads"]
HD = CFG["head_dim"]; DREL = CFG["d_rel"]; REXT = CFG["rel_extent"]; WIN = CFG["sliding_window_size"]
E = CFG["n_routed_experts"]; K = CFG["num_experts_per_tok"]; I = CFG["intermediate_size"]
EPS = CFG["rms_norm_eps"]; VOCAB = CFG["unpadded_vocab_size"]; EOS = 200006
LOOP0, LOOP1, NPASS = CFG["loop_config"]["core_start"], CFG["loop_config"]["core_end"], CFG["loop_config"]["num_passes"]
LOCAL = set(CFG["local_layer_ids"])
QK_CLIP = CFG["qk_l2_clip_threshold"]; REL_CLIP = CFG["rel_l2_clip_threshold"]
LS_FLOOR = CFG["log_scaling_n_floor"]; LS_ALPHA = CFG["log_scaling_alpha"]
SOFTCAP = CFG["final_logit_softcapping"]; GCAP = CFG["mlp_gate_softcap"]; UCAP = CFG["mlp_up_softcap"]; RSCALE = CFG["route_scale"]
NBLK = CFG["n_layers_per_attn_res_block"]

_f = None


def f():
    global _f
    if _f is None:
        _f = safe_open(f"{MD}/model-00001-of-00001.safetensors", framework="pt")
    return _f


def get(name):
    return f().get_tensor("model.llm." + name)


def visits():
    """[(layer, pass)] in execution order: 48 entries."""
    v = [(l, 0) for l in range(LOOP0)]
    for p in range(NPASS):
        v += [(l, p) for l in range(LOOP0, LOOP1)]
    v += [(l, 0) for l in range(LOOP1, NL)]
    return v


E2M1 = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0))
_b = torch.arange(256)
B2V = torch.stack((E2M1[_b & 0xF], E2M1[_b >> 4]), dim=-1)


def _dequant(weight, scale, amax, denom):
    e, rows = weight.shape[:2]
    bs = scale.float()
    if amax is None:
        v = weight.float().view(*bs.shape, 32) * torch.exp2(bs - 127)[..., None]
        cols = weight.shape[2]
    else:
        v = F.embedding(weight.to(torch.uint8).to(torch.int32), B2V).view(*bs.shape, 16) * bs[..., None]
        v = v * (amax.float() / denom.float())[:, None, None, None]
        cols = weight.shape[2] * 2
    return v.reshape(e, rows, cols)


def experts(layer, ids):
    """fp32 dequantised (gate_up [e, 2I, H] de-interleaved: gate rows 0..I-1, up rows I..2I-1; down [e, H, I])."""
    p = f"model.llm.layers.{layer}.mlp.experts."
    fh = f()
    nv = (p + "w13_weight_amax") in fh.keys()
    out = []
    for w in ("w13", "w2"):
        sw, ss = fh.get_slice(p + w + "_weight"), fh.get_slice(p + w + "_weight_scale")
        wt = torch.stack([sw[int(i)] for i in ids]); st = torch.stack([ss[int(i)] for i in ids])
        if nv:
            am = fh.get_tensor(p + w + "_weight_amax")[list(ids)]; dn = fh.get_tensor(p + w + "_weight_outer_scale_denominator")
            d = _dequant(wt, st, am, dn)
        else:
            d = _dequant(wt, st, None, None)
        if w == "w13":
            e_, r, c = d.shape
            d = d.reshape(e_, r // 2, 2, c).transpose(1, 2).reshape(e_, r, c)
        out.append(d)
    return out


def message_queries():
    q = get("middle_cycle_cross_pass_queries").unflatten(0, (-1, 2))
    kv = get("middle_cycle_cross_pass_kv_queries").unflatten(0, (-1, 2))
    return torch.cat([q[:, :1], kv, q[:, 1:]], dim=1)  # [12, 4 (q,k,v,mlp), H]


def attn_query(layer):
    """attention-residual query of a layer's attention input (None for layer 0): [1 or 3, H] fp32."""
    if layer == 0:
        return None
    q = get(f"attn_res.attn_queries.{layer - 1}").float()
    return q.reshape(-1, H)


def mlp_query(layer):
    return get(f"attn_res.mlp_queries.{layer}").float().reshape(1, H)
