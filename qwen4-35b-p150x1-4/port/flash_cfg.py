# flash1: model constants from the checkpoint's config.json / generation_config.json (FLASH_MODEL = model dir), so a
# resized model of the same family (qwen4_exp) is a configuration change. Derived per-card (tensor-parallel, 2 cards)
# shapes live here too. Unsupported features raise at import instead of silently using Flash-Next values.
import json, os

def _default_model_dir():
    for cand in ("/models/qwen4", "/models/Qwen4-35B-A3B-FP8", "/opt/llm/hf/qwen4-35b-a3b-fp8"):
        if os.path.isfile(os.path.join(cand, "config.json")):
            return cand
    return "/opt/llm/hf/qwen4-35b-a3b-fp8"

MD = os.environ.get("FLASH_MODEL") or os.environ.get("Q4_WEIGHTS") or _default_model_dir()
def _default_nd():
    if "FLASH_ND" in os.environ and os.environ["FLASH_ND"].strip():
        return int(os.environ["FLASH_ND"])
    vis = os.environ.get("TT_VISIBLE_DEVICES", "").strip()
    if vis:
        n = len([c for c in vis.split(",") if c.strip()])
        if n in (1, 2, 4):
            return n
    return 2

ND = _default_nd()               # cards (tensor / expert parallel): 1, 2, or 4 (inferred from TT_VISIBLE_DEVICES if FLASH_ND unset)
assert ND in (1, 2, 4), f"FLASH_ND={ND}"

_raw = json.load(open(os.path.join(MD, "config.json")))
_t = _raw.get("text_config", _raw)
try:
    _gen = json.load(open(os.path.join(MD, "generation_config.json")))
except FileNotFoundError:
    _gen = {}


def _need(k):
    if k not in _t:
        raise KeyError(f"flash_cfg: {k} missing in {MD}/config.json (model family not supported as is)")
    return _t[k]


MODEL_TYPE = _raw.get("model_type", _t.get("model_type"))
# checkpoint family names accepted by the bring-up (Qwen4-35B-A3B: top level qwen4_moe, text_config qwen4_moe_text)
MODEL_TYPES_OK = ("qwen4_exp", "qwen4_moe", "qwen4_moe_text")
# core sizes
H = _need("hidden_size")
NL = _need("num_hidden_layers")
LAYER_TYPES = _need("layer_types")
EPS = _need("rms_norm_eps")
VOCAB = _need("vocab_size")
# hyper connections (Gated Residual): streams and the low-rank width
HC = _t.get("hc_count", 1)
HC_LOWRANK = _t.get("hc_lowrank")
# MoE
E = _t.get("num_experts", 0)
K = _t.get("num_experts_per_tok", 0)
I = _t.get("moe_intermediate_size", 0)
I_SHARED = _t.get("shared_expert_intermediate_size", 0)
I_DENSE = _t.get("intermediate_size", 0)
DENSE_TEST = os.environ.get("FLASH_DENSE_TEST", "0") == "1"   # Flash-Next with the shared expert as dense MLP
MOE = E > 0 and not DENSE_TEST
# attention (QSA layers: "full_attention" in config.json)
NH = _need("num_attention_heads")
NKV = _need("num_key_value_heads")
HD = _need("head_dim")
ROPE = _t.get("rope_parameters", {})
ROPE_THETA = ROPE.get("rope_theta", _t.get("rope_theta", 10000.0))
ROT_DIM = int(HD * ROPE.get("partial_rotary_factor", _t.get("partial_rotary_factor", 1.0)))
# QSA indexer
IDX_BUDGET = _t.get("indexer_budget")
CR = _t.get("indexer_compress_ratio", 4)
IDXH = _t.get("indexer_n_heads", 4)
IDXD = _t.get("indexer_head_dim", 128)
TOPB = IDX_BUDGET // CR if IDX_BUDGET else None
# GDN (linear attention)
GDN_KH = _t.get("linear_num_key_heads")
GDN_VH = _t.get("linear_num_value_heads")
GDN_DK = _t.get("linear_key_head_dim")
GDN_DV = _t.get("linear_value_head_dim")
GDN_CONV = _t.get("linear_conv_kernel_dim", 4)
GATE_TYPE = _t.get("output_gate_type", "swish")
# PLE n-gram layer(s): config ids are 1-based layer numbers
PLE_LAYERS = [i - 1 for i in _t.get("ple_layer_ids", [])]
# MTP
MTP_LAYERS = _t.get("mtp_num_hidden_layers", 0)
# stop tokens: generation_config eos ids (list or int), else config eos
_eos = _gen.get("eos_token_id", _t.get("eos_token_id"))
STOP = tuple(_eos) if isinstance(_eos, list) else (_eos,)

# per-card shapes (TP split over ND cards)
Q_PER_CARD = NH // ND * HD * 2                          # q + its sigmoid gate (6144 for Flash-Next)
NH_CARD, NKV_CARD = NH // ND, max(1, NKV // ND)
KV_PER_CARD = NKV_CARD * HD                             # 256 (pair-replicated when ND > NKV, e.g. ND=4, NKV=2)
O_PER_CARD = NH // ND * HD                              # 3072
GDN_QK_CARD = (GDN_KH or 0) // ND * (GDN_DK or 0)       # 1024
GDN_V_CARD = (GDN_VH or 0) // ND * (GDN_DV or 0)        # 3072

assert NH % ND == 0 and (NKV % ND == 0 or ND % NKV == 0), "attention heads must split over the cards"
if GDN_KH:
    assert GDN_KH % ND == 0 and GDN_VH % ND == 0, "GDN heads must split over the cards"
if MOE:
    assert E % ND == 0, "experts must split over the cards"


# derived widths (Flash-Next value in brackets where it differs); all follow from the config above
HC_W = HC * H                                   # flat hyper state [10240] / [8192]
HC_PAD = 32                                     # block-inject logits padded to one 32-column tile
HC_ZW = HC_LOWRANK + HC_PAD                     # down + inject logits [352] / [288]
SH_PAD = 64                                     # shared-expert gate column + pad in the fused gate|up|sgate matmul
SH_FUSED = 2 * I_SHARED + SH_PAD                # [1344] / [1088]
GDN_QD = GDN_KH * GDN_DK                        # GDN q / k width [2048] / [2048]
GDN_VD = GDN_VH * GDN_DV                        # GDN v width [6144] / [4096]
NG_HEADS = (_t.get("ngram_size", 3) - 1) * _t.get("heads_per_ngram", 8)   # PLE n-gram heads [16] / [16]
PLE_D = _t.get("ple_embed_dim", H)              # PLE row width [2560] / [2048]
PLE_HD = PLE_D // NG_HEADS                      # per-head PLE row [160] / [128] (bf16: [320] / [256] bytes)
EXPERT_BYTES = 3 * H * I // 1024 * 576          # bfp4 gate_up + down per expert [2764800] / [1769472] (576 B per 32x32 tile)
GU_PAGES = (H // 32) * (2 * I // 32)            # bfp4 tiles of gate_up^T [80*40] / [64*32]
DN_PAGES = (I // 32) * (H // 32)                # bfp4 tiles of down^T [20*80] / [16*64]
COMB_CORES = max(d for d in range(1, 41) if (H // 32) % d == 0)   # MoECombineB3 cores: 40 / 32 (needs H/32 % cores == 0)


def kblock(k, target):
    """in0_block_w for a sparse matmul over a K = k input: the largest divisor of k/32 tiles that is <= target.
    target 10 on K=2560 / 640 (Flash-Next) gives 10; on K=2048 / 512 (Qwen4) gives 8 (10 does not divide 64 / 16)."""
    return max(d for d in range(1, target + 1) if (k // 32) % d == 0)


def summary():
    return (f"{MODEL_TYPE}: H {H}, layers {NL} ({LAYER_TYPES.count('linear_attention')} GDN), HC {HC}, "
            f"experts {E} top-{K} (inner {I}, shared {I_SHARED}), attention {NH}/{NKV} x {HD}, rot {ROT_DIM}, "
            f"QSA budget {IDX_BUDGET} / {CR}, PLE {PLE_LAYERS}, MTP {MTP_LAYERS}, stop {STOP}")
