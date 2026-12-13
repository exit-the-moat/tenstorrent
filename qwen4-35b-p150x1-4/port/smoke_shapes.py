"""P1 CPU smoke: derived Qwen4 shapes (flash_cfg) vs the tensor shapes in the FP8 checkpoint headers.
Headers come from HTTP range requests (no weight download). Runs with FLASH_MODEL=/opt/qwen4/ref (config only)."""
import os, sys, json, struct, urllib.request
os.environ.setdefault("FLASH_MODEL", "/opt/qwen4/ref")
sys.path.insert(0, "/opt/qwen4/model")
import flash_cfg as C

REPO = "https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/main/"
HDR_DIR = "/opt/qwen4/ref/headers"
os.makedirs(HDR_DIR, exist_ok=True)
idx = json.load(open("/opt/qwen4/ref/model.safetensors.index.json"))["weight_map"]

def fetch(url, a, b):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()

def header(shard):
    cache = os.path.join(HDR_DIR, shard + ".json")
    if os.path.exists(cache):
        return json.load(open(cache))
    n = struct.unpack("<Q", fetch(REPO + shard, 0, 7))[0]
    h = json.loads(fetch(REPO + shard, 8, 8 + n - 1))
    h.pop("__metadata__", None)
    json.dump(h, open(cache, "w"))
    return h

def shape_of(name):
    h = header(idx[name])
    return tuple(h[name]["shape"]), h[name]["dtype"]

H, HC, HCW, LR = C.H, C.HC, C.HC_W, C.HC_LOWRANK
GQ, GV, GK, GDV, GVH = C.GDN_QD, C.GDN_VD, C.GDN_KH * 0 + C.GDN_DK, C.GDN_DV, C.GDN_VH
P = "model.language_model.layers.{L}."
exp = {}
# hyper connections (attn and mlp; same layout)
for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
    exp[P + hc + ".input_mix_weight_down.weight"] = (LR, HCW)
    exp[P + hc + ".input_mix_weight_up.weight"] = (HCW, LR)
    exp[P + hc + ".block_inject_weight.weight"] = (HC, HCW)
# GDN (linear_attention), layer 0
exp[P + "linear_attn.in_proj_qkv.weight"] = (2 * GQ + GV, H)
exp[P + "linear_attn.in_proj_z.weight"] = (GV, H)
exp[P + "linear_attn.in_proj_a.weight"] = (GVH, H)
exp[P + "linear_attn.in_proj_b.weight"] = (GVH, H)
exp[P + "linear_attn.conv1d.weight"] = (2 * GQ + GV, 1, C.GDN_CONV)
exp[P + "linear_attn.A_log"] = (GVH,)
exp[P + "linear_attn.dt_bias"] = (GVH,)
exp[P + "linear_attn.norm.weight"] = (GDV,)
exp[P + "linear_attn.out_proj.weight"] = (H, GV)
# full attention + indexer, layer 3
exp[P + "self_attn.q_proj.weight"] = (C.NH * C.HD * 2, H)
exp[P + "self_attn.k_proj.weight"] = (C.NKV * C.HD, H)
exp[P + "self_attn.v_proj.weight"] = (C.NKV * C.HD, H)
exp[P + "self_attn.o_proj.weight"] = (H, C.NH * C.HD)
exp[P + "self_attn.q_norm.weight"] = (C.HD,)
exp[P + "self_attn.k_norm.weight"] = (C.HD,)
exp[P + "self_attn.indexer.index_qk_proj.weight"] = (C.IDXH * C.IDXD + C.IDXD, H)
exp[P + "self_attn.indexer.q_layernorm.weight"] = (C.IDXD,)
exp[P + "self_attn.indexer.k_layernorm.weight"] = (C.IDXD,)
# MoE (all layers): router, experts, shared expert
exp[P + "mlp.gate.weight"] = (C.E, H)
exp[P + "mlp.experts.0.gate_proj.weight"] = (C.I, H)
exp[P + "mlp.experts.0.up_proj.weight"] = (C.I, H)
exp[P + "mlp.experts.0.down_proj.weight"] = (H, C.I)
exp[P + "mlp.experts.0.gate_proj.weight_scale_inv"] = (C.I // 128, H // 128)
exp[P + "mlp.experts.0.down_proj.weight_scale_inv"] = (H // 128, C.I // 128)
exp[P + "mlp.shared_expert.gate_proj.weight"] = (C.I_SHARED, H)
exp[P + "mlp.shared_expert.up_proj.weight"] = (C.I_SHARED, H)
exp[P + "mlp.shared_expert.down_proj.weight"] = (H, C.I_SHARED)
exp[P + "mlp.shared_expert_gate.weight"] = (1, H)
# MTP (one hybrid full-attention layer with its MoE)
M = "mtp.layers.0."
exp[M + "mlp.gate.weight"] = (C.E, H)
exp[M + "mlp.experts.0.gate_proj.weight"] = (C.I, H)
exp[M + "mlp.experts.0.down_proj.weight"] = (H, C.I)
exp[M + "self_attn.q_proj.weight"] = (C.NH * C.HD * 2, H)
exp[M + "self_attn.o_proj.weight"] = (H, C.NH * C.HD)

ok = bad = 0
for tmpl, shp in exp.items():
    for L in (0, 1, 2, 3):
        name = tmpl.replace("{L}", str(L)) if "{L}" in tmpl else tmpl.replace("layers.0.", f"layers.{L}.") if "layers.0." in tmpl and L else tmpl
        if name not in idx:
            continue
        s, dt = shape_of(name)
        if s == tuple(shp) or (name.endswith("hc_norm.weight") and s.__mul__(1) and True):
            ok += 1
        else:
            bad += 1
            print("MISMATCH", name, "header", s, dt, "expected", shp)
        break
print("derived constants:", dict(H=H, HC=HC, HC_W=HCW, HC_LOWRANK=LR, HC_ZW=C.HC_ZW, SH_FUSED=C.SH_FUSED,
      GDN_QD=GQ, GDN_VD=GV, NG_HEADS=C.NG_HEADS, PLE_D=C.PLE_D, PLE_HD=C.PLE_HD, PLE_ROW_BYTES=C.PLE_HD * 2,
      EXPERT_BYTES=C.EXPERT_BYTES, GU_PAGES=C.GU_PAGES, DN_PAGES=C.DN_PAGES, COMB_CORES=C.COMB_CORES, NL=C.NL, NH=C.NH))
print("layer types:", {t: C.LAYER_TYPES.count(t) for t in set(C.LAYER_TYPES)})
for name in ("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
             "model.language_model.layers.1.ple.key_proj.weight", "model.language_model.layers.1.ple.value_proj.weight",
             "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
             "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
             "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
             "model.language_model.embed_tokens.weight", "lm_head.weight", "mtp.fc_embedding.weight",
             "mtp.fc_hidden.weight", "mtp.layers.0.mlp.experts.0.down_proj.weight_scale_inv"):
    if name in idx:
        print("info", name.split("language_model.")[-1], shape_of(name))
print(f"SHAPE_CHECK ok={ok} bad={bad}")
sys.exit(1 if bad else 0)
