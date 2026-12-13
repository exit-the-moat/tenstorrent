# P2b: CPU golden reference for Qwen4-35B-A3B (FP8 checkpoint), built on the transformers qwen4_exp modules
# (ink2 venv, transformers 5.24.0.dev0). Adapted from cpu_ref.py (flash1, Flash-Next): the config is built
# explicitly from the qwen4_moe_text text_config (AutoConfig does not know it), FP8 weights are dequantised by
# wload.py (block scale_inv, 128 x 128), the routed experts are stacked from the per-expert FP8 tensors, and the
# PLE n-gram table is read row by row from its 128 FP8 shards with the single global weight_scale (multiplicative,
# applied after the lookup, as vLLM's nvidia/ple_layer.py does). One decoder layer in RAM at a time.
# Outputs: --out (torch file) with the token ids, the embedding, the PLE output and the hidden state after each
# layer (T x HC x H), the router top-8 ids and weights of every MoE layer (all positions), and with --lm-head the
# final logits of the last position (top-5 ids + text).
# Checks: the n-gram buffers computed here (primes, offsets, layer multipliers) against the checkpoint's own buffers,
# and the padded n-gram vocabulary against the shard rows. Missing shards stop the run before any layer is built.
import argparse, json, os, struct, sys, time
import numpy as np
import torch

sys.path.insert(0, "/opt/qwen4/model")
import wload  # noqa: E402  (FP8 dequant, flash1 family)
from safetensors import safe_open  # noqa: E402
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask  # noqa: E402
from transformers.models.qwen4_exp import modeling_qwen4_exp as M  # noqa: E402
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/opt/llm/hf/qwen4-35b-a3b-fp8")
ap.add_argument("--ref", default="/opt/qwen4/ref")          # config.json, model.safetensors.index.json, tok/
ap.add_argument("--prompts", default="/opt/qwen4/prompts_gsm60_q4.json")
ap.add_argument("--prompt-idx", type=int, default=0)
ap.add_argument("--layers", type=int, default=3)
ap.add_argument("--lm-head", action="store_true")           # final mixer + lm_head (needs all 40 layers)
ap.add_argument("--out", required=True)
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
ap.add_argument("--check-only", action="store_true")        # config + buffers + available PLE rows, no layers
args = ap.parse_args()
torch.set_num_threads(args.threads)
DT = torch.float32 if args.dtype == "fp32" else torch.bfloat16
PFX = "model.language_model."

# ---------- config: explicit mapping from qwen4_moe_text text_config ----------
full = json.load(open(os.path.join(args.ref, "config.json")))
tc = full["text_config"]
TEXT_KEYS = {  # text_config key -> qwen4_exp config kwarg (same name unless listed)
    k: k for k in [
        "vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
        "hidden_act", "rms_norm_eps", "max_position_embeddings", "attention_bias", "attention_dropout",
        "rope_parameters", "linear_conv_kernel_dim", "linear_key_head_dim", "linear_value_head_dim",
        "linear_num_key_heads", "linear_num_value_heads", "moe_intermediate_size", "shared_expert_intermediate_size",
        "num_experts", "num_experts_per_tok", "output_router_logits", "router_aux_loss_coef", "layer_types",
        "pad_token_id", "bos_token_id", "eos_token_id", "use_cache", "tie_word_embeddings", "hc_count", "hc_lowrank",
        "ple_layer_ids", "ple_embed_dim", "ple_conv_kernel_size", "ngram_size", "heads_per_ngram",
        "ngram_vocab_size_base", "make_ngram_vocab_size_divisible_by", "split_ngram_parts", "indexer_n_heads",
        "indexer_kv_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio", "output_gate_type",
    ]
}
# text_config keys NOT mapped (listed in the log; see the plan doc P2b row)
NOT_MAPPED = sorted(set(tc) - set(TEXT_KEYS))
kw = {v: tc[k] for k, v in TEXT_KEYS.items() if k in tc}
cfg = Qwen4ExpTextConfig(**kw)
cfg._attn_implementation = "sdpa"
class_fields = set(Qwen4ExpTextConfig.__dataclass_fields__) if hasattr(Qwen4ExpTextConfig, "__dataclass_fields__") else set()
DEFAULTED = sorted(k for k in ["norm_topk_prob", "seed", "mamba_ssm_dtype"] if k not in tc)
print("[cfg] not mapped from text_config:", NOT_MAPPED, flush=True)
print("[cfg] class defaults in use (not in text_config):", {k: getattr(cfg, k, "n/a") for k in DEFAULTED}, flush=True)
print("[cfg] ple_layer_ids (one-indexed) =", cfg.ple_layer_ids, "-> decoder layer", [i - 1 for i in cfg.ple_layer_ids], flush=True)
H, HC, I, E = cfg.hidden_size, cfg.hc_count, cfg.moe_intermediate_size, cfg.num_experts
NGH = (cfg.ngram_size - 1) * cfg.heads_per_ngram

# ---------- checkpoint index and shard access ----------
wmap = json.load(open(os.path.join(args.ref, "model.safetensors.index.json")))["weight_map"]
_h = {}
def handle(name):
    f = wmap[name]
    if f not in _h:
        _h[f] = safe_open(os.path.join(args.model, f), framework="pt")
    return _h[f]
def present(name):
    return os.path.exists(os.path.join(args.model, wmap[name]))
def raw(name):
    return handle(name).get_tensor(name)
def G(name):
    """FP8 -> dequantised DT; other tensors -> DT."""
    w = raw(name)
    if w.dtype in wload.FP8_DTYPES:
        return wload.dequant_fp8(w, raw(wload.scale_name(name)), out_dtype=DT)
    return w.to(DT)

# ---------- n-gram buffers (HF formula) and PLE table ----------
def ngram_buffers(ple_layer_index):
    sizes = [M._find_nth_prime_after(cfg.ngram_vocab_size_base - 1, ple_layer_index * NGH + h + 1) for h in range(NGH)]
    offs = np.concatenate([[0], np.cumsum(sizes)[:-1]]).tolist()
    total = sum(sizes)
    padded = -(-total // cfg.make_ngram_vocab_size_divisible_by) * cfg.make_ngram_vocab_size_divisible_by
    mult = M._build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, ple_layer_index, cfg.seed)
    return dict(sizes=torch.tensor(sizes, dtype=torch.long), offs=torch.tensor(offs, dtype=torch.long),
                mult=mult, total=total, padded=padded)

class FP8Ngram(torch.nn.Module):
    """Replaces nn.Embedding(padded, 128) of the PLE: rows from the FP8 shards x the global weight_scale."""
    def __init__(self, L, padded):
        super().__init__()
        base = f"{PFX}layers.{L}.ple.ple_embedding.ngram_embedding.shard_"
        names = sorted([k for k in wmap if k.startswith(base)], key=lambda k: int(k[len(base):].split(".")[0]))
        assert len(names) == cfg.split_ngram_parts, (len(names), cfg.split_ngram_parts)
        self.maps, hdr_cache = [], {}
        for n in names:
            f = os.path.join(args.model, wmap[n])
            if f not in hdr_cache:
                with open(f, "rb") as fh:
                    Lh = struct.unpack("<Q", fh.read(8))[0]
                    hdr_cache[f] = (8 + Lh, json.loads(fh.read(Lh)))
            base_off, hdr = hdr_cache[f]
            hh = hdr[n]
            assert hh["dtype"] == "F8_E4M3", hh["dtype"]
            rows, dim = hh["shape"]
            self.maps.append(np.memmap(f, dtype=np.uint8, mode="r", offset=base_off + hh["data_offsets"][0], shape=(rows, dim)))
        self.rows, self.dim = self.maps[0].shape
        assert self.rows * len(self.maps) == padded, (self.rows, len(self.maps), padded)
        self.scale = float(raw(f"{PFX}layers.{L}.ple.ple_embedding.ngram_embedding.weight_scale").float())
        self.weight = torch.empty(0)  # device probe used by the HF code
    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy()
        out = torch.empty(flat.size, self.dim, dtype=DT)
        s, r = flat // self.rows, flat % self.rows
        for sh in np.unique(s):
            m = s == sh
            rows = torch.from_numpy(np.ascontiguousarray(self.maps[sh][r[m]])).view(torch.float8_e4m3fn)
            out[torch.from_numpy(m)] = rows.to(DT) * self.scale
        return out.reshape(*ids.shape, self.dim)

# ---------- one decoder layer ----------
def build_layer(L):
    with torch.device("meta"):
        layer = M.Qwen4ExpTextDecoderLayer(cfg, L)
    lp = f"{PFX}layers.{L}."
    sd, ple_buf = {}, {}
    for k in wmap:
        if not k.startswith(lp) or ".experts." in k:
            continue
        name = k[len(lp):]
        if name.endswith("_scale_inv") or name.endswith("weight_scale") or "ngram_embedding" in name:
            continue
        if name.startswith("ple.ple_embedding."):
            ple_buf[name[len("ple.ple_embedding."):]] = raw(k)  # int64 buffers: G() would cast them to float32
            continue
        sd[name] = G(k)
    # routed experts: per-expert FP8 tensors stacked as gate_up [E, 2I, H] (gate first) and down [E, H, I]
    gu = torch.empty(E, 2 * I, H, dtype=DT)
    dn = torch.empty(E, H, I, dtype=DT)
    for e in range(E):
        p = f"{lp}mlp.experts.{e}."
        gu[e, :I] = G(f"{p}gate_proj.weight")
        gu[e, I:] = G(f"{p}up_proj.weight")
        dn[e] = G(f"{p}down_proj.weight")
    sd["mlp.experts.gate_up_proj"], sd["mlp.experts.down_proj"] = gu, dn
    missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
    if unexpected:
        raise RuntimeError(f"layer {L}: unexpected {unexpected}")
    # PLE n-gram buffers and table are set after load_state_dict (below), so they are not missing
    missing = [m for m in missing if not m.startswith("ple.ple_embedding.")]
    if missing:
        raise RuntimeError(f"layer {L}: missing {missing}")
    if layer.ple is not None:
        pe = layer.ple.ple_embedding
        mine = ngram_buffers(layer.ple.ple_embedding.ple_layer_index)
        for bn, mk in [("layer_multipliers", "mult"), ("ngram_heads_vocab_sizes", "sizes"), ("ngram_heads_offsets", "offs")]:
            ck = ple_buf.get(bn)
            if ck is not None:
                ok = torch.equal(ck.long().reshape(-1), mine[mk].long().reshape(-1)) if mk != "mult" else torch.equal(ck.long().reshape(-1), mine[mk].reshape(-1))
                print(f"[ple] {bn}: checkpoint == computed: {ok}", flush=True)
                if not ok:
                    raise RuntimeError(f"PLE buffer {bn} differs from the checkpoint (seed or config mapping)")
            setattr(pe, bn, mine[mk])
        pe.ngram_embedding = FP8Ngram(L, mine["padded"])
    bad = [n for n, p in list(layer.named_parameters()) + list(layer.named_buffers()) if p.is_meta]
    if bad:
        raise RuntimeError(f"layer {L}: meta tensors left {bad[:5]}")
    layer.eval()
    return layer

# ---------- check-only: everything that needs no full layer ----------
if args.check_only:
    ple_ok = [n for n in wmap if n.startswith(f"{PFX}layers.1.ple.ple_embedding.ngram_embedding.shard_")]
    print("[check] ngram shards for layer 1:", len(ple_ok), "present:", sum(present(n) for n in ple_ok), flush=True)
    mine = ngram_buffers(0)
    print("[check] padded n-gram vocab", mine["padded"], "== 128 x 1250028 =", 128 * 1250028, mine["padded"] == 128 * 1250028, flush=True)
    print("[check] head sizes first/last", mine["sizes"][0].item(), mine["sizes"][-1].item(), flush=True)
    print("[check] layer multipliers (seed %d)" % cfg.seed, mine["mult"].tolist(), flush=True)
    need = sorted({wmap[k] for k in wmap if (k.startswith(f"{PFX}layers.") and int(k.split('.')[3]) < args.layers and "visual" not in k)
                   or k.startswith(f"{PFX}embed") or k.startswith(f"{PFX}hyper_connection_mixer")})
    miss = [f for f in need if not os.path.exists(os.path.join(args.model, f))]
    print("[check] shards needed for layers <", args.layers, ":", len(need), "missing:", miss, flush=True)
    raise SystemExit(0)

# ---------- run ----------
from tokenizers import Tokenizer  # noqa: E402
prompt = json.load(open(args.prompts))[args.prompt_idx]
ids = torch.tensor(prompt["ids"], dtype=torch.long).unsqueeze(0)
T = ids.shape[1]
need = sorted({wmap[k] for k in wmap if (k.startswith(f"{PFX}layers.") and int(k.split(".")[3]) < args.layers)
               or k.startswith(f"{PFX}embed") or k.startswith(f"{PFX}hyper_connection_mixer")
               or (args.lm_head and k.startswith("lm_head"))})
miss = [f for f in need if not os.path.exists(os.path.join(args.model, f))]
if miss:
    print("BLOCKED: shards missing:", miss, flush=True)
    raise SystemExit(2)

t0 = time.time()
emb = G(f"{PFX}embed_tokens.weight")
x = emb[ids[0]].unsqueeze(0)                                  # [1,T,H]
rot = M.Qwen4ExpTextRotaryEmbedding(config=cfg)
pos = torch.arange(T).view(1, 1, T).expand(3, 1, T)
pe_ = rot(x, pos)
mk = dict(config=cfg, inputs_embeds=x, attention_mask=None, past_key_values=None,
          position_ids=torch.arange(T).view(1, T), allow_is_causal_skip=False)
amask = create_causal_mask(**mk)
cmask = create_recurrent_attention_mask(**mk)
del emb
h = x.repeat(1, 1, HC)
rec = dict(prompt_idx=args.prompt_idx, ids=ids[0].clone(), embed=x[0].clone(), layers={}, ple={},
           router_ids=torch.zeros(args.layers, T, cfg.num_experts_per_tok, dtype=torch.int16),
           router_w=torch.zeros(args.layers, T, cfg.num_experts_per_tok, dtype=torch.float32), dtype=args.dtype,
           config_mapped=kw, not_mapped=NOT_MAPPED)
cur = {}
with torch.no_grad():
    for L in range(args.layers):
        tl = time.time()
        layer = build_layer(L)
        hooks = [layer.mlp.gate.register_forward_hook(lambda m, i, o: cur.update(s=o[1], i=o[2]))]
        if layer.ple is not None:
            hooks.append(layer.ple.register_forward_hook(lambda m, i, o: rec["ple"].__setitem__(L, o[0].reshape(T, HC, H).clone())))
        h = layer(h, position_embeddings=pe_, attention_mask=amask, conv_mask=cmask, past_key_values=None,
                  ple_input_ids=ids)
        rec["layers"][L] = h[0].reshape(T, HC, H).clone()
        rec["router_ids"][L] = cur["i"].to(torch.int16)
        rec["router_w"][L] = cur["s"].float()
        for hk in hooks:
            hk.remove()
        del layer
        print(f"[ref] layer {L} done {time.time() - tl:.1f}s |h| {h.abs().mean().item():.4f}", flush=True)
    if args.lm_head:
        sd = {k[len(f"{PFX}hyper_connection_mixer."):]: G(k) for k in wmap if k.startswith(f"{PFX}hyper_connection_mixer.")}
        mix = M.Qwen4ExpTextGatedResidual(cfg, use_combine=False)
        mix.load_state_dict(sd, strict=True)
        hf = mix(h)                                           # [1,T,H]
        head = G("lm_head.weight")
        logits = torch.nn.functional.linear(hf[0, -1], head).float()
        top = torch.topk(logits, 5)
        tok = Tokenizer.from_file(os.path.join(args.ref, "tok", "tokenizer.json"))
        rec["logits_last_top5"] = (top.indices.tolist(), top.values.tolist())
        rec["top5_text"] = [tok.decode([i], skip_special_tokens=False) for i in top.indices.tolist()]
        print("[lm] top-5 ids", top.indices.tolist(), "text", rec["top5_text"], flush=True)
rec["hidden_final"] = h[0].reshape(T, HC, H).clone()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
torch.save(rec, args.out)
print(f"GOLDEN_DONE {args.out} layers={args.layers} T={T} {time.time() - t0:.1f}s", flush=True)
