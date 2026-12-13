# flash1: precision study on the CPU. Runs several weight-precision variants of Qwen3.8-Flash-Next side by side
# through the same layer-streaming pass and compares their next-token distributions with the BF16 reference.
# Quantisation = exact tt-metal bfp8_b / bfp4_b values (groups of 16 along the output dim, shared exponent = max,
# round-to-nearest-even after the shift; same algorithm as bfp.py / blockfloat_common.cpp), applied as
# quantise-dequantise to bf16-representable float weights.
# Variants: ref (all BF16) and any of
#   d8e88 = dense BF8 + experts gate/up BF8, down BF8
#   d8e48 = dense BF8 + experts gate/up BF4, down BF8   (Drama 3's choice)
#   d8e44 = dense BF8 + experts BF4
# "dense" = every nn.Linear in the layer except the router (mlp.gate) and shared_expert_gate, plus the LM head.
import argparse, json, os, struct, sys, time, math
import numpy as np
import torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models/qwen38-flash-next")
ap.add_argument("--corpus", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--layers", type=int, default=48)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--variants", default="d8e88,d8e48,d8e44")
args = ap.parse_args()
torch.set_num_threads(args.threads)
os.makedirs(args.out, exist_ok=True)

from transformers import AutoConfig
from transformers.models.qwen4_exp import modeling_qwen4_exp as M
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

cfg = AutoConfig.from_pretrained(args.model).text_config
cfg._attn_implementation = "sdpa"
H, HC = cfg.hidden_size, cfg.hc_count
wmap = json.load(open(os.path.join(args.model, "model.safetensors.index.json")))["weight_map"]
PFX = "model.language_model."
VARS = ["ref"] + [v for v in args.variants.split(",") if v]
SPEC = {"ref": (None, None, None), "d8e88": (8, 8, 8), "d8e48": (8, 4, 8), "d8e44": (8, 4, 4)}  # dense, gate_up, down

def qdq(w, fmt):
    """tt bfp quantise-dequantise; groups of 16 along dim -2 (the output dim of an [out, in] weight)."""
    if fmt is None:
        return w
    shp = w.shape
    out = torch.empty(shp, dtype=torch.bfloat16)
    W_ = {8: 7, 4: 3}[fmt]; SH = 24 - W_; tie = 1 << (SH - 1)
    flat = w.reshape(-1, shp[-2], shp[-1])
    of = out.view(-1, shp[-2], shp[-1])
    for i in range(flat.shape[0]):                                     # per matrix to bound memory
        u = flat[i].float().view(torch.int32).to(torch.int64) & 0xFFFFFFFF   # [N, K]
        N, K = u.shape
        u = u.view(N // 16, 16, K)
        exp = (u >> 23) & 0xFF
        man = (u & 0x7FFFFF) | (1 << 23)
        sign = u >> 31
        shared = exp.amax(1, keepdim=True)
        man = man >> (shared - exp).clamp(max=31)
        rv = man & ((1 << SH) - 1)
        m = man >> SH
        m = m + ((rv > tie) | ((rv == tie) & ((m & 1) == 1))).to(torch.int64)
        m = m.clamp(max=(1 << W_) - 1)
        m = torch.where(exp == 0, torch.zeros_like(m), m)
        val = m.double() * torch.pow(2.0, (shared - 127 - (W_ - 1)).double())
        val = torch.where(sign == 1, -val, val)
        of[i] = val.view(N, K).to(torch.bfloat16)                       # exact: <= 8 significant bits
    return out

def load(names):
    byfile = {}
    for n in names:
        byfile.setdefault(wmap[n], []).append(n)
    out = {}
    for f, ns in byfile.items():
        with safe_open(os.path.join(args.model, f), framework="pt") as fh:
            for n in ns:
                out[n] = fh.get_tensor(n)
    return out

class MmapNgramEmbedding(torch.nn.Module):
    def __init__(self, layer_idx):
        super().__init__()
        base = f"{PFX}layers.{layer_idx}.ple.ple_embedding.ngram_embedding.shard_"
        names = sorted([k for k in wmap if k.startswith(base)], key=lambda k: int(k[len(base):].split(".")[0]))
        self.maps = []; hdr_cache = {}
        for n in names:
            f = os.path.join(args.model, wmap[n])
            if f not in hdr_cache:
                with open(f, "rb") as fh:
                    L = struct.unpack("<Q", fh.read(8))[0]
                    hdr_cache[f] = (8 + L, json.loads(fh.read(L)))
            base_off, hdr = hdr_cache[f]
            h = hdr[n]
            rows, dim = h["shape"]
            self.maps.append(np.memmap(f, dtype=np.uint16, mode="r", offset=base_off + h["data_offsets"][0], shape=(rows, dim)))
        self.rows = self.maps[0].shape[0]; self.dim = self.maps[0].shape[1]
        self.weight = torch.empty(0)
    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy()
        out = np.empty((flat.size, self.dim), dtype=np.uint16)
        s = flat // self.rows; r = flat % self.rows
        for sh in np.unique(s):
            m = s == sh; out[m] = self.maps[sh][r[m]]
        return torch.from_numpy(out.view(np.int16)).view(torch.bfloat16).reshape(*ids.shape, self.dim)

def is_dense(key):
    if not key.endswith(".weight") or "norm" in key or "conv1d" in key:
        return False
    if key.endswith("mlp.gate.weight") or "shared_expert_gate" in key:
        return False
    w = raw_shapes.get(key)
    return w is not None and len(w) == 2 and w[0] % 16 == 0 and w[1] % 32 == 0

raw_shapes = {}
_qcache = {}
def qdq_c(k, v, fmt):
    if fmt is None:
        return v
    if (k, fmt) not in _qcache:
        _qcache[(k, fmt)] = qdq(v, fmt)
    return _qcache[(k, fmt)]

def build_layer(i, sd_raw, variant):
    dfmt, gfmt, nfmt = SPEC[variant]
    with torch.device("meta"):
        layer = M.Qwen4ExpTextDecoderLayer(cfg, i)
    sd = {}
    for k, v in sd_raw.items():
        if k == "mlp.experts.gate_up_proj":
            sd[k] = qdq_c(k, v, gfmt)
        elif k == "mlp.experts.down_proj":
            sd[k] = qdq_c(k, v, nfmt)
        elif dfmt is not None and is_dense(k):
            sd[k] = qdq_c(k, v, dfmt)
        else:
            sd[k] = v
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = MmapNgramEmbedding(i)
    missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
    missing = [m for m in missing if "ngram_embedding" not in m]
    if missing or unexpected:
        raise RuntimeError(f"layer {i}: missing {missing} unexpected {unexpected}")
    layer.eval()
    return layer

# self-test: torch qdq == numpy bfp pack/unpack (the converter / CPU-kernel path)
sys.path.insert(0, "/w")
import bfp as _bfp
_w = load([f"{PFX}layers.0.linear_attn.out_proj.weight"])[f"{PFX}layers.0.linear_attn.out_proj.weight"]  # [2560, 6144]
for _f in (8, 4):
    _a = qdq(_w, _f).float().numpy()
    _b = _bfp.unpack(_bfp.pack(_w.float().numpy().T, _f), _f, _w.shape[1], _w.shape[0]).T
    print(f"[q] self-test bfp{_f}: max |torch - numpy| = {np.abs(_a - _b).max():.3e}, rel err vs bf16 "
          f"{np.linalg.norm(_a - _w.float().numpy()) / np.linalg.norm(_w.float().numpy()):.4f}", flush=True)
    assert np.array_equal(_a, _b), "qdq mismatch"

corpus = json.load(open(args.corpus))
seqs = [torch.tensor(c["ids"], dtype=torch.long).unsqueeze(0) for c in corpus]
print(f"[q] variants {VARS}; {len(seqs)} seqs, total {sum(s.shape[1] for s in seqs)} tokens", flush=True)

t0 = time.time()
emb = load([f"{PFX}embed_tokens.weight"])[f"{PFX}embed_tokens.weight"]
rot = M.Qwen4ExpTextRotaryEmbedding(config=cfg)
state = []
for s in seqs:
    T = s.shape[1]
    x = emb[s[0]].unsqueeze(0)
    pos = torch.arange(T).view(1, 1, T).expand(3, 1, T)
    mk = dict(config=cfg, inputs_embeds=x, attention_mask=None, past_key_values=None,
              position_ids=torch.arange(T).view(1, T), allow_is_causal_skip=False)
    state.append(dict(h={v: x.repeat(1, 1, HC) for v in VARS}, pe=rot(x, pos), amask=create_causal_mask(**mk),
                      cmask=create_recurrent_attention_mask(**mk), ids=s))
del emb
qerr = {v: [] for v in VARS[1:]}
with torch.no_grad():
    for li in range(args.layers):
        tl = time.time()
        names = [k for k in wmap if k.startswith(f"{PFX}layers.{li}.") and ".ngram_embedding.shard_" not in k]
        sd_raw = {k[len(f"{PFX}layers.{li}."):]: v for k, v in load(names).items()}
        raw_shapes.update({k: tuple(v.shape) for k, v in sd_raw.items()})
        for v in VARS:
            layer = build_layer(li, sd_raw, v)
            for st in state:
                st["h"][v] = layer(st["h"][v], position_embeddings=st["pe"], attention_mask=st["amask"],
                                   conv_mask=st["cmask"], past_key_values=None, ple_input_ids=st["ids"])
            del layer
        _qcache.clear()
        # hidden-state drift vs ref (seq 0..n, relative L2)
        msg = []
        for v in VARS[1:]:
            num = sum((st["h"][v].float() - st["h"]["ref"].float()).norm() ** 2 for st in state)
            den = sum(st["h"]["ref"].float().norm() ** 2 for st in state)
            qerr[v].append(round(float((num / den) ** 0.5), 5)); msg.append(f"{v} {qerr[v][-1]:.4f}")
        print(f"[q] layer {li} {time.time()-tl:.0f}s  rel-L2 vs ref: {'  '.join(msg)}", flush=True)
    fin = load([k for k in wmap if k.startswith(f"{PFX}hyper_connection_mixer.")])
    with torch.device("meta"):
        mixer = M.Qwen4ExpTextGatedResidual(cfg, use_combine=False)
    mixer.load_state_dict({k[len(PFX + "hyper_connection_mixer."):]: v for k, v in fin.items()}, assign=True)
    head = load(["lm_head.weight"])["lm_head.weight"]
    head8 = qdq(head, 8)
    res = {v: dict(kl=0.0, top1=0, n=0, nll=0.0) for v in VARS}
    for si, st in enumerate(state):
        ids = st["ids"][0]; a0 = corpus[si].get("answer_start", 0)
        lr = torch.log_softmax(torch.nn.functional.linear(mixer(st["h"]["ref"]), head).float()[0], -1)
        tgt = ids[a0 + 1:]
        for v in VARS:
            hv = head if v == "ref" else head8
            lq = torch.log_softmax(torch.nn.functional.linear(mixer(st["h"][v]), hv).float()[0], -1)
            seg_r, seg_q = lr[a0:-1], lq[a0:-1]
            r = res[v]
            r["kl"] += (seg_r.exp() * (seg_r - seg_q)).sum().item()
            r["top1"] += (seg_q.argmax(-1) == seg_r.argmax(-1)).sum().item()
            r["nll"] += -seg_q.gather(1, tgt.view(-1, 1)).sum().item()
            r["n"] += seg_r.shape[0]
    summary = {v: dict(kl_vs_ref=r["kl"] / r["n"], top1_agree_vs_ref=r["top1"] / r["n"], nll_answer=r["nll"] / r["n"],
                       ppl_answer=math.exp(r["nll"] / r["n"]), positions=r["n"]) for v, r in res.items()}
    summary["hidden_rel_l2_per_layer"] = qerr
    summary["total_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(os.path.join(args.out, "quant_summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "hidden_rel_l2_per_layer"}, indent=1), flush=True)
print("QUANT_DONE", flush=True)
