# flash1: CPU BF16 reference for Qwen3.8-Flash-Next (qwen4_exp), layer-streaming from the NVMe.
# Uses the HF transformers qwen4_exp modules (5.16.1, vllm nightly image). One layer in RAM at a time;
# all sequences pass through a layer before the next layer is loaded. The n-gram table is read row by
# row from the safetensors shards (mmap), never loaded whole.
# Outputs (in --out): routing.pt (per seq: top-10 ids int16 [T,48,10], weights fp16), golden.pt (seq 0:
# hidden after every layer, logits), summary.json (teacher-forced top-1 agreement per seq, timings).
import argparse, json, os, struct, sys, time, math
import numpy as np
import torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models/qwen38-flash-next")
ap.add_argument("--corpus", required=True)          # json list of {"name", "ids"} (token ids)
ap.add_argument("--out", required=True)
ap.add_argument("--layers", type=int, default=48)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--golden-seqs", default="0")       # comma list of seq indices to keep per-layer hidden states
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

def load(names):
    """names: list of full checkpoint keys -> dict key->tensor (bf16 copies in RAM)."""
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
    """Row gather from the 128 safetensors shards of the n-gram table (each [rows_per_shard, 160] bf16)."""
    def __init__(self, layer_idx):
        super().__init__()
        base = f"{PFX}layers.{layer_idx}.ple.ple_embedding.ngram_embedding.shard_"
        names = sorted([k for k in wmap if k.startswith(base)], key=lambda k: int(k[len(base):].split(".")[0]))
        self.maps = []
        hdr_cache = {}
        for n in names:
            f = os.path.join(args.model, wmap[n])
            if f not in hdr_cache:
                with open(f, "rb") as fh:
                    L = struct.unpack("<Q", fh.read(8))[0]
                    hdr_cache[f] = (8 + L, json.loads(fh.read(L)))
            base_off, hdr = hdr_cache[f]
            h = hdr[n]
            assert h["dtype"] == "BF16"
            rows, dim = h["shape"]
            self.maps.append(np.memmap(f, dtype=np.uint16, mode="r", offset=base_off + h["data_offsets"][0], shape=(rows, dim)))
        self.rows = self.maps[0].shape[0]
        self.dim = self.maps[0].shape[1]
        self.weight = torch.empty(0)  # device probe used by the HF code

    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy()
        out = np.empty((flat.size, self.dim), dtype=np.uint16)
        s = flat // self.rows
        r = flat % self.rows
        for sh in np.unique(s):
            m = s == sh
            out[m] = self.maps[sh][r[m]]
        t = torch.from_numpy(out.view(np.int16)).view(torch.bfloat16)
        return t.reshape(*ids.shape, self.dim)

def build_layer(i):
    with torch.device("meta"):
        layer = M.Qwen4ExpTextDecoderLayer(cfg, i)
    names = [k for k in wmap if k.startswith(f"{PFX}layers.{i}.") and ".ngram_embedding.shard_" not in k]
    sd = {k[len(f"{PFX}layers.{i}."):]: v for k, v in load(names).items()}
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = MmapNgramEmbedding(i)
    missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
    missing = [m for m in missing if "ngram_embedding" not in m]
    if missing or unexpected:
        raise RuntimeError(f"layer {i}: missing {missing} unexpected {unexpected}")
    # buffers not in the checkpoint that were created on meta
    for mn, mod in layer.named_modules():
        for bn, b in list(mod.named_buffers(recurse=False)):
            if b.is_meta:
                raise RuntimeError(f"layer {i}: meta buffer {mn}.{bn}")
    for pn, p in layer.named_parameters():
        if p.is_meta:
            raise RuntimeError(f"layer {i}: meta param {pn}")
    layer.eval()
    return layer

corpus = json.load(open(args.corpus))
seqs = [torch.tensor(c["ids"], dtype=torch.long).unsqueeze(0) for c in corpus]
golden_idx = set(int(x) for x in args.golden_seqs.split(",") if x != "")
print(f"[ref] {len(seqs)} seqs, tokens {[s.shape[1] for s in seqs]}, total {sum(s.shape[1] for s in seqs)}", flush=True)

t0 = time.time()
emb = load([f"{PFX}embed_tokens.weight"])[f"{PFX}embed_tokens.weight"]
rot = M.Qwen4ExpTextRotaryEmbedding(config=cfg)
state = []
for s in seqs:
    T = s.shape[1]
    x = emb[s[0]].unsqueeze(0)                      # [1,T,H] bf16
    pos = torch.arange(T).view(1, 1, T).expand(3, 1, T)
    pe = rot(x, pos)
    mk = dict(config=cfg, inputs_embeds=x, attention_mask=None, past_key_values=None,
              position_ids=torch.arange(T).view(1, T), allow_is_causal_skip=False)
    amask = create_causal_mask(**mk)
    cmask = create_recurrent_attention_mask(**mk)
    state.append(dict(h=x.repeat(1, 1, HC), pe=pe, amask=amask, cmask=cmask, ids=s))
del emb
print(f"[ref] embed done {time.time()-t0:.1f}s; amask {type(state[0]['amask'])} cmask {type(state[0]['cmask'])}", flush=True)

routing = [dict(ids=torch.zeros(s.shape[1], args.layers, cfg.num_experts_per_tok, dtype=torch.int16),
                w=torch.zeros(s.shape[1], args.layers, cfg.num_experts_per_tok, dtype=torch.float16)) for s in seqs]
golden = {i: [] for i in golden_idx}
cur = {}
def hook(mod, inp, out):
    logits, scores, idx = out
    cur["scores"], cur["idx"] = scores, idx

timings = []
with torch.no_grad():
    for li in range(args.layers):
        tl = time.time()
        layer = build_layer(li)
        tload = time.time() - tl
        hk = layer.mlp.gate.register_forward_hook(hook)
        for si, st in enumerate(state):
            st["h"] = layer(st["h"], position_embeddings=st["pe"], attention_mask=st["amask"],
                            conv_mask=st["cmask"], past_key_values=None, ple_input_ids=st["ids"])
            routing[si]["ids"][:, li] = cur["idx"].to(torch.int16)
            routing[si]["w"][:, li] = cur["scores"].to(torch.float16)
            if si in golden:
                golden[si].append(st["h"][0].clone())
        hk.remove()
        del layer
        timings.append((li, round(tload, 1), round(time.time() - tl - tload, 1)))
        print(f"[ref] layer {li} load {tload:.1f}s compute {time.time()-tl-tload:.1f}s  |h| {state[0]['h'].float().abs().mean():.4f}", flush=True)

    fin = {k[len(PFX):]: v for k, v in load([k for k in wmap if k.startswith(f"{PFX}hyper_connection_mixer.")]).items()}
    with torch.device("meta"):
        mixer = M.Qwen4ExpTextGatedResidual(cfg, use_combine=False)
    mixer.load_state_dict({k[len("hyper_connection_mixer."):]: v for k, v in fin.items()}, assign=True)
    head = load(["lm_head.weight"])["lm_head.weight"]
    summary = dict(seqs=[], timings=timings)
    out_golden = {}
    for si, st in enumerate(state):
        hfin = mixer(st["h"])                        # [1,T,H]
        logits = torch.nn.functional.linear(hfin, head).float()[0]   # [T,V]
        pred = logits.argmax(-1)
        ids = st["ids"][0]
        start = corpus[si].get("answer_start", 0)
        agree = (pred[start:-1] == ids[start + 1:]).float().mean().item() if ids.shape[0] - start > 1 else None
        summary["seqs"].append(dict(name=corpus[si].get("name", str(si)), tokens=int(ids.shape[0]), answer_start=start,
                                    top1_teacher_forced=agree))
        print(f"[ref] seq {si} {corpus[si].get('name')} T={ids.shape[0]} top1 agree (answer part) {agree}", flush=True)
        if si in golden:
            out_golden[si] = dict(ids=ids, hidden=torch.stack(golden[si]), final=hfin[0], logits=logits)
    torch.save(routing, os.path.join(args.out, "routing.pt"))
    torch.save(out_golden, os.path.join(args.out, "golden.pt"))
    summary["total_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
print("REF_DONE", flush=True)
