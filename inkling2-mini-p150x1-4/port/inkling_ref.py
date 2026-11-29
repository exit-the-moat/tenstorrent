"""Inkling-2-Mini CPU reference (22 Nov 2026). No cards.

Uses the transformers `inkling2_loop` model classes (pinned commit 046bdb8, 21 Nov 2026) but its own weight loader:
transformers' loader dequantises every expert to BF16 on load (~49 GB), more than the host's free RAM. Here the
experts stay in the memory-mapped safetensors file and are dequantised per call, only for the experts a token hits,
with exactly the arithmetic of transformers' `Inkling2LoopDequantizeExperts` (+ the gate/up de-interleave).
Everything else is mapped key by key from the checkpoint (the rules of transformers' conversion_mapping.py for
`inkling2_loop_text`), with a strict check that every model tensor is loaded exactly once.

Modes: --dtype bf16 (default; = transformers from_pretrained(dtype=bfloat16), fp32 where the model keeps fp32)
       --dtype fp32 (everything fp32, experts dequantised to fp32).

Outputs per prompt (into --out):
  <name>.json        prompt text, ids, greedy tokens + text, per-step top-10 ids/logits, timings,
                     cache-vs-recompute check (max |dlogit| of the last positions)
  <name>.pt          prefill: logits of all prompt positions (fp32), hidden state after every layer visit
                     (49 = embedding + 48 visits) of the prompt, routing (indices/weights) per visit
  <name>.trace.pt    (--trace only) per-call module outputs in call order for unit tests: every decoder-layer
                     visit's input/output, attention output, MoE input/output, message reads, controller outputs
"""
import argparse, json, math, os, re, sys, time

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models/inkling-2-mini")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--prompts", required=True, help="json list of {name, messages|text, effort}")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trace", action="store_true", help="also dump per-module traces (first prompt only)")
    ap.add_argument("--no-recompute", action="store_true")
    ap.add_argument("--expert-cache-gb", type=float, default=0.0, help="LRU of dequantised experts (bf16: 15.9 MB each)")
    return ap.parse_args()


# --------------------------------------------------------------------------------------------- expert dequant
E2M1 = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0))
_byte = torch.arange(256)
BYTE_TO_VALUES = torch.stack((E2M1[_byte & 0xF], E2M1[_byte >> 4]), dim=-1)  # [256, 2]: low nibble = even element


def dequant(weight, scale, amax, denom, dtype):
    """weight/scale for a subset of experts [e, rows, ...]; same math as transformers Inkling2LoopDequantizeExperts."""
    e, rows = weight.shape[:2]
    block_scale = scale.float()
    if amax is None:  # MXFP8: E4M3 values, E8M0 scale per 32
        values = weight.float().view(*block_scale.shape, 32) * torch.exp2(block_scale - 127)[..., None]
        cols = weight.shape[2]
    else:  # NVFP4: two E2M1 per byte, E4M3 scale per 16, per-expert amax / denominator
        codes = weight.to(torch.uint8).to(torch.int32)
        values = F.embedding(codes, BYTE_TO_VALUES).view(*block_scale.shape, 16) * block_scale[..., None]
        values = values * (amax.float() / denom.float())[:, None, None, None]
        cols = weight.shape[2] * 2
    return values.reshape(e, rows, cols).to(dtype)


def deinterleave_rows(t):
    """transformers Interleave(dim=1): rows (g0,u0,g1,u1,...) -> (g0..g_{n-1}, u0..u_{n-1})."""
    e, r, c = t.shape
    return t.reshape(e, r // 2, 2, c).transpose(1, 2).reshape(e, r, c)


class LazyExperts(nn.Module):
    """Drop-in for Inkling2LoopExperts.forward; weights read + dequantised per call for the hit experts only."""

    def __init__(self, f, layer, act_fn, dtype, num_experts=128):
        super().__init__()
        self.f, self.p, self.act_fn, self.dtype, self.num_experts = f, f"model.llm.layers.{layer}.mlp.experts.", act_fn, dtype, num_experts
        keys = set(f.keys())
        self.nvfp4 = (self.p + "w13_weight_amax") in keys
        self.cache_hits = 0
        if self.nvfp4:
            self.amax13 = f.get_tensor(self.p + "w13_weight_amax"); self.den13 = f.get_tensor(self.p + "w13_weight_outer_scale_denominator")
            self.amax2 = f.get_tensor(self.p + "w2_weight_amax"); self.den2 = f.get_tensor(self.p + "w2_weight_outer_scale_denominator")

    def _get(self, name, idx):
        sl = self.f.get_slice(self.p + name)
        return torch.stack([sl[int(i)] for i in idx])

    def weights(self, idx):
        w13 = self._get("w13_weight", idx); s13 = self._get("w13_weight_scale", idx)
        w2 = self._get("w2_weight", idx); s2 = self._get("w2_weight_scale", idx)
        ii = torch.as_tensor(idx)
        if self.nvfp4:
            gu = dequant(w13, s13, self.amax13[ii], self.den13, self.dtype)
            dn = dequant(w2, s2, self.amax2[ii], self.den2, self.dtype)
        else:
            gu = dequant(w13, s13, None, None, self.dtype)
            dn = dequant(w2, s2, None, None, self.dtype)
        return deinterleave_rows(gu), dn

    LRU = None          # shared OrderedDict (layer, expert) -> (gate_up, down), dequantised
    LRU_MAX = 0         # number of experts kept

    def cached(self, hit):
        if not LazyExperts.LRU_MAX:
            return self.weights(hit)
        lru = LazyExperts.LRU
        miss = [e for e in hit if (self.p, e) not in lru]
        if miss:
            gu, dn = self.weights(miss)
            for j, e in enumerate(miss):
                lru[(self.p, e)] = (gu[j].clone(), dn[j].clone())
        out_gu, out_dn = [], []
        for e in hit:
            lru.move_to_end((self.p, e))
            g, d = lru[(self.p, e)]
            out_gu.append(g); out_dn.append(d)
        while len(lru) > LazyExperts.LRU_MAX:
            lru.popitem(last=False)
        return out_gu, out_dn

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states, dtype=torch.float32)
        hit = torch.unique(top_k_index).tolist()
        gu_all, dn_all = self.cached(hit)
        for j, e in enumerate(hit):
            token_idx, top_k_pos = torch.where(top_k_index == e)
            cur = hidden_states[token_idx]
            gate, up = F.linear(cur, gu_all[j]).chunk(2, dim=-1)
            h = self.act_fn(gate, up)
            h = F.linear(h, dn_all[j]) * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, h.to(final.dtype))
        return final.to(hidden_states.dtype)


# --------------------------------------------------------------------------------------------- key mapping
RULES = [  # applied in order to the part after "model.llm.layers.N."
    (r"^attn\.wq_du\.", "self_attn.q_proj.linear."),
    (r"^attn\.wk_dv\.", "self_attn.k_proj.linear."),
    (r"^attn\.wv_dv\.", "self_attn.v_proj.linear."),
    (r"^attn\.(k|v)_sconv\.weight$", r"self_attn.\1_proj.sconv.conv1d.weight"),
    (r"^attn\.(k|v)_sconv\.static_w$", r"self_attn.\1_proj.sconv.static_weight"),
    (r"^attn\.(k|v)_sconv\.weight_proj$", r"self_attn.\1_proj.sconv.weight_proj.weight"),
    (r"^attn\.rel_logits_proj\.proj$", "self_attn.relative_position_bias.proj"),
    (r"^attn\.wr_du\.", "self_attn.relative_position_bias.linear."),
    (r"^attn\.q_l2_clip\.scale$", "self_attn.q_proj.norm.scale"),
    (r"^attn\.rel_l2_clip\.scale$", "self_attn.relative_position_bias.norm.scale"),
    (r"^attn\.wo_ud\.", "self_attn.o_proj.linear."),
    (r"^attn\.gate_attn\.", "self_attn.o_proj.gate_proj."),
    (r"^attn\.attn_sink_proj\.", "self_attn.sink_proj."),
    (r"^attn_sconv\.weight$", "post_attention_convolution.conv1d.weight"),
    (r"^mlp_sconv\.weight$", "post_mlp_convolution.conv1d.weight"),
    (r"^mlp_norm\.", "post_attention_layernorm."),
    (r"^attn_norm\.", "input_layernorm."),
    (r"^(q|k|v)_input_norm\.", r"\1_input_layernorm."),
    (r"^mlp\.gate\.weight$", "mlp.gate.weight"),
    (r"^mlp\.gate\.bias$", "mlp.gate.e_score_correction_bias"),
    (r"^controllers\.attn\.", "q_message_gate."),
    (r"^controllers\.(k|v|mlp)\.", r"\1_message_gate."),
]
CTRL = [(r"down_weight$", "down_proj.weight"), (r"gain_weight$", "message_gate_proj.weight"), (r"forget_weight$", "forget_gate_proj.weight")]


def map_key(k):
    """checkpoint key -> model param name (Inkling2LoopForCausalLM), or None (experts/vision handled elsewhere)."""
    if k.startswith("model.visual.") or ".mlp.experts." in k:
        return None
    if k == "model.llm.unembed.weight": return "lm_head.weight"
    if k == "model.llm.embed.weight": return "model.embed_tokens.weight"
    if k == "model.llm.embed_norm.weight": return "model.embed_tokens.embed_norm.weight"
    if k == "model.llm.norm.weight": return "model.norm.weight"
    if k == "model.llm.attn_res.output_query": return "model.final_input.query"
    m = re.match(r"model\.llm\.attn_res\.attn_queries\.(\d+)$", k)
    if m: return f"model.layers.{int(m.group(1)) + 1}.attention_input.query"
    m = re.match(r"model\.llm\.attn_res\.mlp_queries\.(\d+)$", k)
    if m: return f"model.layers.{m.group(1)}.mlp_input.query"
    if k in ("model.llm.middle_cycle_cross_pass_queries", "model.llm.middle_cycle_cross_pass_kv_queries"):
        return "MERGE"
    m = re.match(r"model\.llm\.layers\.(\d+)\.(.*)$", k)
    if not m:
        raise KeyError(k)
    rest = m.group(2)
    for pat, rep in RULES:
        if re.search(pat, rest):
            rest = re.sub(pat, rep, rest)
            if "_message_gate." in rest:
                for p2, r2 in CTRL:
                    rest = re.sub(p2, r2, rest)
            return f"model.layers.{m.group(1)}.{rest}"
    raise KeyError(k)


def build(args):
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.inkling2_loop import modeling_inkling2_loop as M

    cfg = AutoConfig.from_pretrained(args.model)
    tcfg = cfg.text_config
    tcfg._attn_implementation = "eager"
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    torch.set_default_dtype(dtype)
    with torch.device("meta"):
        model = M.Inkling2LoopForCausalLM(tcfg)
    torch.set_default_dtype(torch.float32)
    model.eval()

    f = safe_open(os.path.join(args.model, "model-00001-of-00001.safetensors"), framework="pt")
    params = dict(model.named_parameters()); params.update(dict(model.named_buffers()))
    expert_names = {n for n in params if ".mlp.experts." in n}
    loaded = {}
    merge = {}

    def put(name, t):
        p = params[name]
        tgt_dtype = p.dtype if args.dtype == "bf16" else torch.float32
        if name == "lm_head.weight":
            t = t[: tcfg.unpadded_vocab_size]
        if tuple(t.shape) != tuple(p.shape):
            raise ValueError(f"shape {name}: ckpt {tuple(t.shape)} vs model {tuple(p.shape)}")
        if name in loaded:
            raise ValueError("loaded twice: " + name)
        loaded[name] = t.to(tgt_dtype).contiguous()

    for k in f.keys():
        n = map_key(k)
        if n is None: continue
        if n == "MERGE": merge[k] = f.get_tensor(k); continue
        if n not in params: raise KeyError(f"{k} -> {n}: not a model tensor")
        put(n, f.get_tensor(k))
    q = merge["model.llm.middle_cycle_cross_pass_queries"].unflatten(0, (-1, 2))
    kv = merge["model.llm.middle_cycle_cross_pass_kv_queries"].unflatten(0, (-1, 2))
    put("model.message_input.query", torch.cat([q[:, :1], kv, q[:, 1:]], dim=1))

    missing = sorted(set(params) - set(loaded) - expert_names)
    if missing:
        raise ValueError(f"{len(missing)} model tensors not in checkpoint, e.g. {missing[:8]}")

    # materialise: assign loaded tensors (replace meta params)
    for name, t in loaded.items():
        mod_name, _, attr = name.rpartition(".")
        mod = model.get_submodule(mod_name)
        if attr in mod._buffers:
            mod._buffers[attr] = t
        else:
            mod._parameters[attr] = nn.Parameter(t, requires_grad=False)
    # lazy experts
    for i, layer in enumerate(model.model.layers):
        old = layer.mlp.experts
        layer.mlp.experts = LazyExperts(f, i, old.act_fn, dtype if args.dtype == "fp32" else torch.bfloat16)
    left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    if left:
        raise ValueError(f"meta tensors left: {left[:8]}")
    tok = AutoTokenizer.from_pretrained(args.model)
    return model, tok, tcfg, len(loaded)


def encode(tok, p):
    if "text" in p:
        return tok(p["text"], return_tensors="pt").input_ids
    return tok.apply_chat_template(p["messages"], add_generation_prompt=True, return_tensors="pt", return_dict=True,
                                   reasoning_effort=p.get("effort", "none")).input_ids


def main():
    args = parse()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    if args.expert_cache_gb > 0:
        from collections import OrderedDict
        per = 3 * 2304 * 1152 * (2 if args.dtype == "bf16" else 4)
        LazyExperts.LRU, LazyExperts.LRU_MAX = OrderedDict(), int(args.expert_cache_gb * 1e9 / per)
    t0 = time.time()
    model, tok, tcfg, nload = build(args)
    print(f"BUILD_OK tensors={nload} dtype={args.dtype} {time.time()-t0:.1f}s", flush=True)
    prompts = json.load(open(args.prompts))

    for pi, p in enumerate(prompts):
        name = p["name"]
        ids = encode(tok, p)
        T = ids.shape[1]
        rec = {"name": name, "prompt": p, "prompt_text": tok.decode(ids[0]), "ids": ids[0].tolist(), "dtype": args.dtype}

        # ---- prefill with hidden states + routing (and optional trace)
        routing = []
        hooks = []
        def rhook(mod, inp, out):
            logits, w, idx = out
            routing.append((idx.int().clone(), w.float().clone()))
        for layer in model.model.layers:
            hooks.append(layer.mlp.gate.register_forward_hook(rhook))
        trace = []
        if args.trace and pi == 0:
            def mk(tag):
                def h(mod, inp, out):
                    o = out[0] if isinstance(out, tuple) else out
                    i0 = inp[0] if len(inp) else None
                    trace.append((tag, None if i0 is None else i0.float().clone(), o.float().clone()))
                return h
            for li, layer in enumerate(model.model.layers):
                hooks.append(layer.register_forward_hook(mk(f"layer{li}")))
                hooks.append(layer.self_attn.register_forward_hook(mk(f"attn{li}")))
                hooks.append(layer.mlp.register_forward_hook(mk(f"moe{li}")))
                for g in ("q", "k", "v", "mlp"):
                    if hasattr(layer, f"{g}_message_gate"):
                        hooks.append(getattr(layer, f"{g}_message_gate").register_forward_hook(mk(f"ctrl_{g}{li}")))
            hooks.append(model.model.message_input.register_forward_hook(mk("msgread")))
        t1 = time.time()
        with torch.no_grad():
            out = model(input_ids=ids, use_cache=False, output_hidden_states=True)
        tp = time.time() - t1
        for h in hooks: h.remove()
        hs = torch.stack([h[0].float() for h in out.hidden_states]) if out.hidden_states is not None else None
        torch.save({"logits": out.logits[0].float(), "hidden_states": hs, "routing": routing, "ids": ids[0]},
                   os.path.join(args.out, f"{name}.pt"))
        if trace:
            torch.save(trace, os.path.join(args.out, f"{name}.trace.pt"))
        rec["prefill_s"] = round(tp, 2)
        rec["n_hidden_states"] = None if hs is None else hs.shape[0]
        rec["prefill_top10"] = torch.topk(out.logits[0, -1].float(), 10).indices.tolist()

        # ---- greedy decode with cache (step by step, so we can log per-step logits)
        from transformers import DynamicCache
        cache = DynamicCache(config=tcfg)
        gen, steps = [], []
        t1 = time.time()
        with torch.no_grad():
            o = model(input_ids=ids, cache=cache, use_cache=True)
            logits = o.logits[0, -1].float()
            for s in range(args.max_new):
                top = torch.topk(logits, 10)
                nxt = int(top.indices[0])
                steps.append({"ids": top.indices.tolist(), "logits": [round(x, 4) for x in top.values.tolist()]})
                gen.append(nxt)
                if nxt == tcfg.eos_token_id:
                    break
                o = model(input_ids=torch.tensor([[nxt]]), cache=o.cache if hasattr(o, "cache") and o.cache is not None else cache, use_cache=True)
                logits = o.logits[0, -1].float()
        td = time.time() - t1
        rec["gen_ids"] = gen
        rec["gen_text"] = tok.decode(gen)
        rec["steps"] = steps
        rec["decode_s_total"] = round(td, 2)
        rec["decode_s_per_token"] = round(td / max(1, len(gen)), 3)
        print(f"PROMPT {name}: T={T} prefill {tp:.1f}s, {len(gen)} tokens {td:.1f}s: {rec['gen_text']!r}", flush=True)

        # ---- cache consistency: full recompute without cache over prompt + generated[:-1]
        if not args.no_recompute and len(gen) > 1:
            full = torch.cat([ids, torch.tensor([gen[:-1]])], dim=1)
            with torch.no_grad():
                o2 = model(input_ids=full, use_cache=False)
            ref_logits = o2.logits[0, T - 1:].float()  # predicts gen[0..]
            ref_top1 = ref_logits.argmax(-1).tolist()
            # compare top-10 logits of the cached path with the recompute
            diffs = []
            for s, st in enumerate(steps[: ref_logits.shape[0]]):
                rl = ref_logits[s][torch.tensor(st["ids"])]
                diffs.append(float((rl - torch.tensor(st["logits"])).abs().max()))
            rec["recompute_top1_match"] = sum(int(a == b) for a, b in zip(ref_top1, gen)) / len(ref_top1)
            rec["recompute_max_abs_dlogit_top10"] = round(max(diffs), 4)
            print(f"  recompute: top1 match {rec['recompute_top1_match']:.3f}, max |dlogit| {max(diffs):.4f}", flush=True)
        json.dump(rec, open(os.path.join(args.out, f"{name}.json"), "w"), indent=1, ensure_ascii=False)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback; traceback.print_exc(); print("FAILED", flush=True); sys.exit(1)
