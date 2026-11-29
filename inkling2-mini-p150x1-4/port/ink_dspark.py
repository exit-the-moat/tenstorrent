"""ink2 M5: DSpark drafter of Inkling-2-Mini (mtp.safetensors), host reference in torch (CPU).

Follows vLLM 7bce843 `vllm/models/inkling2/nvidia/dspark.py` + `.../ops/dspark.py` + `speculator.py` (Apache-2.0):
- per committed token the target features at 4 taps (h entering visits 5, 23, 41 + the final normed output) are mixed
  (softmax(fuse_weight) row i, RMSNorm with layer i's dflare_norm) into context K/V of draft layer i (k_norm_ctx + RoPE);
- S46 fix (SGLang inkling2_mtp.py: sample_from_anchor = False, the DFlash 1+N fill-in layout): a draft step runs a
  block of block_size = 8 rows (anchor = last committed token embedding, then 7 mask_embed rows) at positions p .. p+7;
  mask row i (1..7) predicts the token AT its own position p+i through 3 dense layers (q/k norm + neox RoPE, bidirectional block attention over the context:
  local layers the last 1024 positions, the global layer all), final norm -> hidden;
- base logits = hidden @ unembed^T (bf16 GEMM); a recurrent Markov head (rank 256, GRU-like gates) adds a bias per step,
  greedy left to right from the anchor: logits_i = softcap(bf16(base_i + bias_i)).
"""
import math, os
import torch
import torch.nn.functional as F
from safetensors import safe_open
import ink_w as W

MODEL = os.environ.get("INK_MODEL", "/models/inkling-2-mini")


def rms(x, w=None, eps=1e-6):
    x32 = x.float()
    y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return y * w.float() if w is not None else y


def rope(x, pos, theta=1e6):
    """neox RoPE, fp32 math; x [T, H, D], pos [T]."""
    D = x.shape[-1]
    inv = theta ** (-torch.arange(0, D, 2, dtype=torch.float64) / D)
    ang = pos.double().reshape(-1, 1) * inv.reshape(1, -1)
    cos, sin = ang.cos().float()[:, None, :], ang.sin().float()[:, None, :]
    x1, x2 = x[..., :D // 2].float(), x[..., D // 2:].float()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)


class DSpark:
    def __init__(self, unembed_bf16, embed_slice, embed_norm_w):
        f = safe_open(f"{MODEL}/mtp.safetensors", "pt")
        g = lambda k: f.get_tensor(k)  # noqa: E731
        import json
        c = json.load(open(f"{MODEL}/config.json"))["mtp_config"]
        self.NL, self.H, self.NH, self.NKV, self.HD = c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.N = c["block_size"] - 1
        self.local = set(c["local_layer_ids"])
        self.win = c["sliding_window_size"]
        self.theta = c["rope_theta"]
        self.R = c["markov_rank"]
        self.L = []
        for i in range(self.NL):
            p = f"layers.{i}."
            self.L.append({k: g(p + n) for k, n in (
                ("in_norm", "input_layernorm.weight"), ("post_norm", "post_attention_layernorm.weight"), ("dflare", "dflare_norm.weight"),
                ("wq", "self_attn.q_proj.weight"), ("wk", "self_attn.k_proj.weight"), ("wv", "self_attn.v_proj.weight"),
                ("wkc", "self_attn.k_proj_ctx.weight"), ("wvc", "self_attn.v_proj_ctx.weight"), ("wo", "self_attn.o_proj.weight"),
                ("qn", "self_attn.q_norm.weight"), ("kn", "self_attn.k_norm.weight"), ("knc", "self_attn.k_norm_ctx.weight"),
                ("wg", "mlp.gate_proj.weight"), ("wu", "mlp.up_proj.weight"), ("wd", "mlp.down_proj.weight"))})
        for Ld in self.L:                                                     # fp32 copies once (CPU GEMMs)
            for k in list(Ld):
                Ld[k] = Ld[k].float()
        self.norm = g("norm.weight")
        self.mask = g("mask_embed")
        self.alpha = torch.softmax(g("fuse_weight").float(), -1)              # [NL + 1, 4]
        self.w1 = g("markov_head.markov_w1.weight")                           # [V, R]
        self.rnn_w = g("markov_head.rnn_proj.weight")                         # [3R, 2R + 2H]
        self.rnn_b = g("markov_head.rnn_proj.bias").float()
        self.mk_norm = g("markov_head.dflare_norm.weight")
        hw, hb = g("markov_head.hidden_out.weight").double(), g("markov_head.hidden_out.bias").double()
        self.head = unembed_bf16                                              # [V, H] bf16
        self.head32 = unembed_bf16.float()
        fw = torch.empty(self.head.shape[0], self.R, dtype=torch.bfloat16)
        fb = torch.empty(self.head.shape[0], dtype=torch.bfloat16)
        for s in range(0, self.head.shape[0], 8192):
            h = self.head[s:s + 8192].double()
            fw[s:s + 8192] = (h @ hw).bfloat16()
            fb[s:s + 8192] = (h @ hb).bfloat16()
        self.fold_w, self.fold_b = fw.float(), fb.float()
        self.rnn_w = self.rnn_w.float()
        self.emb, self.emb_norm = embed_slice, embed_norm_w
        self.reset()

    def reset(self):
        self.ck = [torch.zeros(0, self.NKV, self.HD) for _ in range(self.NL)]   # context K per layer (bf16 values)
        self.cv = [torch.zeros(0, self.NKV, self.HD) for _ in range(self.NL)]
        self.last_feat = None

    def mix(self, feats, row, w):
        """feats [T, 4, H] -> rms(sum alpha_row * feats) * w, rounded to bf16."""
        return rms((feats.float() * self.alpha[row].reshape(1, -1, 1)).sum(1), w).bfloat16()

    def add_context(self, feats, pos0):
        """append committed tokens' features [T, 4, H] at positions pos0 .. pos0+T-1."""
        T = feats.shape[0]
        pos = torch.arange(pos0, pos0 + T)
        for i, Ld in enumerate(self.L):
            x = self.mix(feats, i, Ld["dflare"]).float()
            k = (x @ Ld["wkc"].t()).bfloat16().reshape(T, self.NKV, self.HD)
            v = (x @ Ld["wvc"].t()).bfloat16().reshape(T, self.NKV, self.HD)
            k = rope(rms(k, Ld["knc"]).bfloat16(), pos, self.theta).bfloat16()
            self.ck[i] = torch.cat([self.ck[i], k.float()])
            self.cv[i] = torch.cat([self.cv[i], v.float()])
        self.last_feat = feats[-1:]

    def _layer(self, i, x, res, pos):
        Ld = self.L[i]
        N, NH, NKV, HD = x.shape[0], self.NH, self.NKV, self.HD
        if res is None:
            res = x.float()
            h = rms(res, Ld["in_norm"]).bfloat16()
        else:
            res = res + x.float()
            h = rms(res, Ld["in_norm"]).bfloat16()
        hf = h.float()
        q = (hf @ Ld["wq"].t()).bfloat16().reshape(N, NH, HD)
        k = (hf @ Ld["wk"].t()).bfloat16().reshape(N, NKV, HD)
        v = (hf @ Ld["wv"].t()).bfloat16().reshape(N, NKV, HD)
        q = rope(rms(q, Ld["qn"]).bfloat16(), pos, self.theta).bfloat16().float()
        k = rope(rms(k, Ld["kn"]).bfloat16(), pos, self.theta).bfloat16().float()
        ck, cv = self.ck[i], self.cv[i]
        if i in self.local:
            ck, cv = ck[-self.win:], cv[-self.win:]
        K = torch.cat([ck, k]).repeat_interleave(NH // NKV, 1)                # [S, NH, HD]
        V = torch.cat([cv, v.float()]).repeat_interleave(NH // NKV, 1)
        s = torch.einsum("nhd,shd->hns", q, K) * HD ** -0.5
        p = torch.softmax(s, -1)
        o = torch.einsum("hns,shd->nhd", p, V).reshape(N, NH * HD).bfloat16().float()
        a = (o @ Ld["wo"].t()).bfloat16()
        res = res + a.float()
        h = rms(res, Ld["post_norm"]).bfloat16().float()
        gu = F.silu(h @ Ld["wg"].t()) * (h @ Ld["wu"].t())
        m = (gu.bfloat16().float() @ Ld["wd"].t()).bfloat16()
        return m, res

    def draft(self, anchor, p):
        """7 draft tokens after `anchor` (at position p), from the current context (positions < p)."""
        N = self.N
        e = torch.as_tensor(self.emb[int(anchor)]).float().reshape(1, -1)
        x = torch.cat([rms(e, self.emb_norm).bfloat16(), self.mask.reshape(1, -1).expand(N, -1)])   # S46: 1 + N rows
        pos = torch.arange(p, p + N + 1)
        res = None
        for i in range(self.NL):
            x, res = self._layer(i, x, res, pos)
        hidden = rms(res + x.float(), self.norm).bfloat16()[1:]               # [N, H]: the mask rows (S46)
        base = (hidden.float() @ self.head32.t()).bfloat16()                  # [N, V] (bf16 GEMM)
        f_rnn = self.mix(self.last_feat, self.NL, self.mk_norm)               # [1, H]
        ctx = self.rnn_b.reshape(1, -1) + torch.cat([hidden.float(), f_rnn.float().expand(N, -1)], -1) @ self.rnn_w[:, 2 * self.R:].t()
        state = torch.zeros(1, self.R, dtype=torch.bfloat16)
        prev = int(anchor)
        out = []
        rb = lambda t: t.bfloat16().float()  # noqa: E731
        for i in range(N):
            inp = torch.cat([state, self.w1[prev].reshape(1, -1)], -1).float()
            raw = ctx[i:i + 1] + inp @ self.rnn_w[:, :2 * self.R].t()
            gate, cand, o = rb(raw[:, :self.R]), rb(raw[:, self.R:2 * self.R]), rb(raw[:, 2 * self.R:])
            gate = rb(torch.sigmoid(gate))
            cand = rb(torch.tanh(cand))
            state = (rb(gate * state.float()) + rb(rb(1.0 - gate) * cand)).bfloat16()
            latent = torch.tanh(o).bfloat16()
            bias = (self.fold_b + latent.float() @ self.fold_w.t()).bfloat16()
            lg = (base[i].float() + bias.float().reshape(-1)).bfloat16().float()[:W.VOCAB]
            prev = int(lg.argmax()) if not getattr(self, "no_markov", False) else int(base[i].float()[:W.VOCAB].argmax())
            out.append(prev)
        return out
