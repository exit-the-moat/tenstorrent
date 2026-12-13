# flash1: one QSA attention layer (layer 3 weights) on the card vs a torch transcription of the HF qwen4_exp
# attention (Qwen3_5Attention + Qwen4ExpTextQSAIndexer, fp32), at a context > 2,051 tokens so the top-512 block
# selection is active. Prefill in chunks, then a few decode steps.
import os, sys, math, time
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
from flash_card import hf, PFX, CACHE, ckc
from flash_qsa import QSAAttention, CR, TOPB
import mmcfg
from models.demos.blackhole.qwen36.tt.rope import compute_rope_freqs

T = int(os.environ.get("T", "6144")); C = int(os.environ.get("C", "1024")); ND = int(os.environ.get("ND", "4"))
KVF = os.environ.get("KVF", "bf16")
L = 3
p = f"{PFX}layers.{L}.self_attn."
sd = hf([k for k in __import__("flash_card").WMAP if k.startswith(p)])
torch.manual_seed(0)
N = T + ND
x = (torch.randn(N, 2560) * 0.8).to(torch.bfloat16)
cos, sin = compute_rope_freqs(64, max(N, 4096) + 64, 1e7)

# ---------------- torch reference ----------------
def rmsn(t, w, eps=1e-6):
    tf = t.float()
    return tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + eps) * (1 + w.float())
def rope(t, pos):                                   # t [..., n, D], first 64 dims rotated (rotate_half on 64)
    c, s = cos[pos], sin[pos]                       # [n, 64]
    r, rest = t[..., :64], t[..., 64:]
    r1, r2 = r[..., :32], r[..., 32:]
    rot = torch.cat([-r2, r1], -1)
    return torch.cat([r * c + rot * s, rest], -1)
W = {k[len(p):]: v.float() for k, v in sd.items()}
xf = x.float()
qg = (xf @ W["q_proj.weight"].T).view(N, 24, 512)
q, gate = qg[..., :256], qg[..., 256:].reshape(N, -1)
pos = torch.arange(N)
q = rope(rmsn(q, W["q_norm.weight"]).transpose(0, 1), pos)                # [24, N, 256]
k = rope(rmsn((xf @ W["k_proj.weight"].T).view(N, 2, 256), W["k_norm.weight"]).transpose(0, 1), pos)
v = (xf @ W["v_proj.weight"].T).view(N, 2, 256).transpose(0, 1)
qk = xf @ W["indexer.index_qk_proj.weight"].T
qi = rope(rmsn(qk[:, :512].view(N, 4, 128), W["indexer.q_layernorm.weight"]).transpose(0, 1), pos)   # [4, N, 128]
kraw = qk[:, 512:]
nbt = N // CR
pooled = rmsn(kraw[: nbt * CR].view(nbt, CR, 128).mean(1), W["indexer.k_layernorm.weight"])
kc = rope(pooled.unsqueeze(0), torch.arange(nbt) * CR)[0]                  # [nbt, 128]
def ref_row(t):
    nb = (t + 1) // CR
    if nb > 0:
        sc = (torch.relu(qi[:, t] @ kc[:nb].T)).sum(0) / math.sqrt(128)
        sel_b = sc.topk(min(TOPB, nb)).indices
        tok = (sel_b.view(-1, 1) * CR + torch.arange(CR)).flatten()
    else:
        tok = torch.tensor([], dtype=torch.long)
    sel = torch.cat([tok, torch.arange(nb * CR, t + 1)])
    out = torch.zeros(24, 256)
    for h in range(24):
        g = h // 12
        a = torch.softmax(q[h, t] @ k[g, sel].T / 16.0, -1)
        out[h] = a @ v[g, sel]
    return (out.reshape(-1) * torch.sigmoid(gate[t])) @ W["o_proj.weight"].T
check_rows = list(range(T - C, T - C + 8)) + list(range(T - 8, T)) + list(range(T, N))
t0 = time.time()
ref = {t: ref_row(t) for t in check_rows}
print(f"[ref] {len(check_rows)} rows in {time.time()-t0:.0f}s", flush=True)

# ---------------- card ----------------
dev = ttnn.open_device(device_id=0, l1_small_size=32768)
att = QSAAttention(dev, sd, p, CACHE / f"L{L:02d}", sessions=2, max_ctx=((N + C - 1) // C) * C + C, kv_fmt=KVF, chunk=C,
                   ckc=ckc(), mm=mmcfg.mm, rope_tab=(cos, sin))
SESSION = 1
got = {}
t0 = time.time()
for s0 in range(0, T, C):
    xs = ttnn.from_torch(x[s0:s0 + C].view(1, 1, C, 2560), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    cs = ttnn.from_torch(cos[s0:s0 + C].view(1, 1, C, 64).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    sn = ttnn.from_torch(sin[s0:s0 + C].view(1, 1, C, 64).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    o = ttnn.to_torch(att.prefill(xs, SESSION, s0, C, cs, sn)).float().reshape(C, 2560)
    for t in check_rows:
        if s0 <= t < s0 + C:
            got[t] = o[t - s0]
print(f"[card] prefill {T} tokens in {time.time()-t0:.1f}s", flush=True)
# decode needs the raw-key ring of the incomplete block and the 32-row windows: prime them from the prefill rows
for t in range(T, N):
    if t == T:
        assert T % 128 == 0
    xs = ttnn.from_torch(x[t:t + 1].view(1, 1, 1, 2560), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    cs = ttnn.from_torch(cos[t:t + 1].view(1, 1, 1, 64).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    sn = ttnn.from_torch(sin[t:t + 1].view(1, 1, 1, 64).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    got[t] = ttnn.to_torch(att.decode(xs, SESSION, t, cs, sn)).float().reshape(-1)[:2560]
pc = lambda a, b: torch.corrcoef(torch.stack([a, b]))[0, 1].item()
for name, rows in [("prefill first rows of last chunk", check_rows[:8]), ("prefill last rows", check_rows[8:16]),
                   ("decode", check_rows[16:])]:
    ps = [pc(got[t], ref[t]) for t in rows]
    rl = [((got[t] - ref[t]).norm() / ref[t].norm()).item() for t in rows]
    print(f"[cmp] {name}: pcc min {min(ps):.5f} mean {np.mean(ps):.5f}, rel-L2 max {max(rl):.4f}", flush=True)
ttnn.close_device(dev)
print("QSA_LAYER_DONE")
