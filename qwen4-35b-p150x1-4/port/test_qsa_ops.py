# flash1: op check for Qwen Sparse Attention on tt-metal's DeepSeek-DSA ops (card test, random data vs torch).
#  - KV rows per KV head packed as [V(256) | K(256)] -> sparse_sdpa's "V = leading v_dim columns" works as is;
#    q padded to [0(256) | q(256)] and 12 -> 32 heads.
#  - indexer: indexer_score_dsa(q[1,4,S,128], kc[1,1,Nb,128], w=1/sqrt(128)) == sum_h relu(q.k)/sqrt(128) (QSA).
#  - topk_large_indices for the top-512 blocks.
import os, sys, time, math
import torch, ttnn

torch.manual_seed(0)
dev = ttnn.open_device(device_id=0, l1_small_size=32768)
print("device type", type(dev).__name__, flush=True)
T, S, NKV, HD, HQ = int(os.environ.get("T", "8192")), int(os.environ.get("S", "32")), 2, 256, 24
FMT = os.environ.get("KVF", "bf16")
pc = lambda a, b: torch.corrcoef(torch.stack([a.flatten().float(), b.flatten().float()]))[0, 1].item()

# ---------- KV cache write + sparse_sdpa ----------
K = torch.randn(NKV, T, HD) * 0.5
V = torch.randn(NKV, T, HD) * 0.5
Q = torch.randn(HQ, S, HD) * 0.5
pos = torch.arange(T - S, T)                      # query positions (the last S tokens)
dt = {"bf16": ttnn.bfloat16, "fp8": ttnn.fp8_e4m3}[FMT]
cache = ttnn.zeros([NKV, 1, T, 2 * HD], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)   # slot = kv head
if FMT != "bf16":
    cache = ttnn.typecast(cache, dt)
CH = 2048
t0 = time.time()
for g in range(NKV):
    for s0 in range(0, T, CH):
        rows = torch.cat([V[g, s0:s0 + CH], K[g, s0:s0 + CH]], -1).view(1, 1, CH, 2 * HD).to(torch.bfloat16)
        x = ttnn.from_torch(rows, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        if FMT != "bf16":
            x = ttnn.typecast(x, dt)
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(cache, x, slot_idx=g, layer_idx=0, num_layers=1,
                                                                  kv_actual_global=s0, cluster_axis=None)
ttnn.synchronize_device(dev)
print(f"[kv] wrote {NKV}x{T} rows ({FMT}) in {time.time()-t0:.2f}s", flush=True)
back = ttnn.to_torch(cache if FMT == "bf16" else ttnn.typecast(cache, ttnn.bfloat16)).float()
kv_ref = torch.cat([V, K], -1)
if FMT != "bf16":
    kv_ref_q = kv_ref.to(torch.float8_e4m3fn).float()
else:
    kv_ref_q = kv_ref.to(torch.bfloat16).float()
print(f"[kv] cache readback equals the packed rows: {torch.equal(back[:, 0], kv_ref_q)}", flush=True)

# selection: for each query, 2048 random earlier tokens + itself (like QSA's top-512 blocks + tail)
TOPK = 2048 + 128
idx = torch.full((S, TOPK), -1, dtype=torch.int64)
for s in range(S):
    p = int(pos[s])
    blocks = torch.randperm(p // 4)[:512]
    tok = (blocks.view(-1, 1) * 4 + torch.arange(4)).flatten()
    tail = torch.arange((p + 1) // 4 * 4, p + 1)
    sel = torch.cat([tok, tail])
    idx[s, : sel.numel()] = sel
scale = HD ** -0.5
ref = torch.zeros(HQ, S, HD)
for h in range(HQ):
    g = h // (HQ // NKV)
    for s in range(S):
        sel = idx[s][idx[s] >= 0]
        k_, v_ = kv_ref_q[g, sel, HD:], kv_ref_q[g, sel, :HD]
        a = torch.softmax((Q[h, s].to(torch.bfloat16).float() @ k_.T) * scale, -1)
        ref[h, s] = a @ v_
idx_u = idx.clone(); idx_u[idx_u < 0] = 0xFFFFFFFF
idx_t = ttnn.from_torch(idx_u.to(torch.int64).view(1, 1, S, TOPK).to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
outs = []
t0 = time.time()
for g in range(NKV):
    qp = torch.zeros(1, 32, S, 2 * HD)
    qp[0, :HQ // NKV, :, HD:] = Q[g * HQ // NKV:(g + 1) * HQ // NKV]
    q_t = ttnn.from_torch(qp.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    o = ttnn.transformer.sparse_sdpa(q_t, cache, idx_t, v_dim=HD,
                                     kv_format=ttnn.transformer.SparseKVFormat.BF16 if FMT == "bf16" else ttnn.transformer.SparseKVFormat.FP8_E4M3,
                                     scale=scale, k_chunk_size=128, cache_batch_idx=g)
    outs.append(ttnn.to_torch(o).float()[0, :HQ // NKV])
ttnn.synchronize_device(dev)
out = torch.cat(outs)
print(f"[sdpa] {FMT} pcc vs torch {pc(out, ref):.6f}, max abs diff {(out-ref).abs().max():.4f} ({time.time()-t0:.2f}s incl. compile)", flush=True)

# ---------- indexer + top-k ----------
Nb = T // 4
qi = torch.randn(1, 4, S, 128)
kc = torch.randn(1, 1, Nb, 128)
kc_pad = torch.cat([kc, torch.zeros(1, 1, S, 128)], 2)     # S zero keys after the real ones: chunk_start = Nb makes every real key visible
w = torch.full((1, 1, S, 4), 1 / math.sqrt(128))
q_t = ttnn.from_torch(qi.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
k_t = ttnn.from_torch(kc_pad.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
w_t = ttnn.from_torch(w.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
try:
    sc = ttnn.experimental.indexer_score_dsa(q_t, k_t, w_t, chunk_start_idx=Nb)     # chunk_start >= Nb: every key visible
    sc_h = ttnn.to_torch(sc).float()[0, 0, :S, :Nb]
    sref = (torch.relu(qi.to(torch.bfloat16).float() @ kc.to(torch.bfloat16).float().transpose(-1, -2)) / math.sqrt(128)).sum(1)[0]
    print(f"[idx] indexer_score_dsa pcc vs torch {pc(sc_h, sref):.6f}, shape {tuple(sc.shape)}, layout {sc.layout}", flush=True)
    sc_rm = sc if sc.layout == ttnn.ROW_MAJOR_LAYOUT else ttnn.to_layout(sc, ttnn.ROW_MAJOR_LAYOUT)
    sc_rm = ttnn.typecast(sc_rm, ttnn.bfloat16) if sc_rm.dtype != ttnn.bfloat16 else sc_rm
    ti = ttnn.experimental.topk_large_indices(sc_rm, k=512, valid_length=Nb)
    ti_h = ttnn.to_torch(ti).to(torch.int64)[0, 0, :S]
    agree = []
    for s in range(S):
        r = set(torch.topk(sc_h[s], 512).indices.tolist()); c = set(ti_h[s].tolist())
        agree.append(len(r & c) / 512)
    print(f"[topk] overlap with torch top-512 on the card's own scores: mean {sum(agree)/S:.4f}, min {min(agree):.4f}", flush=True)
except Exception as e:
    print(f"[idx] failed: {str(e)[:600]}", flush=True)
ttnn.close_device(dev)
print("QSA_OPS_DONE")
