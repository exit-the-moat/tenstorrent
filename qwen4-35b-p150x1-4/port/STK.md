# STK: stock tt-metal ops on Qwen4-35B-A3B decode (card 1, development numbers)

Tree: worktree `/opt/qwen4/stk` (branch `q4/stk`, base 62523b6). Live tree `/opt/qwen4/model` not touched.
Launch: `bench/stk_run.sh <name> <timeout> <script>` (card lock `card1.lock`, quiet-flag check, `podman stop -t 60`).
Host was NOT exclusive: all µs below are development numbers (traced, unit level), not counted runs.
Per-token effect: 1 ms saved at the 20.15 ms/token baseline is about +2.6 tok/s.

## Summary

| # | candidate | verdict | unit result (traced) | est. per token |
|---|---|---|---|---|
| 1 | dense SDPA decode, T <= 2048 | **WIN, not wired** | 117 tok: 111.4 -> 19.4 us/layer; 2001 tok: 350.9 -> 43.5 us/layer; PCC 0.99996 vs torch | ~0.9 ms at 117 tok (x10 QSA layers), ~3.1 ms at 2001 tok; +2.3 tok/s at short ctx before adapter |
| 2 | nlp_concat_heads_decode | closed, loses | reshape 6.3 us vs stock 13.4 us (PCC 0.999999 both) | none |
| 3a | partial RoPE via rotary_embedding_hf | small, numerics change | Q half: 27.5 -> 23.7 us/layer (PCC 0.999997 vs 0.999998; maxabs 0.0113 vs 0.0072) | ~0.05 ms (Q half only; K not benched) |
| 3b | attention gate: multiply(SIGMOID fused) | small win, env flag exists | 11.6 -> 8.1 us/layer (PCC identical, maxabs identical 0.0156) | ~0.035 ms (~+0.1 tok/s) |
| 4 | masked greedy argmax (tt_sampling) | closed by existing measurement | not re-benched: mk5 probe4 mask-add row-major argmax 297 us vs adopted sliced argmax 78.5 us traced | none |
| 5 | minimal_matmul(fuse_swiglu) for shared expert | closed on source | `minimal_matmul_device_operation.cpp:271` requires grid >= 2x2; at M=1 it pads a second row (the same mechanism that closed the HC mm1/mm2 lever: +39 us/site) | none; not benched |
| 6 | LoFi / HiFi2 + packer_l1_acc on in/out projections | closed, no speed | in-proj 105.7 / 106.4 / 106.2 us; out-proj 125.3 / 125.5 / 125.5 us (HiFi4 / LoFi / HiFi2); LoFi maxdiff 0.047 | none (bandwidth-bound; numerics would change) |

Priority of wiring if main wants to proceed: 1 (needs K/V cache adapter + gate), then 3b (existing `Q4_ATT_OUT=1` flag, needs a bit-check),
then 3a (small, numerics change).

## 1. Dense SDPA decode for short context (replaces the sparse_sdpa pair while T <= indexer budget)

Bench: `bench/dense_sdpa.py` (log `bench/dense3.log`), synthetic bf16 KV, cache capacity S=4096, traced, inner 10 x reps 5.
Current path reproduced: per KV head slice + pad to [1,32,1,512] + `sparse_sdpa` over the 2,176-slot index row + to_layout + slice, concat.
Dense path: one `transformer.scaled_dot_product_attention_decode` over K/V caches [1,2,S,256] with `cur_pos`, unpadded 24 heads,
`SDPAProgramConfig(8x8, q_chunk 0, k_chunk 128)`.

| pos (valid tokens) | sparse path µs/layer | dense path µs/layer | saving µs/layer | PCC dense vs torch | PCC sparse vs torch |
|---|---|---|---|---|---|
| 116 (117) | 111.4 | 19.4 | 92.0 | 0.999960 | 0.999789 |
| 2000 (2001) | 350.9 | 43.5 | 307.4 | 0.999948 | 0.999774 |

Not bit-exact to the sparse path (PCC dense vs sparse 0.99975-0.99979; dense is the closer one to torch).

Debugging record (`bench/dense_dbg.py`, log `bench/dbg.log`):
- Padding Q to 32 heads with the dense op gave PCC 0.81 vs torch: the op groups heads by padded count (32/2 = 16 per KV head),
  not 24/2 = 12. Unpadded 24 heads: PCC 1.0000. Per-KV-head calls (NKV=1, 12 heads padded to 32): also 1.0000 (2 calls).
- Default SDPA program config overflows L1 (CB 2.47 MB > 1.57 MB): the explicit 8x8 config is required.

Not yet done:
- Production layout: `flash_qsa` keeps one V|K slab per session/KV head ([sessions*2,1,T,512]). The dense op needs separate K and V
  caches, so the adapter is either a second K/V cache written beside the slab, or a read-side split. Cost not measured yet.
- The indexer (11.6 us/layer) is skipped on this path; not included in the numbers above.
- Gate before wiring: layer PCC on real activations, traced == eager, token-stream identity over counted prompts, GSM-10.

## 2. nlp_concat_heads_decode: closed

Bench `bench/small.py` (log `bench/small.log`). The dense output is [1,1,24,256]; its row-major order is already head-major, so the
head concat is one reshape to [1,1,1,6144] (6.3 us traced). The stock op needs a HEIGHT-sharded input with 32 padded heads
(`ttnn.experimental.nlp_concat_heads_decode`, input checks in `nlp_concat_heads_decode_device_operation.cpp:38-68`), plus
to_memory_config and sharded_to_interleaved and a slice: 13.4 us. Both PCC 0.999999.

## 3a. Partial RoPE: rotary_embedding_hf vs the 4-op form

Bench `bench/rope.py` (log `bench/rope.log`), q [1,1,24,256], rotary 64 dims, HF rotate-half. Current form (flash_qsa `_rope1`, ROPE2):
x*cos256 + rot_sl(x)*sin256. Stock form: slice 64, transpose, pad the decode row to a 32-row tile, `rotary_embedding_hf`
(is_decode_mode=False; the qwen36 reference's form), slice, transpose, concat the tail.
Result: current 27.5 us, stock 23.7 us, both PCC > 0.99999 vs torch, stock maxabs error 0.0113 vs 0.0072 (bf16 rounding differs).
Only the q tensor was benched; the k tensor (2 heads) would save a little more. Numerics change, so the gate applies.

## 3b. Attention output gate fused into the multiply

Bench `bench/small.py`. `ttnn.multiply(o, g, input_tensor_b_activations=[SIGMOID])` 8.1 us vs `multiply(o, sigmoid(g))` 11.6 us, identical
PCC and max error vs torch. The tree already has this as `Q4_ATT_OUT=1` (`flash_qsa.py:42`, default 0). Expected: about 3.5 us x 10 layers.

## 4. Masked greedy argmax: closed by the existing measurement

Not re-benched. `research/qwen4-notes/mk5.md` (probe4, table at lines 91-98): `ttnn.argmax` on row-major logits with a mask add
(the tt_sampling masking approach) = 297 us traced, 20/20; the adopted sliced version (`probe5`) = 78.5 us traced (slice alone 20 us),
20/20. The masked variant is slower. The live decode uses the adopted path (`flash_tp_dec.py:343-347` region, `argmax_rows`).

## 5. minimal_matmul(fuse_swiglu=True) for the shared expert: closed on source

Read only: `minimal_matmul_device_operation.cpp:271` requires `compute_with_storage_grid_size` x >= 2 and y >= 2. At M = 1 (one 32-row
tile) the op pads a second M row, the same mechanism that closed the HC mm1/mm2 lever (`df2-design.md`, "minimal_matmul M_block_size=1:
closed": +39.4 us/site). Not benched, so the closure rests on the source constraint and the HC measurement.

## 6. Compute-config A/B on the attention projections: closed, no speed

Bench `bench/ckc.py` (log `bench/ckc.log`): bf8 weights, 32-row decode tile, default matmul program config (a relative A/B only).
- in-proj [2560, 14080]: HiFi4 fp32 packer-off 105.7 us (PCC vs fp64 0.999969), LoFi packer-on 106.4 us (0.999883, maxdiff vs HiFi4 0.047),
  HiFi2 packer-on 106.2 us (0.999964).
- out-proj [6144, 2560]: HiFi4 125.3 us, LoFi 125.5 us, HiFi2 125.5 us.
The fidelity change costs nothing in time, so these matmuls are bandwidth bound: the only effect of LoFi is a numerics change.
Not pursued.

## Files

- Bench scripts: `bench/dense_sdpa.py`, `bench/dense_dbg.py`, `bench/small.py`, `bench/rope.py`, `bench/ckc.py`, launcher `bench/stk_run.sh`.
- Logs (server, `/opt/qwen4/stk/bench/`): `dense3.log`, `dbg.log`, `small.log`, `rope.log`, `ckc.log`. Each ends with `EXIT 0`.

## 1b. Dense on the V|K slab, slice + tilize included (bench/slab_bench.py, log bench/slab2.log, traced, dev numbers)

Adapter as written in flash_qsa._attend_dense (no second cache): per KV head, slice rows [0,2176) of the slab, to_layout TILE,
dense SDPA with k = v = slab, output columns 0:256.

| pos (valid) | sparse µs/layer | slab-dense µs/layer | PCC slab vs torch |
|---|---|---|---|
| 116 (117) | 111.3 | 132.7 (loses 21) | 0.999960 |
| 2000 (2001) | 351.4 | 189.4 (saves 162) | 0.999948 |

The per-layer copy (slice + tilize of 2176 x 512 per KV head) costs about 110 us regardless of position, which eats the win
at short context. Stopped before the PCC / token-stream gates, as agreed. Fix candidates: keep a TILE-layout dense K/V cache
written at update time (second cache, design question for main), or a smaller read window.

## 4. GSM-10 and the chunk path (dev gate)

GSM-10 (first 10 of prompts_gsm60_q4.json, reference answers, greedy, max 1024, on-card argmax, token-by-token prefill
through the decode path, flags printed from inside each run; logs bench/gsmb.log, gsmd.log, gsmr.log):
base 10/10, dense (Q4_DENSE_SDPA) 10/10, dense_rope (dense + ROPE_HF + ATT_OUT) 10/10.

Free-stream and drift: teacher-forced 64/64 identical; free 64-step stream differs from base at token 0 (prefill-end
near-tie, 2-ulp base margin, bf16 attention noise; dense and sparse equally accurate vs fp32 reference). Eager == traced
for dense and dense_rope (64/64). Hidden states vs golden CPU bf16 reference (golden_full.pt, per layer): base mean 0.97708,
dense 0.97658 (equal within noise).

Chunk path: UNGATED. The chunk fill (_sync_dense) is written but QSAAttention.prefill raises with Q4_DENSE_SDPA=1
until gated. Reason: one-card TPPrefillB fails (BsPool has no sparsity), TPPrefill fails for base too (static CB clash at
C=128 and C=256, _round index error at C=1024). Gate it on a configuration where the chunked prefill runs (2-card TP).
