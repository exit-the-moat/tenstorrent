# PFL: Qwen4-35B-A3B prefill, cards 2 (worker pfl)

Worktree `/opt/qwen4/pfl`, branch `q4/pfl`, based on `5ebd73a` (q4/pf, the code of the 581 tok/s number; 3eb0ee8 does
not contain the prefill fixes). Local commits only, nothing pushed. Run dir `/opt/qwen4/runs/pfl/`.

## Step 1: breakdown of one 8k chunked prefill (TPPrefillB, C=2048, 4 chunks x 40 layers, card 2, 1 card)

Timers: `pf.tm` / `dm.tm` (flash_tp_prefill.py, flash_tp_moe2.py). Two kinds of numbers:
- **unsplit** (default): host time per bucket. Async device work is charged to whichever bucket first syncs.
- **split** (`FLASH_MOE_SPLIT=1` + pfl syncs after dense and tail): device time per bucket, sums to the chunk time.

| bucket (8k prompt, 14.1 s baseline) | split ms | % | notes |
|---|---|---|---|
| dense block, all layers | 7,013 | 65 % | GDN + QSA + HC + shared expert |
|   GDN mixer (30 layers) | 3,565 | 33 % | `mix.forward(mode="chunk")`, incl. in/out projections |
|   QSA attention (10 layers) | 1,982 | 19 % | `mix.prefill` |
|   HC (hyper-connection) gates, 2 per layer | 1,288 | 12 % | `gr_rows` / `inject_rows`, small ops and the lowrank mix |
|   shared expert | 151 | 1.4 % | |
| MoE block (`BlockMoE`) | 3,115 | 29 % | |
|   route (device softmax + top-8, read 8 ids + 8 weights/row) | 279 | 2.6 % | |
|   plan (host block layout) | 293 | 2.8 % | |
|   gather (embedding of rows into blocks) | 261 | 2.4 % | |
|   FFN (2 x `sparse_matmul`, HiFi4, BLK 64) | 1,696 | 16 % | |
|   back (combine, 8 slots) | 555 | 5.2 % | |
| tail (add, inject, allreduce on 1 card) | 145 | 1.4 % | |
| PLE (fetch + device finish) | 130 | 1.2 % | |
| **total (chunk loop, ring skipped)** | **10,515** | | 779 tok/s |

**Correction to pf.md:** the "route = 72 % host routing" bucket at 8k (8.5 s unsplit) was the drain of queued dense
work at the first readback, not router time. Split, route is 0.28 s (2.6 %). The host-routing diagnosis should be
re-checked for the 1k numbers too (same mechanism likely).

**Second finding: the ring is pure overhead on one card.** With all 256 experts resident (TPPool, one card), the
per-layer `ring.write` / `prefetch` / `to_ring` still build host bytes in threads and push device copies. Skipping
them when the layer is fully resident (`PFL_NORING=1`, commit on q4/pfl) is bit-identical (logits max|diff| 0.0,
top-1 equal):

| run (8k, C=2048, card 2) | chunk s | tok/s |
|---|---|---|
| base (q4/pf code, unsplit) | 14.13 | 579.9 |
| `PFL_NORING=1` (unsplit) | 10.08 | 812.7 |
| `PFL_NORING=1` split timers | 10.52 | 779.1 |

## Achieved TFLOP/s per family (8k, FLOPs from the config: H 2048, I 512, 256 experts top-8, GDN 16k/32v x 128, QSA 16 heads x 256, 40 layers)

Peak (tt-metal tech report `tech_reports/GEMM_FLOPS/GEMM_FLOPS.md`, per matrix engine, BH 1.35 GHz): LoFi 5.4,
HiFi2 2.7, HiFi4 1.35 TFLOPS. Full chip not given in the report: 110 usable Tensix (see CLAUDE.md) x 5.4 = ~594 LoFi,
~297 HiFi2, ~148 HiFi4 TFLOPS. Whether BF8/BF4 inputs change the peak is not stated in the docs: not assumed here.

| family | FLOP per 8k prefill (projections only) | split time | achieved TFLOP/s | % of HiFi4 peak (148) |
|---|---|---|---|---|
| MoE expert FFN (2 sparse matmuls, 8 of 256, I=512) | ~16.5 T | 1.70 s | ~9.7 | 6.6 % |
| GDN projections (30 layers, ~67 MFLOP/token/layer) | ~16.5 T | GDN 3.57 s (incl. chunk kernel) | >= 4.6 | <= 3 % |
| QSA projections (10 layers, ~55 MFLOP/token/layer) | ~4.5 T | QSA 1.98 s (incl. attention core ~5.5 T) | ~2.3 (proj) | ~1.5 % |

Every family is 1-7 % of the HiFi4 peak. The matmuls are HiFi4 everywhere in prefill (`ck` in flash_tp_moe2.py:30,
flash_tp_prefill.py:106, `ckc()`), while decode runs LoFi (QWEN36_DECODE_MATH_FIDELITY default LoFi, flash_tp.py:157).
That mismatch is the first lever (see step 2).

## Step 2 candidates (in progress)

1. Math fidelity for prefill matmuls: HiFi4 -> LoFi/HiFi2 (decode already runs LoFi on the same weights). Up to 4x on
   the matmul time; numerics change, gate = GSM-10 within 1 + PCC of logits vs base.
2. Fully resident layers: skip ring work (done, `PFL_NORING`, bit-identical).
3. HC gates: 1.3 s of small ops, fuse or move into one program.
4. GDN chunk: check the upstream/kda ops (`ttnn/cpp/ttnn/operations/experimental/kda` exists in our tree, affine scan
   only) before any rewrite.
## Step 2 results (8k, card 2, unsplit timers unless noted; all on q4/pfl)

| change | chunk s | tok/s | numerics vs base | verdict |
|---|---|---|---|---|
| base q4/pf code (`5ebd73a`) | 14.13 | 580 | reference | |
| ring skip, all experts resident (`PFL_NORING=1`) | 10.08 | 813 | logits bit-identical (max\|diff\| 0.0, top-1 equal) | **adopt** (1 card, fully resident) |
| + HC big-chunk path: one rms_norm + mul over the hyper tensor (`PFL_HC_FULL=1`, commit e2ca05d) | 9.64 | 850 | bit-identical (max\|diff\| 0.0) | **adopt** (-4 %) |
| prefill matmul fidelity HiFi4 -> LoFi (`PFL_FID=LoFi`, prefill only) | 9.56 (on top of ring skip) | 857 | PCC 0.918, top-1 equal, max\|diff\| 4.5 | reject: +5 % only, big numeric change |
| expert block 128 rows (`FLASH_MOE_BLK=128`) | 10.27 | 798 | not compared | reject: no gain |

Adopt-set (ring skip + HC cut) = 9.64 s per 8k = **850 tok/s** vs 580 (+47 %), bit-identical logits.
Quiet-host rule: these are single runs on a shared host, not counted repeats. The two adopted changes are exact, so
their numbers are a lower bound on the gain; re-measure interleaved before any claim.

### Why the rest is not a quick switch

- **Fidelity is not the limit.** Expert FFN time barely moves under LoFi (6.05 -> 6.61 s in the unsplit runs, noise
  level) and block size does not move it either. The bsfp4 expert path is limited by its kernel/weight path, not by
  matmul math. FFN is about 16 % of the chunk, roughly 10 ms per layer per 2048 rows, about 40 GB/s of expert weight
  reads against a 450 MB/layer weight set: far below DRAM bandwidth, so the stall is in the kernel. Changing that is
  kernel work (bsfp4 decode in the sparse matmul), not a config switch.
- **GDN chunk (33 % of the chunk)** runs `models/experimental/gated_attention_gated_deltanet/tt/ttnn_delta_rule_seq.py`
  (`chunk_gated_delta_rule_seq`, chunk 128, sub-chunks of 2048 rows for L1). Its triangular inverse is a batched
  30-step Horner on 32x32 blocks per call (`_solve_lower_triangular_ttnn`, `_compute_L_inv_ttnn`); there is no Python
  loop over chunks. Upstream d1815133b has no prefill chunk op for this (`fused_recurrent_gated_delta_rule` is decode
  only; `kda` is the affine exclusive scan). So GDN prefill speed means rewriting that solve, not swapping an op.
- **QSA attention (19 %)**: not examined beyond the split timer.
- **Device profiler** (`TT_METAL_DEVICE_PROFILER=1` with a writable profiler dir, `run_pfl_prof.sh`): the buffers
  overflow on one 2048-row chunk (markers dropped) and the dump has no op labels. A per-op table needs the op-level
  profiler flow (tt-metal `process_device_log.py`) and a smaller slice; not done.

### Step 3 (not done)

One-card TPPrefill at C=128/256 (static CB clash at L1 1,335,296) and C=1024 (`_round` index 3776 out of 512) were
not reproduced in this lane: the runs used TPPrefillB at C=2048 on q4/pf code.

### Commits on q4/pfl

- 2758b97 split-mode syncs around dense and tail (diagnostic)
- 2078977 split-mode timers inside dense (hc, mixer, shared expert)
- d49fe14 this file (step 1)
- e8d6183 PFL_FID prefill-only fidelity override (default unchanged)
- e2ca05d HC big-chunk path: full-tensor rms_norm (PFL_HC_FULL, default on)
- PFL_NORING (ring skip) is in flash_tp_moe2.py on this branch, default off; adopt it as the default for 1 card once
  main agrees.