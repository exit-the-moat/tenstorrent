# Qwen4-35B-A3B Blackhole p150a Night Report — 2026-12-10

All runs below are on `blackhole-host` (4 × Tenstorrent Blackhole p150a, 110 compute cores/card @ 1.35 GHz, 496 GB/s usable DRAM/card, `tt-metal` commit `3c0de7d6d`). All new optimization levers are **strictly opt-in (default OFF)** and committed **locally only** (never pushed). All quiet-host counted runs ran with zero other GPU workloads active and all locks clean (`/opt/qwen4/quiet.flag`).

---

## 1. Official Quiet-Host Counted Results Summary

| Workload | Cards | Branch @ Commit | Baseline | **New Counted Speed (Quiet Host)** | Speedup | Accuracy / Gate | Evidence JSON (on `blackhole-host`) |
|---|---:|---|---:|---:|---:|---|---|
| **Plain 1-Token Decode** (`batch=1`, 8-arm ABBA `A B B A \| B A A B`, `OMP=8`) | 1 (Card 0) | `q4/dec-merge @ f73fdb6` | `53.46 tok/s` (`18.71 ms/tok`) | **`115.26 tok/s` med** (`115.84` peak, `8.68 ms/tok`; `324` progs/tok vs `~1,991`) | **`2.16×`** (`-10.03 ms/tok`) | **GSM-60 `60/60` (`100%`)** | `/mnt/nvme/qwen4-cache/counted_abba_dec_merge_v3.json`, `dec_merge_v3_gsm60.json` |
| **DFlash2 Spec Decode** (`batch=1`, `bf4` draft head, `Q4_GDN6C=1`, `OMP=2`) | 1 (Card 0 / Card 2) | `q4/df2-merge @ b75a26c` | `53.46 tok/s` plain (`115.26` v3 plain) | **Card 2 GSM-60:** **`241.49 tok/s` agg / `248.06` med / `363.45` PEAK** (`22.31 ms/step`, `AL=5.69`, 8/60 prompts >300)<br>**Card 0 GSM-10:** **`240.95 tok/s` agg / `237.27` med / `309.18` peak** (`22.44 ms/step`, `AL=5.66`) | **`4.51×`** vs plain base (**`2.09×`** vs v3 plain) | **GSM-60 `59/60` (`98.3%`)** (Card 2)<br>**GSM-10 `10/10` (`100%`)** (Card 0) | `/mnt/nvme/qwen4-cache/df2_merge_gsm60_bf4_v6_quiet.json`, `counted_df2_v6_card0_gsm10.json` |
| **1-Card 8k Prefill — Co-Resident Zero-Reload `bsfp4` HiFi2** (`N=8192`, `C=8192`, `PF_REPS=5`, `OMP=8`) | 1 (Card 0) | `q4/p4-merge-v2 @ 28888a1` | `1,190.6 tok/s` (`6,881 ms`) | **`12,945.1 tok/s` med** (`632.8 ms`), max **`12,961.3 tok/s`** (`632.0 ms`); `C=4096`: `11,443.4 tok/s` (`24.36 GB` DRAM) | **`10.87×`** | `PCC=0.8837`, `top1_eq=True`, top-3 exact, **GSM-10 `10/10`** | `/mnt/nvme/qwen4-cache/counted_pf_nd1_v2_card0.json` |
| **1-Card 8k Prefill — Heroic Native `bf4_bf4` LoFi Sweet** (`N=8192`, `C=8192`, `PF_REPS=5`, `OMP=8`) | 1 (Card 0) | `q4/p4-merge-v2 @ 28888a1` | `1,190.6 tok/s` (`6,881 ms`) | **`14,716.2 tok/s` med** (`556.7 ms`), max **`14,729.9 tok/s`** (`556.1 ms`); `C=4096`: `13,333.2 tok/s` (`26.57 GB` DRAM) | **`12.36×`** (`2.0×` CMP 170HX!) | `PCC=0.8774`, `top1_eq=True`, **GSM-10 `10/10`** | `/mnt/nvme/qwen4-cache/counted_pf_nd1_v2_card0.json` |
| **2-Card 8k Prefill — `TP2 + EP2 + SP-HC` (4 eth links, `DROP_BS=0` co-resident)** (`N=8192`, `C=8192`, `PF_REPS=5`) | 2 (Cards 0 + 3, 2 cables) | `q4/p4-tp2 @ 0e153c0` | `1,190.6 tok/s` (1-card base) | **`25,136.1 tok/s` med** (`325.9 ms`), max **`25,156.4 tok/s`** (`325.6 ms`); all 5/5 reps > `25,080 tok/s` | **`21.13×`** | `PCC=0.8899`, `top1_eq=True`, **exact 3/3 top-3 `[1179, 694, 321]`**, **GSM-10 `10/10`** | `/opt/qwen4/runs/p4_tp2/launch_cert_25k.sh` |

*(Reference hardware comparisons: CMP 170HX = `150 tok/s` decode, `7,400 tok/s` 8k prefill on `1,493 GB/s` HBM2e; RTX 4080 SUPER = `~6,000 tok/s` Q5 prefill on `736 GB/s` GDDR6X.)*

---

## 2. Key Architectural Breakthroughs

### A. Plain 1-Token Decode (`53.46 → 115.26 tok/s`, `1,991 → 324` programs/token)
Worktree `/opt/qwen4/dec_merge` (`q4/dec-merge @ f73fdb6`):
1. **1-Program 66-Core Hyper-Connections + Fused Inject (`Q4_HCFUSE2=1 Q4_HCFUSE2_INJ=1 Q4_HCFUSE2_L1=1 Q4_HC2_SHARD_MO=1`):** Replaced 5–6 ops/site (`57.2 → 20.7 µs/site`, `-403` progs/tok, `-220 MB` DRAM), keeping `mixed` in L1 (`-15.5 µs/L` on `ExpertMM4`) and reading sharded L1 `o["mo"]` directly.
2. **Unified 9-Expert MoE + Phase-3 Tail Fusion (`Q4_RT8SM=1 Q4_SH9=1 Q4_RT9_FUSE=1 Q4_MOESKEL=1 Q4_MOETAIL=1 Q4_SKIP_ZERO_RY=1`):** Converted shared expert to `bsfp4` slot 256 (eliminating `TPShared`, `-360` progs/tok), fused 72-core `Router9` (`20.2 → 8.9 µs/L`), and fused `Combine + skip_ry + inject` into `ExpertMM4.fused` Phase 3 (`67.0 → 50.3 µs/L`).
3. **GDN, QSA, PLE & LMHead (`Q4_GDNQ_OPT=1 Q4_GDN_OUT_L1=1 Q4_GDN_L1_MO=1 Q4_GQB_FAST=1 Q4_QSA_FUSE=1 Q4_QSA_BSFP4=1 Q4_QSA_KVWRITE=1 Q4_DENSE_NOIDX=1 Q4_PLE_OVL=1 Q4_PLE_FUSE=1 Q4_LMH_AMAX=1`):** `gdnq5` `31.6 → 13.3 µs/L` (2.4×), `GqbLin` bit-exact skeleton port, QSA `qkv` `bsfp4` + bit-exact fused KV cache write inside `attnp2` (`-30` progs/tok), 40 PLE ops → 2 ops + CQ0 overlap hiding host PLE behind Layer 0, and `LMH_AMAX + LMH_NOOUT` skipping 31.7 MB logit write (`926.7 → 638.0 µs`, 90.5% DRAM BW).

### B. 1-Card DFlash2 Speculative Decode (`241.5 agg / 248.1 med / 363.45 peak tok/s`, `22.31 ms/step`)
Worktree `/opt/qwen4/df2_merge` (`q4/df2-merge @ b75a26c`):
- **Drafter (`3.57 ms/step`):** 5-layer `FastDFlash2Runner` with DRAM SDPA (`2.57×`), 20-core fused `df2_qkv_rope_kvtail` + `df2_append_fused` (`-0.73 ms/step`), 64-core on-card draft prep (`Q4_DF2_DEV_PREP=1`), bit-exact `LMH_TOPK_FAST + bf4 LoFi` (`1.30 → 0.83 ms`), 8-core on-card `DraftLin1D` (`Q4_DF2_HPROJ_CARD=1`), and SIMD tree walk eliminating OpenBLAS `SGEMV` thread wakeup storms (`974/5426 µs → 155/176 µs`).
- **Verify (`18.62 ms/step` across 40L `R=8`):**
  - 68-core 1-program `hc2_m8` + fused Phase-0 inject (`69.1 → 26.4 µs/site`, `-3.44 ms/step`, 2.61×)
  - 110-core `ExpertMMVFSQ4` (`Q4_DF2_MOE_FS=1 Q4_DF2_MOE_OPT=1`: `205.8 → 150.3 µs/L` at `U=22+1sh`, upgraded `LoFi → HiFi2`!) + 72-core `Router9M8Fused` (`Q4_RT9_M8=1`: `36.6 → 18.0 µs/L`)
  - 5-op bit-exact `QSAFusedVerify` (`136.6 µs/L`, `7.1×` faster, zero KV rollback)
  - `gdnq6c` (`Q4_GDN6C=1`: `67.6 → 55.2 µs/L` hiding 99% of 8 MB rollback snapshots) + 64-core `commit(keep)`
  - On-card `R=8` PLE + unified single-trace 40-layer verify (`Q4_DF2_DEV_PLE=1`), zero-alloc `HostPLE.embed_batch_into_u16()` (`Q4_DF2_PLE_FAST=1`, `-1.60 ms/step`), 64-core verify prep (`Q4_DF2_VER_PREP=1`), zero-copy L1 shard handoffs (`Q4_DF2_SHARD_HANDOFF=1`), and bit-exact `ink_lmh` `R=8 amax noout` (`0.80 ms`).
- **Important operational note:** Always run DFlash2 with **`OMP=2`** (not `OMP=8`, which adds `+1.54 ms` OpenMP overhead on small CPU ops) and keep `Q4_HCFUSE2_M8_OPT=0`, `Q4_DF2_GQB_M8=0`.

### C. 1-Card (`12.9k–14.7k tok/s`) & 2-Card (`25,156 tok/s`) 8k Prefill
Worktrees `/opt/qwen4/p4_merge_v2` (`q4/p4-merge-v2 @ 28888a1`) and `/opt/qwen4/p4_tp2` (`q4/p4-tp2 @ 0e153c0`):
1. **Single-Pass L1-Resident HC (`PFL_HC_1PASS=1`, `hc1p_s2`):** `S=2, BATCH=2` 55-pair half-width megafusion in 4 pairwise-disjoint `NOC_CMD_PATH_RESERVE`-safe quadrants (`NOC_0` min corner, `NOC_1` max corner) + cached `RuntimeArgs`/`common_runtime_args` (`356.8 → 102.8 ms` @ 8k, `59.0 ms` @ 4k per card for 2-card SP-HC).
2. **GDN Turbo V2 (`PFL_GDN_TURBO=1 PFL_GDN_TURBO_V2=1`):** 96-core 1-program `GdnTurboFused` with **2→4→8→16→32 Hierarchical Block Schur WY inverse** (50,000× more accurate than 16×16 Euler under TF32, eliminating repeated-prompt NaN/Inf!) + `NS=2` V-column split scan for `TP=2` (`2,169 → 133.0 ms` 1-card, **`68.8 ms` 2-card**).
3. **QSA Turbo (`PFL_QSA_TURBO=1 PFL_QSA_IDX_SP=1 PFL_QSA_SDPA_GRID=8,8 QCM=384`):** 110-core fused QKV+RoPE+KV slab (`8.25×`), 64-core `mean4` (`51.7×`), 4-way `bfloat4_b` `blk2mask`, `2×3072` 1-wave `8×8` SDPA, and balanced even/odd `3072/card` sharded indexer (`1,066 → 75.8 ms` 1-card, **`48.2 ms` 2-card**).
4. **Heroic MoE (`PFL_MOE_V5=1 PFL_MOE_NATIVE_BF4=1 PFL_MOE_SHFUSE=1 PFL_CROUTE_V6=1 PFL_ROUTE_SH_FUSE=1`):**
   - **550-thread on-card `croute_q4_v6`** (`BRISC+NCRISC+TRISC0/1/2` × 110 cores, `NG=64`, bit-exact `7.40 ms` × 40L, zero host syncs!)
   - Fused `sh_f|router` matmul + fused `sh_o * sigmoid(sh_g)` inside `moecomb_v5_shf`
   - Zero-pack direct-gather `pfg_gu` + direct-RM `pfg_dn` + zero-decode 8-DEST native `bf4_bf4` (2.25 s on-device IEEE-754 RNE `bs2bf_dm.cpp`, `DROP_BS=0` keeps both `BsPool` decode and native `bf4_bf4` prefill co-resident on 2 cards!)
   - `PFL_MM_BW32=1` (`in0_block_w=32`, `-4.1 ms` mathematically identical!) + `PFL_GU_NAT_PG=8,8,4,10,28`.
5. **4-Link `bf8_b` CCL + SP-HC from L0 (`Cards 0 + 3`, 2 cables / 4 eth links):**
   - Hardware topology verified via `/opt/ep0/topo4.py`: **Cards 0 (`4127`) & 3 (`808d`)** have the 2 QSFP-DD cables (4 eth links, chans 8–11).
   - Direct `bf8_b` `AG` (`0.134 ms/call`, `10.7 ms` × 80) + `RS` (`0.199 ms/call`, `15.9 ms` × 80) = **`26.6 ms` total CCL across all 80 sites** (`4.12×` faster than 2-link `AR`).
   - Sharded `PFL_EMB_FUSE=1` + sharded `PFL_PLE_U8=1` + `PFL_PLE_DEFER_L0=1` + zero-GIL C `ple_ngram_fetch_u8` (`ple_get = 0.0 ms` hidden!).

---

## 3. Reproducible Server Artifacts & Clean State

- **Server worktrees (all clean, local only, never pushed):**
  - `/opt/qwen4/dec_merge` (`q4/dec-merge @ f73fdb6`) — Plain 1-token decode (`115.26 tok/s`, GSM-60 `60/60`)
  - `/opt/qwen4/df2_merge` (`q4/df2-merge @ b75a26c`) — 1-Card DFlash2 (`241.5 agg / 248.1 med / 363.45 peak`, GSM-60 `59/60`)
  - `/opt/qwen4/p4_merge_v2` (`q4/p4-merge-v2 @ 28888a1`) — 1-Card 8k Prefill (`12,945 tok/s` zero-reload `bsfp4` / `14,716 tok/s` native `bf4_bf4`, both GSM-10 `10/10`)
  - `/opt/qwen4/p4_tp2` (`q4/p4-tp2 @ 0e153c0`) — 2-Card 8k Prefill (`25,136 med / 25,156 peak tok/s` on `Cards 0 + 3`, GSM-10 `10/10`)
- **Launchers:** `/opt/qwen4/runs/p4_tp2/launch_cert_25k.sh`, `/opt/qwen4/runs/p4_merge_v2/{launch_gate_a.sh,launch_gate_b2.sh}`, `/opt/qwen4/runs/df2_merge/run_gsm60_v6_quiet.sh`.
- **Server hygiene:** All 4 Blackhole cards healthy, smoke-verified (`SMOKE_OK`), & idle, all locks & `quiet.flag` cleared, `/` **69%**, `/mnt/nvme` **83%** (`~338 GB` free), all 9 always-on podman services untouched, zero git pushes.

---

## 4. Phase 1–3 Multi-Card, Single-Copy `bf4_bf8`, Paged-KV & Batched DFlash2 Results

### A. Complete Multi-Card Single-Stream & Batched Live Results Table

| Workload | Cards / Topology | Branch @ Commit | Throughput (tok/s) | Latency (`ms/step` or `ms`) | Accuracy / Gate | DRAM / Card | Evidence JSON (`blackhole-host`) |
|---|---|---|---|---:|---|---:|---|
| **Unified 1c & 2c Defaults** | 1c & 2c (`0+3`) | `q4/unified @ eebf7f2` | Zero-flag `Q4_PRESET=auto`: `12,920` (1c pf), `25,134` (2c pf), `18.44 ms` ver (1c DF2), bit-exact plain dec | — | **All 4 zero-flag gates PASS** (`10/10` GSM-10) | Co-res | `/opt/qwen4/runs/unified/{run_1card.sh,run_2card.sh}` |
| **2-Card DFlash2 (`bsfp4`, 2-cable)** | `0 + 3` (4-ch) | `q4/df2-tp2 @ 04954c9` | **`285.3` agg / `286.3` med / `348.5` peak** *(busy; clean `18.29 ms` ≈ `~315` agg)* | `19.25 ms` (`18.29` clean; `ver=14.62`, `CCL=1.037`) | **GSM-10 `10/10`**, `AL=5.770` | `10.88 GB` | `df2_tp2_2cable_gsm10_bf4.json` |
| **2-Card DFlash2 (`bsfp4`, 1-cable)** | `1 + 2` (2-ch) | `q4/df2-tp2 @ 04954c9` | **`287.8` agg / `293.7` med / `375.4` peak** *(busy; clean `18.19 ms` ≈ `~315` agg)* | `18.99 ms` (`18.19` clean; `ver=14.78`, `CCL=1.070`) | **GSM-10 `10/10`**, `AL=5.770` (token-identical to `0+3`) | `10.88 GB` | `df2_tp2_1cable_gsm10_bf4.json` |
| **2-Card Single-Copy `bf4_bf8` DFlash2 (`Q4_SH9=0`)** | `1 + 2` (1-cable) | `q4/df2-bf4bf8 @ 740e3c8` / `d37b4e4` | Unfused SH: `252.0` agg / `294.3` peak (`med_AL=5.636`, `10/10`)<br>`SharedFusedBF8`: **`304.8` peak** (`ver=15.65` min, **`-1.32 ms`**; `HiFi4` default in `d37b4e4`) | `21.30` → `19.46 ms` clean (`16–20 s` universal cache load!) | `10/10` (`sh0`), `HiFi4` `PCC_vs_TPShared = 0.999991` | **`13.38 GB`** (`~18.6 GB` free KV, zero `BsPool`) | `df2_tp2_1cable_bf4bf8_sh0_gsm10.json`, `df2_tp2_1cable_bf4bf8_sh0_fused_gsm10.json` |
| **4-Card 8k Prefill (`bf4_bf8 SRC=hf`, Quiet)** | `0,1,2,3` Linear `L=2` | `q4/p4-tp4 @ e56638a` | **`29,256` med / `29,274` peak** (`24.59×`) | `279.8 ms` (`86.2 ms` 1-cable hop CCL) | `PCC=0.847` (`top1` exact; `C=4096` `top4` exact), GSM-10 `9/10` | `26.96 GB` co-res (`~8.1 GB` single-copy) | `counted_pf_tp4_8k_bf4bf8.json` |
| **4-Card 8k Prefill (`bf4_bf4`, Quiet Peak)** | `0,1,2,3` Linear `L=2` | `q4/p4-tp4 @ e56638a` | **`29,689` med / `29,714` peak** (`24.96×`) | `275.7 ms` | `PCC=0.831` (`top1` exact) | `25.63 GB` co-res (`~6.6 GB` single-copy) | `counted_pf_tp4_8k_bf4bf4.json` |
| **4-Card DFlash2 (`bsfp4` EP4, Quiet)** | `0,1,2,3` Ring `L=2` | `q4/df2-tp4 @ 7257414` | **`302.7` agg / `308.0` med / `382.0` PEAK** | `17.77 ms` mean (**`16.64 ms` steady, `ver=13.09 ms`**) | **GSM-10 `10/10`**, `AL=5.693` | **`6.97 GB`** | `counted_df2_tp4_gsm10_bf4.json` |
| **LIVE 1-Card `B=4` Batched DFlash2 + Shared FP8 Paged-KV** | 1 (Card 0) | `q4/paged-batch @ a50af82` | **`328.0` steady** (`82.0/user`), **Batch 0 `356.8` (`89.2/user`)** | `63.29 ms` (`dft=6.69, ver=56.32, com=0.07`) | **GSM-12 `12/12` (`100%`)**, `AL=5.189`, **`0` leaked blocks** | `28.32 GB` model (`bf4_bf8` single-copy) | `live_b4_paged_df2_card0_gsm12.json` |
| **LIVE 2-Card `B=4` Batched DFlash2 + Shared FP8 Paged-KV (Quiet)** | `0 + 3` (2-cable) | `q4/paged-batch-tp2 @ 5194287` | **`540.2` steady** (`135.1/user`), **Batch 2 `582.5` (`145.6/user`)** → **`1,080–1,165 tok/s` across `2×2c DP` (8 users)** | **`36.16 ms`** (`dft=7.30, ver=28.39, com=0.22`; `24.7 s` cache load) | **GSM-12 `11/12`**, `AL=5.490` (B2 `5.859`), **`0` leaked blocks** | **`13.87 GiB`** (**`17.63 GiB/card` free = `6.97M` FP8 KV tokens on `2×2c DP`!**) | `live_b4_paged_df2_tp2_gsm12.json` |

---

### B. Single-Copy `bf4_bf8`, Universal Cache & `B=4 → B=64` Serving Limit Breakthroughs
1. **`ExpertMMV_BF4BF8` (`q4/p4-emmv-bf4bf8 @ 164dda3`, `q4/df2-bf4bf8 @ d37b4e4`):**
   - Single-copy native `bf4_bf8 SRC=hf` (`PCC_FP32 = 0.9903–0.9925` > `bsfp4` `0.9887`), zero `BsPool` duplication, reusing `PfgMoE`'s exact weight buffers.
   - **Blackhole DRAM discovery (`2.02×`):** 64-core `spread10` across all 10 rows + West/East edges on `NOC_0` hits **`441.9 GB/s`** (89.1% peak) vs `218.9 GB/s` on `8×8 NOC_1`.
   - `M=8 U=21`: `143.9 µs` (`EP1`) / `81.7 µs` (`EP2`, `3.27 ms` × 40L) / `52.6 µs` (`EP4`, `2.10 ms` × 40L). `M=32 U=130` (`B=4`): `30.9 ms` (`EP1`) / `14.7–16.0 ms` (`EP2`) / `8.48 ms` (`EP4`).
   - **Universal `22 GiB` canonical raw cache** (`/mnt/nvme/qwen4-cache/bf4bf8_uni_bf4_bf8`) serves `EP=1 / 2 / 4` bit-exact (`maxdiff=0`), slashing cold load **`633 s → 16–31 s` (`20–40×` faster)**.
   - **1-program 68-core `SharedFusedBF8` (`HiFi4` default):** `3.50×` faster on `ND=2` (`49.2 → 14.0 µs/L`, `-1.40 ms/step`, `PCC_vs_TPShared = 0.999991`).
2. **`GDNChain6BatchTurbo` (`q4/gdn-batch-turbo @ 84cb51d`):**
   - **1-shot rank-`K` fused lazy-commit (`commit = 0.00 ms`):** Replaces `8 × 1 MB` rollback snapshots (`8.64 GB` DRAM @ `B=32`) + `12.14 ms` copy with an `8.2 KB/head` delta cache applied in one 4×4 tile matmul at the start of the next step (**`4.1×` smaller state DRAM**, making `B=64` fit on 1 card!).
   - **110-core 1-program loop:** Cuts 30-layer GDN+commit on `ND=1`: `7.34 → 4.57 ms` (`B=4`), `58.72 → 19.53 ms` (`B=32`, **`3.01×`**), `117.4 → 35.63 ms` (`B=64`, **`3.30×`**); on `ND=2` (live-measured on real 35B weights in `5194287`): **`2.46 ms` (`B=4`) → `6.27 ms` (`B=16`) → `9.69 ms` (`B=32`) → `19.42 ms` (`B=64`)**.
3. **Live Real-Weight `PfgMoE (bf4_bf8 HiFi2)` & High-Batch Serving Ceiling (`AL ≈ 5.5–5.75`):**
   - Live 2-card 40L `PfgMoE`: `34.25 ms` (`B=8`) → `34.78 ms` (`B=16`) → **`37.97 ms` (`B=32`)** → `40.31 ms` (`B=64`, completely flat!).
   - **True 4-Card Blackhole Box Serving Frontier (zero vLLM, pure `ttnn`):**
     - **`2× 2-Card DP` (recommended dev-team topology, `~6.97M` on-card FP8 KV, `~50k tok/s` combined prefill, zero cable imbalance between `0+3` and `1+2`):**
       * `B=4`/pair (`8` streams, **LIVE certified**): **`1,080–1,165 tok/s`** @ **`135–146 tok/s/user`**
       * `B=16`/pair (`32` streams, live-component): **`~1,630–1,970 tok/s`** @ **`51–62 tok/s/user`**
       * `B=32`/pair (`64` streams, live-component): **`~2,730–3,729 tok/s`** @ **`43–58 tok/s/user`**
       * `B=64`/pair (`128` streams, `GDNChain6BatchTurbo` ceiling): **`~5,754 tok/s`** (`pos=512`, `~5,200` @ `2k`) @ **`45 tok/s/user`** (`14.5 GB/card`)
     - **`4× 1-Card DP` (absolute throughput ceiling):** `B=32`/card (`128` streams) **`~5,051 tok/s`** @ `39.5/user`; **`B=64`/card (`256` streams) `~7,834 tok/s`** (`7,016` @ `2k`) @ `30.6/user` (`26.5 GB/card`).
     - **`1× 4-Card TP4` (lowest single-user latency, `3.79M` KV due to pair-replicated `NKV=2`):** `B=1` **`382 tok/s` peak** (LIVE); `B=32` **`~2,421 tok/s`** @ **`75.7 tok/s/user`**.

---

### C. Host-RAM L2 Paged-KV Offload & `2× 2-Card` Prefix/Load-Aware Router (`q4/serve-router @ 4957200`)
- **PCIe Hardware Discovery (`lspci` on `blackhole-host`):** Card 0 = Gen3 x16, Card 1 = Gen3 x2, Card 2 = Gen3 x1, Card 3 = Gen3 x1 (`0.83 GB/s` `mlock`-pinned H2D/D2H on Card 3, bit-exact `torch.equal` roundtrip verified!).
- **Even on worst-case Gen3 x1 (`0.83 GB/s`), L2 Host-RAM restore is `4.25×–5.96×` faster than recomputing `25.1k tok/s` 2-card prefill:** `8k: 76.7 vs 326 ms` (`4.25×`), `32k: 238 vs 1,304 ms` (`5.47×`), `128k: 885 vs 5,215 ms` (`5.89×`), `256k: 1.75 vs 10.43 s` (`5.96×`). (On a Gen4/Gen5 x8–x16 server motherboard, restore drops another ~10–30×.)
- **Hardware-Parameterized Dev-Team Serving Simulation (`32 GB` Host L2, `0.83 GB/s` PCIe, `PrefixLoadRouter2x2` vs Round-Robin):**
  - `PrefixLoadRouter2x2` cuts p95 TTFT by **`1.9×–2.4×`** vs Round-Robin (`125 vs 300 ms` @ 60 devs; `230 vs 438 ms` @ 150 devs) with `94.3–94.9%` prefix hit rate.
  - Under L1-overflow long-context pressure (150 devs, 32k unique), `32 GB` Host RAM L2 cuts p50 TTFT by **`2.91×`** (`160 vs 465 ms`) and boosts user speed **`2.06×` median / `4.78×` p10** (`114.9 / 49.7` vs `55.7 / 10.4 tok/s`).
  - **Episode-ready dev-team headcount on this 1,800 W 4-card box (`2× 2-card DP`):**
    * **~30 hardcore autonomous agentic devs** @ **`~140–270 tok/s/user`** (`~114 ms` p95 TTFT)
    * **~100–150 software engineers** @ **`~141–169 tok/s/user`** (`185–230 ms` p95 TTFT)
    * **~220 concurrent agentic devs (SLA ceiling: `p95 TTFT ≤ 2.0 s`, `p50 ≥ 50 tok/s/user`)** @ **`84.4 tok/s/user`** (`2,065 tok/s` agg, `1.86 s` p95 TTFT).

---

### D. All Phase 1–3 Server Worktrees (Clean, Local Only, Never Pushed)
- `/opt/qwen4/unified` (`q4/unified @ eebf7f2`) — Zero-flag 1c & 2c default presets
- `/opt/qwen4/df2_tp2` (`q4/df2-tp2 @ 04954c9`) — 2-Card DFlash2 (`0+3` 2-cable & `1+2` 1-cable)
- `/opt/qwen4/df2_bf4bf8` (`q4/df2-bf4bf8 @ d37b4e4`) — Single-copy `bf4_bf8` + universal `22 GiB` cache + `SharedFusedBF8(HiFi4)`
- `/opt/qwen4/p4_tp4` (`q4/p4-tp4 @ e56638a`) — 4-Card 8k Prefill (`29.3k–29.7k tok/s`)
- `/opt/qwen4/df2_tp4` (`q4/df2-tp4 @ 7257414`) — 4-Card Single-Stream DFlash2 (`382 tok/s` peak, `6.97 GB/card`)
- `/opt/qwen4/paged_batch` (`q4/paged-batch @ a50af82`) — Live 1-Card `B=4` Batched DFlash2 + Shared FP8 Paged-KV (`12/12`, `328–357 tok/s`)
- `/opt/qwen4/gdn_batch_turbo` (`q4/gdn-batch-turbo @ 84cb51d`) — 110c Parallel `GDNChain6BatchTurbo` (`3.01×–3.30×`, `commit = 0.00 ms`, `B=4..64` ceiling)
- `/opt/qwen4/paged_batch_tp2` (`q4/paged-batch-tp2 @ 5194287`) — **Live 2-Card `B=4` Batched DFlash2 + Shared FP8 Paged-KV + `GDNChain6BatchTurbo` + `SharedFusedBF8(HiFi4)` + `DevPLE_B4` (`540–582 tok/s` live/pair = `1,080–1,165 tok/s` on `2×2c DP`, `6.97M` resident FP8 KV tokens)**
- `/opt/qwen4/serve_router` (`q4/serve-router @ 4957200`) — Host-RAM L2 Paged-KV + GDN Swap Pool & `2×2` Prefix/Load-Aware Router + Hardware PCIe Swap Bench & Dev-Team Simulator
- `/opt/qwen4/ctx_ladder_tp2` (`q4/ctx-ladder-tp2 @ bb69d9d`) — Baseline Quiet-Host 2-Card `8k → 1M` Ladder (`2,876 tok/s` 1M prefill, `28.6` plain / `17.3` DFlash2 at 1M, `7/7` NIAH)
- `/opt/qwen4/longctx_kv_gather` (`q4/longctx-kv-gather @ ae8ab53`) — Compact 1M `blk4_bf8` KV store (`5.35 GiB/card`) + Dual-NOC zero-unpack gather-SDPA (`0.44 ms` M=1 / `1.35 ms` R=8 FLAT `8k → 1M`)
- `/opt/qwen4/longctx_idx_turbo` (`q4/longctx-idx-turbo @ 13fb121`) — Compact 1M `bf8` `k_idx` (`340 MiB`) + 1-pass 110c RISC-V Top-512 (`2.33 ms` M=1 / `4.56 ms` R=8 at 1M, `19.7×`) + SP2 `bf8` prefill indexer (`467.8 ms` at 1M, `0 MB` score DRAM scratch)
- `/opt/qwen4/longctx_prefill_qsa` (`q4/longctx-prefill-qsa @ 04a760f`) — 110-core Tile-Coalesced `blk4_bf8` Sparse Online FlashAttention (`40.9–42.7 ms` × 10L FLAT `16k → 1M`, `65.6×` faster)
- `/opt/qwen4/ctx_ladder_fast` (`q4/ctx-ladder-fast @ 82e65bc`) — **FINAL Official Quiet-Host 2-Card `8k → 1M (1,048,576)` Turbo Ladder (`9,254 tok/s` 1M cum prefill in `113.3 s`, `55.6 tok/s` plain / `106–230 tok/s` DFlash2 at `24.9–28.8 ms/step`, `23.25 GiB/card`, `8/8` verbatim NIAH!)**

---

## 5. Official Quiet-Host 2-Card (`Cards 0 + 3`) `8k → 1M (1,048,576)` Single-Stream Turbo Ladder

- **Final Turbo Branch / Commit:** `/opt/qwen4/ctx_ladder_fast` (`q4/ctx-ladder-fast @ 82e65bc`, opt-in `Q4_LONG_BF8=1 Q4_DF2_SEED_PREFILL_TAPS=1`, local only, never pushed)
- **Official Quiet-Host JSONs:** Baseline `counted_ctx_ladder_tp2_8k_to_1m.json` (`bb69d9d`) → **Turbo `counted_ctx_ladder_tp2_fast_8k_to_1m.json` (`82e65bc`)**
- **Setup:** `Cards 0 + 3` (2-cable, 4 links), single-copy `bf4_bf8` MoE + `SharedFusedBF8(HiFi4)` + unified zero-copy `blk4_bf8` 1M KV (`5.36 GiB/card`) + `bf8` 1M `k_idx` (`0.34 GiB/card`) + warm tail-384 prefill tap seeding (`DF2_MAXC=768`) — **`23.25 GiB/card` flat at 1M (`-5.45 GiB/card` freed vs `28.70 GiB` BF16!)**.
- **Needle-in-a-Haystack Verification:** `"739418"` planted at token ~500; **100% (`8/8`) verbatim recall** at `8k, 16k, 32k, 64k, 128k, 256k, 512k, and 1,048,576 (1M)` tokens!

| Depth | Cum Prefill (`bb69d9d` → **`82e65bc`**) | Marg 8k Prefill (`bb69d9d` → **`82e65bc`**) | Plain `M=1` (`bb69d9d` → **`82e65bc`**) | DFlash2 Verify (`bb69d9d` → **`82e65bc`**) | DFlash2 `tok/s` (`bb69d9d` → **`82e65bc`**) | DRAM/card (`bb69d9d` → **`82e65bc`**) | NIAH (`739418`) |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| **8k** | `23,373` → **`23,463 tok/s`** (`0.35 s`) | `23,373` → **`23,463 tok/s`** (`349 ms`) | `41.5` → **`60.1 tok/s`** (`16.64 ms`) | `49.4` → **`21.63 ms`** (`2.28×`) | `57.6` → **`229.9 tok/s`** (`AL=5.72`, `24.88 ms/step`, **`3.99×`**) | `28.61` → **`23.24 GiB`** | **PASS** |
| **16k** | `6,540` → **`19,970 tok/s`** (`0.82 s`, **`3.05×`**) | `3,802` → **`17,383 tok/s`** (`471 ms`, **`4.57×`**) | `40.7` → **`58.1 tok/s`** (`17.20 ms`) | `50.0` → **`22.47 ms`** (`2.23×`) | `52.8` → **`209.0 tok/s`** (`AL=5.38`, `25.72 ms/step`, **`3.96×`**) | `28.63` → **`23.25 GiB`** | **PASS** |
| **32k** | `4,768` → **`17,430 tok/s`** (`1.88 s`, **`3.66×`**) | `3,843` → **`15,063 tok/s`** (`544 ms`, **`3.92×`**) | `40.1` → **`58.0 tok/s`** (`17.25 ms`) | `50.8` → **`22.72 ms`** (`2.24×`) | `50.3` → **`110.9 tok/s`** (`AL=2.91` prose, `26.22 ms/step`) | `28.64` → **`23.25 GiB`** | **PASS** |
| **64k** | `4,187` → **`15,479 tok/s`** (`4.23 s`, **`3.70×`**) | `3,522` → **`13,425 tok/s`** (`610 ms`, **`3.81×`**) | `39.9` → **`57.8 tok/s`** (`17.30 ms`) | `52.1` → **`23.00 ms`** (`2.27×`) | `49.9` → **`187.3 tok/s`** (`AL=4.94`, `26.36 ms/step`, **`3.75×`**) | `28.64` → **`23.25 GiB`** | **PASS** |
| **128k** | `3,795` → **`14,016 tok/s`** (`9.35 s`, **`3.69×`**) | `3,343` → **`12,070 tok/s`** (`679 ms`, **`3.61×`**) | `38.7` → **`58.2 tok/s`** (`17.19 ms`) | `55.2` → **`23.15 ms`** (`2.38×`) | `42.3` → **`167.2 tok/s`** (`AL=4.44`, `26.54 ms/step`, **`3.95×`**) | `28.65` → **`23.25 GiB`** | **PASS** |
| **256k** | `3,489` → **`12,500 tok/s`** (`20.97 s`, **`3.58×`**) | `3,157` → **`10,807 tok/s`** (`758 ms`, **`3.42×`**) | `36.6` → **`57.9 tok/s`** (`17.28 ms`) | `63.3` → **`23.50 ms`** (`2.69×`) | `37.9` → **`198.9 tok/s`** (`AL=5.34`, `26.86 ms/step`, **`5.25×`**) | `28.66` → **`23.25 GiB`** | **PASS** |
| **512k** | `3,190` → **`10,902 tok/s`** (`48.09 s`, **`3.42×`**) | `2,869` → **`8,928 tok/s`** (`918 ms`, **`3.11×`**) | `33.4` → **`56.8 tok/s`** (`17.61 ms`) | `85.4` → **`24.44 ms`** (`3.49×`) | `29.0` → **`162.6 tok/s`** (`AL=4.53`, `27.87 ms/step`, **`5.61×`**) | `28.67` → **`23.25 GiB`** | **PASS** |
| **1M (`1,048,576`)** | `2,876` → **`9,254 tok/s`** (`113.3 s`, **`3.22×`**) | `2,600` → **`7,252 tok/s`** (`1,130 ms`, **`2.79×`**) | `28.6` → **`55.6 tok/s`** (`17.98 ms`, **`1.95×`**) | `127.8` → **`25.50 ms`** (**`5.01×`**) | `17.3` → **`106.2 tok/s`** (`AL=3.06` docstring; **`28.84 ms/step` = `4.6×` faster step**, `~165–185 tok/s` @ code `AL=4.8–5.3`!) | `28.70` → **`23.25 GiB`** (`-5.45 GiB`) | **PASS (8/8)** |

- **Key long-context architectural breakthroughs:**
  1. **Flat decode step time across `128×` deeper context:** Plain `M=1` moves only **`+1.34 ms/tok`** (`16.64 → 17.98 ms`, **`60.1 → 55.6 tok/s`** at 1M!), and DFlash2 `M=8` step time moves only **`+3.96 ms/step`** (`24.88 → 28.84 ms/step`, **`5.01×` faster verify at 1M**: `127.8 → 25.50 ms`!).
  2. **1M prefill in `113.3 s` (`9,254 tok/s` cumulative, `256k` in `20.97 s` @ `12,500 tok/s`!):** Driven by zero-copy `blk4_bf8` Tile-Coalesced Sparse FlashAttention (`40.9–42.7 ms` × 10L FLAT up to 1M) + SP2 `bf8` hardware-SFPU-bitmask indexer (`0 MB` score DRAM scratch, `467.8 ms` at 1M) + zero-touch `qsa_idx_ring_pack_dm` & `LongStepViews` + fixing uninitialized DRAM `exp=0xFF` tail `NaN`s.

---

## 6. Reference NVIDIA RTX PRO 6000 Blackwell (96 GB) NVFP4 Baseline (2026-12-10)

Measured directly on a rented Google Colab **G4** instance (**1× NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB GDDR7, 600 W TDP**, Driver `580.82.07`, CUDA `13.0`, SM120) running **SGLang Qwen4 PR #55182** (`a790f5cd`) with the official RTX PRO 6000 NVFP4 recipe (`--tp 1 --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16 --no-ple-offload-embedding --mem-fraction-static 0.85 --chunked-prefill-size 8192 --context-length 65536`).

- **Target checkpoint:** `RadixArk/Qwen4-35B-A3B-NVFP4` (ModelOpt experts NVFP4 W4A4 + FP8 PLE resident on GPU, `42.41 GB` weights, `fp4_e4m3_block16` KV cache in plain mode)
- **DFlash2 draft checkpoint:** `RadixArk/Qwen4-35B-A3B-Dflash2` (`1.26 GB`, `--speculative-algorithm DFLASH --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification`)
- **Evidence JSONs (local repo):**
  - Plain NVFP4: `research/qwen4-notes/qwen4_rtxpro6000_nvfp4_bench_2026-12-10.json`
  - DFlash2 NVFP4 + GSM-12: `research/qwen4-notes/qwen4_rtxpro6000_nvfp4_dflash2_bench_2026-12-10.json`

### A. Prefill Sweep (unique prompts per rep, prefix cache defeated)
| Target Len | Plain NVFP4 (actual tok) | **Plain Prefill Med / Peak** | DFlash2 NVFP4 (actual tok) | **DFlash2 Prefill Med / Peak** |
|---:|---:|---:|---:|---:|
| 1k | 937 | `17,703.7` / `17,898.2 tok/s` (`53.0 ms`) | — | — |
| 2k | 1,859 | `22,481.7` / `22,606.9 tok/s` (`82.7 ms`) | — | — |
| 4k | 3,717 | **`26,518.8`** / `26,586.0 tok/s` (`140.1 ms`) | 4,667 | `24,897.4` / `25,121.7 tok/s` (`187.4 ms`) |
| **8k** | **7,434** | **`25,903.1`** / **`26,377.3 tok/s`** (`286.8 ms`) | **9,397** | **`25,252.5`** / `25,314.2 tok/s` (`372.0 ms`) |
| 16k | 14,878 | `25,436.8` / `25,460.3 tok/s` (`585.6 ms`) | 18,930 | `25,600.5` / `25,609.3 tok/s` (`739.4 ms`) |
| 32k | 29,920 | `25,428.2` / `25,430.5 tok/s` (`1,178.1 ms`) | — | — |

### B. Single-User Decode (`B=1`) & GSM-12 Quality Gate (exact first 12 of `gsm8k60.jsonl`, greedy, thinking off)
| Mode | Workload | Accuracy | **Decode Throughput (`tok/s`)** | Latency / Notes |
|---|---|---|---:|---|
| **Plain NVFP4** | `B=1` short (~256 in, 256 out) | 3/3 math sanity | **`200.60` med / `200.95` peak** | `4.99 ms/tok`, TTFT `33.4 ms` |
| **Plain NVFP4** | `B=1` 8k ctx (~7,434 in, 256 out) | — | **`198.29` med / `200.04` peak** | `5.04 ms/tok`, TTFT `288.9 ms` |
| **DFlash2 NVFP4** | **GSM-12 `B=1`** (greedy, thinking off) | **`12/12` (`100%`)** | **`563.61` agg / `605.78` med / `734.31` PEAK** | `AL ≈ 4.4–5.9` on GSM-12 (`2.8×–3.0×` vs plain) |
| **DFlash2 NVFP4** | **GSM-12 `B=4` / `B=8` / `B=12`** | **`4/4`, `8/8`, `12/12`** | `B=8`: **`1,532.5` agg E2E (`302.7`/user)**<br>`B=12`: **`1,412.4` agg E2E (`232.1`/user)** | `B=4`: `292.9`/user med (`287.7` E2E, length-imbalanced) |

### C. Parallel Decode Sweep (`max_tokens=256`, unique realistic prompts)
| Config | Concurrency | Prompt | **Plain NVFP4 Agg (`user med` / `p10`)** | **DFlash2 NVFP4 Agg (`user med` / `p10`)** | Plain vs DFlash2 TTFT p50 |
|---|---:|---:|---:|---:|---:|
| `B2_512` | 2 | ~512 | `287.1` (`143.3` / `137.3`) | **`400.5`** (`258.4` / `200.6`) | `151.5` vs `165.7 ms` |
| `B4_512` | 4 | ~512 | `571.9` (`142.5` / `142.3`) | **`699.3`** (`204.8` / `174.2`) | `197.1` vs `85.3 ms` |
| `B8_512` | 8 | ~512 | `1,022.4` (`127.3` / `127.2`) | **`1,088.5`** (`196.4` / `135.6`) | `161.9` vs `145.0 ms` |
| `B16_512` | 16 | ~512 | `1,654.3` (`103.0` / `97.2`) | **`1,691.4`** (`128.9` / `105.3`) | `438.5` vs `479.8 ms` |
| `B32_512` | 32 | ~512 | **`2,646.7`** (`82.5` / `82.5`) | `2,301.0` (`99.6` / `76.7`) | `559.8` vs `419.8 ms` |
| `B64_512` | 64 | ~512 | **`3,762.8`** (`58.6` / `55.3`) | `2,433.0`* (`76.1` / `50.8`) | `844.0` vs `643.6 ms` (p95 `4,194 ms`*) |
| `B8_4096` | 8 | ~4k | `942.3` (`117.4` / `91.7`) | **`1,001.2`** (`130.5` / `103.7`) | `1,033.2` vs `1,264.5 ms` |
| `B16_4096` | 16 | ~4k | **`1,302.5`** (`81.1` / `58.4`) | `1,230.5` (`83.3` / `60.2`) | `1,647.4` vs `2,029.2 ms` |

*\*In speculative mode, SGLang auto-caps `--max-running-requests` to `48`, so `B=64` queued 16 requests; free-form coding/architecture prompts averaged `AL ≈ 2.8–3.5` (vs `4.4–5.9` on GSM-12), and plain decode overtakes DFlash2 in aggregate throughput above `B=16`.*




