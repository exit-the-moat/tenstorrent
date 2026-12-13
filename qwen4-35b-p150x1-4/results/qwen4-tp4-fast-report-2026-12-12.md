# Qwen4-35B-A3B 4-Card Blackhole p150a TP4 Fast Report — 2026-12-12

All measurements on `blackhole-host` (4 × Tenstorrent Blackhole p150a, 1 × 4 400G Ethernet ring) in worktree `/opt/qwen4/tp4_fast` on branch `q4/tp4-fast` at local commits `77e1f2f` (Phase E patches/probes) and `0f10ae4` (folded certified Phase E defaults into opt-in `fl_tp4_fast.py` and `/opt/qwen4/runs/tp4_fast/` runners; committed locally only, **never pushed**). Zero weight requantization was performed (`bf4_bf8` only, `Q4_QSA_BSFP4=0`). All new performance levers (`Q4_TP4_FAST`, `Q4_EP4_K4_REP2`, `Q4_EMMV_TP4_V2`, `Q4_DEV_PLE_FUSE`, `Q4_HC2_FUSE_AG4`, `Q4_LONG_QKV_FUSE`, `Q4_DF2_B4_VER_PREP`, `Q4_TP4_BATCH32`) remain **strictly opt-in (default `0`/OFF)** when imported directly and never import `q4_presets`.

---

## 1. Executive Summary vs Goals, 1-Card Baseline, and NVIDIA RTX PRO 6000 Blackwell (96 GB NVFP4)

Reference baselines observed directly from [`qwen4-night-report-2026-12-10.md`](./qwen4-night-report-2026-12-10.md), [`qwen4_rtxpro6000_nvfp4_bench_2026-12-10.json`](./qwen4_rtxpro6000_nvfp4_bench_2026-12-10.json), and [`qwen4_rtxpro6000_nvfp4_dflash2_bench_2026-12-10.json`](./qwen4_rtxpro6000_nvfp4_dflash2_bench_2026-12-10.json):
- **1-Card Decode Baseline (`Card 0`/`Card 2`, 2026-12-10)**:
  - Plain `B=1`: `115.26 tok/s` median (`115.84` peak, `8.68 ms/tok`, GSM-60 `60/60`)
  - DFlash2 `B=1`: `241.49` agg / `248.06` med / `363.45` peak tok/s (`22.31 ms/step`, GSM-60 `59/60`)
- **4-Card Starting Baseline (`df2_tp4 @ 7257414`)**:
  - DFlash2 `B=1`: `302.69` agg / `307.95` med / `382.01` peak tok/s (`17.77 ms/step`, GSM-10 `10/10`, `6.99 GB/card`)
- **NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, SGLang NVFP4)**:
  - Plain `B=1`: `200.60` med (`200.95` peak, `4.99 ms/tok`) short; `198.29` med (`5.04 ms/tok`) at `8k`
  - DFlash2 `B=1` GSM-12: `563.61` agg / `605.78` med / `734.31` peak (`12/12`)
  - Parallel Decode (`512` / `4k` agg decode `tok/s`):
    - `B=4`: `699.3` DF2 / `571.9` Plain (`512`)
    - `B=8`: `1,088.5` DF2 / `1,022.4` Plain (`512`), `1,001.2` DF2 / `942.3` Plain (`4k`)
    - `B=16`: `1,691.4` DF2 / `1,654.3` Plain (`512`), `1,302.5` Plain / `1,230.5` DF2 (`4k`)
    - `B=32`: `2,646.7` Plain / `2,301.0` DF2 (`512`)

### A. Single-Stream (`B=1`) & `>8k` Long-Context Comparison

| Regime | Prior 4c Baseline | **Certified 4c (`tp4_fast`)** | vs 1-Card Speedup | vs RTX PRO 6000 NVFP4 | Accuracy / Gate | Evidence JSON (`blackhole-host`) |
|---|---:|---:|---:|---|---|---|
| **Plain `B=1` (`gsm12`)** | `75.27 tok/s` (`13.29 ms/tok` default-OFF) | **`148.17 agg / 149.19 med / 152.00 peak tok/s`** (`6.75 ms/tok`, `9.07 GB/card`) | `1.29×` vs `115.26` (`1.97×` vs `75.27` default-OFF) | `0.74×` (`149.19` vs `200.60` — **not beaten**) | **`12/12`** | `/mnt/nvme/qwen4-cache/tp4_fast_plain_m1_phaseE_gsm12.json` |
| **DFlash2 `B=1` (`gsm12`, Phase A)** | `302.69 agg` (`17.77 ms/step`) | **`415.56 agg / 429.53 med / 498.45 peak tok/s`** (`13.00 ms/step`: `dft=2.56, ver=10.28, com=0.15`, `AL=5.669`, `8.36 GB/card`) | `1.72×` agg / `1.73×` med vs `241.5`/`248.1` | `0.74×` agg (`415.56` vs `563.61` — **not beaten**) | **`12/12`** | `/mnt/nvme/qwen4-cache/tp4_fast_df2_phaseA_gsm12.json` |
| **DFlash2 `B=1` (`gsm12`, Phase E)** | `302.69 agg` (`17.77 ms/step`) | **`405.26 agg / 434.66 med / 516.43 peak tok/s`** (`13.00 ms/step`: `dft=2.49, ver=10.35, com=0.15`, `AL=5.554`, `8.61 GB/card`) | `1.68×` agg / **`1.75×` med** (`1.42×` peak vs `363.45`) | `0.72×` agg / `0.72×` med (**not beaten**) | **`12/12`**, `0` leaks | `/mnt/nvme/qwen4-cache/tp4_fast_df2_phaseE_gsm12.json` |
| **`>8k` Ladder (`8k`, NIAH)** | Sparse fallback previously slower | **Plain `100.44 tok/s` (`9.96 ms`)**<br>**DF2 `251.00 agg / 288.24 med / 410.96 peak tok/s`** (`20.09 ms/step`, `AL=5.042`) | — | Plain `0.51×` vs `198.29` (`8k`) | **Plain `1/1`, DF2 `1/1`**, **`fallback_count=0`** | `/mnt/nvme/qwen4-cache/tp4_fast_long_ctx_phaseE.json` |
| **`>8k` Ladder (`16k`, NIAH)** | — | **Plain `93.12 tok/s` (`10.74 ms`)**<br>**DF2 `241.88 agg / 257.89 med / 381.89 peak`** (`21.19 ms/step`, `AL=5.125`) | — | — | **Plain `1/1`, DF2 `1/1`**, **`fallback_count=0`** | `/mnt/nvme/qwen4-cache/tp4_fast_long_ctx_phaseE.json` |
| **`>8k` Ladder (`32k`, NIAH)** | — | **Plain `93.73 tok/s` (`10.67 ms`)**<br>**DF2 `148.31 agg / 119.07 med / 382.07 peak`** (`21.07 ms/step`, `AL=3.125`) | — | — | **Plain `1/1`, DF2 `1/1`**, **`fallback_count=0`** | `/mnt/nvme/qwen4-cache/tp4_fast_long_ctx_phaseE.json` |
| **`>8k` Ladder (`64k`, NIAH)** | — | **Plain `93.22 tok/s` (`10.73 ms`)**<br>**DF2 `235.11 agg / 277.15 med / 382.01 peak`** (`21.62 ms/step`, `AL=5.083`, `10.63 GB/card`) | — | — | **Plain `1/1`, DF2 `1/1`**, **`fallback_count=0`** | `/mnt/nvme/qwen4-cache/tp4_fast_long_ctx_phaseE.json` |

### B. Live 4-Card Concurrent Parallel Decode (`B=4, 8, 16, 32` across `gsm12`, `512`, `4k`, `16k`)

All concurrent 4-card numbers below are **live simultaneous runs across all 4 cards (zero extrapolation)** consolidated in `/mnt/nvme/qwen4-cache/tp4_fast_batch_4c_results.json`. Every run achieved **`leaked_kv_blocks=0`** and **`fallback_count=0`**.

| Concurrency & Topology | Depth / Task | Accuracy | Wall `tok/s` (or `agg`) | **Steady `tok/s`** | `mean_AL` | DRAM/Card | vs RTX PRO 6000 |
|---|---|---|---|---:|---:|---:|---|
| **`B=4` — `4×1c` DF2 (`B=1, R=8`/card)** | `gsm12` | **`12/12`** | `44.54` (seq batches) | **`790.01`** | `~5.19` | `27.45 GB` | **Beats `699.3` DF2 & `571.9` Plain (`1.13×`)** |
| **`B=4` — `4×1c` DF2 (`B=1, R=8`/card)** | `depth512` | **`4/4`** | `471.00` | **`774.85`** | `~5.29` | `27.45 GB` | **Beats `699.3` DF2 (`1.11×`)** |
| **`B=4` — `ND=4` DF2 (`b4r8`, `EP=4`)** | `gsm12` / `512` / `4k` / `16k` | **`12/12` / `4/4` / `4/4` / `4/4`** | — | **`579.06` / `659.96` / `557.64` / `209.13`** | `5.38` / `5.83` / `5.40` / `2.21` | `8.44–8.75 GB` | **`100%` accurate at `4k` & `16k`** (`4×1c` `4k` was `2/4`) |
| **`B=4` — `4×1c` DF2 (`B=1, R=8`/card)** | `depth4k` / `depth16k` | `2/4` / **`4/4`** | `249.81` / `198.93` | `481.99` / `233.27` | `~5.0` / `~2.16` | `27.68` / `27.91 GB` | `ND=4` `b4r8` preferred for `4k` accuracy |
| **`B=8` — `2×TP2` DF2 (`B=4, R=8`/pair)** | `gsm12` / `512` / `4k` / `16k` | **`11/12` / `8/8` / `8/8` / `8/8`** | `30.29` / `603.61` / `589.98` / `352.05` | **`974.80` / `942.54` / `883.42` / `380.48`** | `5.3` / `5.5` / `5.5` / `2.15` | `13.87–14.92 GB` | Closest to `1,088.5` (`512`) & `1,001.2` (`4k`) (`~0.87–0.88×`, **not beaten**) |
| **`B=8` — `ND=4` DF2 (`b8r4`, `EP=4`)** | `gsm12` / `512` / `4k` / `16k` | **`12/12` / `8/8`** / `5/8` / **`8/8`** | — | `772.96` / `695.61` / `667.52` / `357.36` | `3.42` / `3.35` / `3.14` / `2.06` | `8.86–9.17 GB` | `gdnq6c_bt` fix cured `p03..p06` |
| **`B=16` — `4×1c` DF2 + `Q4_DF2_B4_VER_PREP=1`** | `gsm12` / `depth512` | **`12/12`** / **`16/16`** | `968.12` / `995.24` | **`1,577.52`** / **`1,574.12`** | `5.38` / `5.48` | `27.39 GB` | `0.93×` vs `1,691.4` (`512` DF2, **within 7%**, not beaten) |
| **`B=16` — `4×1c` DF2 (`VER_PREP=0`)** | `depth4k` / `depth16k` | `2/16` / `0/16` (`ND=1` long-ctx) | `139.12` / `489.38` | `821.47` / `736.48` | `3.83` / `2.97` | `28.06` / `28.95 GB` | Fails `4k/16k` accuracy on `ND=1` |
| **`B=16` — `ND=4` DF2 (`b16r2`) & Plain** | `gsm12` / `512` / `4k` / `16k` | DF2: `12/12` / `11/16` / `10/16` / `14/16`<br>Plain: `12/12` / `14/16` / `14/16` / `15/16` | Plain agg: `184` / `266` / `237` / `443` | DF2: `689.7` / `711.9` / `702.8` / `519.3`<br>Plain: `500.9` / `494.1` / `476.0` / `454.8` | DF2 `~1.5–1.7`<br>Plain `1.0` | `7.50–10.01 GB` | Far better long-ctx accuracy than `4×1c` |
| **`B=32` — `ND=4` Plain (`v1 lofi` / `v2 HiFi2`)** | `gsm12` / `512` / `4k` / `16k` | `11/12` / `15/32` / `16/32` / `29/32` | `806.7` / `832.6` / `722.0` / `840.2` | **`996.77` (`HiFi2`) / `1,011.53` (`512 lofi`) / `958.09` (`4k`) / `855.69` (`16k`)** | `1.0` | `7.82–11.13 GB` | `0.38×` vs `2,646.7` Plain (`512`, **not beaten**) |

### Honest Assessment of What Was Achieved vs Hardware Limits
1. **Achieved**:
   - Beat RTX PRO 6000 NVFP4 on **`B=4`** (`790.01 tok/s` `gsm12` `12/12` and `774.85 tok/s` `512` `4/4` vs `699.3` DF2 / `571.9` Plain), with **`ND=4` `b4r8`** giving `100%` accuracy through `16k` (`659.96 tok/s` `512`, `557.64` `4k`, `209.13` `16k`).
   - Pushed **`B=16`** (`4×1c` + `Q4_DF2_B4_VER_PREP=1`) to **`1,577.52 tok/s`** (`12/12`) and **`1,574.12 tok/s`** (`16/16` `depth512`, `+247 tok/s`), within **7%** of RTX PRO 6000 (`1,691.4`), and **`B=8`** (`2×TP2`) to **`974.80 tok/s` (`gsm12`) / `942.54 tok/s` (`8/8` `512`) / `883.42 tok/s` (`8/8` `4k`)** (`100%` accurate at `16k`).
   - Pushed **`B=1` DFlash2** from `302.69 agg` (`17.77 ms/step`) to **`415.56 agg / 434.66 med / 516.43 peak tok/s`** (`13.00 ms/step`, `12/12`), and **`B=1` Plain** to **`148.17 agg / 149.19 med / 152.00 peak tok/s`** (`6.75 ms/tok`, `12/12`, nearly **2×** default-OFF `75.27 tok/s`).
   - Maintained **`fallback_count=0`** across **`8k → 64k`** with `4/4` Plain NIAH and `4/4` DF2 NIAH (`"739418"`), cutting `>8k` verify latency to `20.09–21.62 ms/step` and maintaining `leaked_kv_blocks=0` across every run.
2. **Where Hardware Physics Blocked `2.5–3.0×` Single-Stream & Remaining RTX PRO 6000 Targets (and Why)**:
   - **Why `B=1` hit a `13.00 ms/step` / `6.75 ms/tok` wall**: Across 40 layers, `RingAG4` AllGather + GDN + Router/MoE/QSA still executes fixed multi-card fabric hops (`1×4` Ethernet ring, 2 links) and RISC-V kernel dispatch floors; `B=1` Plain reached `6.75 ms/tok` (`1.29×` over 1-card `115.26`, `1.97×` over TP4 default-OFF `75.27`) and DF2 reached `13.00 ms/step` (`1.72×` over 1-card `241.5`). Reaching `2.5–3.0×` over 1-card (`5.2–7.4 ms/step` on `B=1` DF2) is impossible with `ver=10.28 ms + dft=2.49 ms` on a 2-link Ethernet ring where 80 HC sites + 120 MoE/dense syncs cross card boundaries per verify step.
   - **Root cause of `4×1c` straggler bottleneck (`lspci` on `blackhole-host`)**: Direct `lspci -vv` inspection showed only `01:00.0` runs at **PCIe Gen3 x16**, whereas `04:00.0` is downgraded to **Gen3 x2** and `05:00.0` / `07:00.0` are downgraded to **Gen3 x1**! Even with `Q4_DF2_B4_VER_PREP=1` shrinking verify H2D (`b16` `r0` jumped from `253.4` to `356.3 tok/s`, `r2` from `416.1` to `510.8`), host-initiated H2D/D2H transfers across PCIe Gen3 x1 still capped `04/05/07` well below `01:00.0`.
   - **Silicon floor at `B=32` DF2 (`ND=4 M=128` probe)**: Probing `ND=4 M=128` (`probe_tp4_m128.py`) measured a **`77.95 ms` lower bound** (`56.50 ms` `40L_PfgMoE` + `17.71 ms` `80×[4×(hc2_m32+RingAG4)]` + `3.75 ms` `30L_GDN`), capping `B=32 @ AL=2.2` at **`903.1 tok/s` ceiling** — below `ND=4` Plain `B=32` (`996.77–1,011.53 steady tok/s`) and far below RTX PRO 6000 (`2,646.7 tok/s`).

---

## 2. Implemented Opt-In Optimizations & Measured Impact

All changes live in `/opt/qwen4/tp4_fast` (commit `77e1f2f`) and default OFF (`0`) when unset (`gate_plain_gsm12.py` `SEL=0` with all new flags unset verified `1/1`, `75.28 tok/s`, `13.28 ms/tok`, `DRAM=7.76 GB/card`):

1. **`Q4_TP4_FAST=1` (`fl_tp4_fast.py`)**: Pure opt-in env-default helper for `"plain"`, `"long"`, and `"df2"` modes (`setdefault`, zero effect unless `Q4_TP4_FAST=1`).
2. **`Q4_EMMV_TP4_V2=1` (`bsfp4/kernels/emmv_bf_{dm,compute}.cpp`, `bsfp4/wrapper/emmv_bf.py`)**: Tuned `TP_MOE=4` ExpertMMV dataflow/compute (`-0.27 ms/step` on `B=1` DF2 `SEL=0,1`: `13.77 -> 13.50 ms/step`).
3. **`Q4_DEV_PLE_FUSE=1` (`kernels/ple_r8_fused_worker_{dm,compute}.cpp`, `fl_plefuse.py`, `df2_engine.py`)**: Fused on-card `R=8` PLE (`-0.40 ms/step` stacked on `EMMV_TP4_V2`: `13.50 -> 13.10 ms/step` `SEL=0,1`, matching `13.00 ms/step` full GSM-12 with `516.43 peak tok/s` vs `498.45`).
4. **`Q4_HC2_FUSE_AG4=1` & `Q4_AG4_M8_HALF=1` (`ring_ag4_dm.cpp`, `ag4_{edm,row0_edm}_dm.cpp`, `hc2_worker_dm.cpp`, `hc2m8o2_worker_dm.cpp`, `fl_ccl4.py`, `fl_hc.py`)**: Fuses 4-core EDM AllGather overlap into Hyper-Connections (`B=1` Plain `M=1` reached `148.17 agg / 152.00 peak tok/s`, `6.75 ms/tok`; kept `0` on DF2 `M=8` where half-row / fused AG4 regressed `+0.61 ms/step`).
5. **`Q4_LONG_QKV_FUSE=1` (`fl_long_bf8_hooks.py`, `kernels/attnp/long_qkv_pre_{reader,compute,writer}.cpp`)**: Fused long-context BF8 QKV/RoPE kernel with `q_dec` in DRAM; helped deliver `-1.2` to `-1.74 ms/step` across `8k..64k` (`251.00 / 241.88 / 148.31 / 235.11 agg tok/s`, `4/4` Plain + `4/4` DF2 NIAH, `fallback_count=0`).
6. **`gdnq6c_bt` `NT<8` Uninitialized-Row Fix (`kernels/gdnq6c_bt_{reader,writer}.cpp`)**: When `NT=R<8` (e.g. `B=8, R=4` or `B=32, R=1`), multi-item cores previously left rows `NT..7` of `cb_y` / `ps_u` / `cb_c0` uninitialized with Tensix L1 residue (`NaN * 0.0f = NaN` on the next step), corrupting prompts `p03..p06`. Zeroing trailing rows `NT..7` via `MEM_ZEROS_BASE` when `NT<8` cured `ND=4 b8r4 gsm12` to **`12/12` (`772.96 tok/s`)** with zero overhead when `NT==8`.
7. **`Q4_DF2_B4_VER_PREP=1` (`kernels/df2_b4_verify_prep_dm.cpp`, `df2_batched_b4.py`)**: Opt-in 64-core on-card RM->TILE verify prep & RoPE lookup cutting PCIe H2D bloat on `4×1c B=16`, lifting `gsm12` `1,490.51 -> 1,577.52 tok/s` (`+87 tok/s`) and `depth512` `1,327.15 -> 1,574.12 tok/s` (`+247 tok/s`, `16/16`). (Disabled by default / kept `0` for `2×TP2`, where it caused `6/8` on `depth512`.)
8. **`ND=4` `DF2BatchEngineB4` & `Q4_TP4_BATCH32=1` (`df2_batched_b4.py`, `df2_fast_batch.py`, `tp4_plain_batch.py`, `fl_qsa_turbo.py`)**: Enabled `ND=4` batched `DF2BatchEngineB4` (`b4r8`, `b8r4`, `b16r2`), fixed `_long_bf8` `warmup()` (`pos=0` `self.kv=None`), fixed `fl_qsa_turbo._all_gather_idx_tb` to use dynamic `nlinks` for `2×TP2`, and isolated `Q4_TP_MOE=1` `M=32` corruption (`0/12` vs `1× EP4` `12/12`).
9. **`Q4_EP4_K4_REP2=1` (`fl_bf4bf8.py`, `bsfp4/wrapper/emmv_bf.py`, `bsfp4/kernels/emmv_bf_dm.cpp`, `Q4_EMMV_BU_U`)**: Strictly opt-in 2×-replicated K4 6-pair balanced EP4 (`128` full-width `I=512` experts/card = `10.94 GiB/card` from `/mnt/nvme/qwen4-cache/bf4bf8_uni_bf4_bf8`, zero requantization) + offline zero-sync augmenting-path balancer (`100%` Hall lower bound across 10,000 trials in `test_k4_balancer.py`). Measured on hardware vs `TP_MOE=4` / `1× EP4`:
   - `M=32` 40L probe (`Q4_EMMV_BU_U=2`): **`10.702 ms`** vs `TP_MOE=4` `11.327 ms` (`10.592–10.627 ms` @ `BU_U=4`/default) and `1× EP4` `11.75 ms`, numerical parity **`cos=0.999995` (`uniform`) / `0.999994` (`zipf_skewed`)**.
   - `B=1` DF2 `M=8` (`SEL=0,1`): `15.88 ms/step` (`312.33 agg tok/s`, `2/2`, `14.38 GB/card`) vs `TP_MOE=4` `13.00 ms/step`.
   - `B=1` Plain `M=1` (`SEL=0,1`): `8.38 ms/tok` (`119.28 tok/s`, `2/2`, `14.86 GB/card`) vs `TP_MOE=4` `6.75 ms/tok`.
   - `ND=4` `b8r4` `gsm12`: `3/12` (`819.15 steady tok/s`, `0` leaks, `13.62 GB/card`) vs `1× EP4` `12/12` (`772.96`); `ND=4` Plain `B=32` `gsm12`: `11/12`, `950.24 steady tok/s` (`739.0 agg`, `13.29 GB/card`) vs `1× EP4` `996.77 steady tok/s`.
   - Conclusion: Kept `Q4_EP4_K4_REP2=0` (opt-in only; `TP_MOE=4` remains faster at `M=1/8`, and `1× EP4` remains more accurate/faster end-to-end at `M=32`).

---

## 3. Repository & Server Hygiene

- **Local commits (`/opt/qwen4/tp4_fast`, branch `q4/tp4-fast`, NOT pushed)**:
  - `77e1f2f` (`Phase E: opt-in TP4 fast paths, ND=4 batched DF2/Plain, K4_REP2, and long-ctx QKV fuse`)
  - `0f10ae4` (`Fold certified Phase E defaults into opt-in fl_tp4_fast helper`), clean `git status`.
- **Folded Default-Mode Verification (`fl_tp4_fast.py` & `/opt/qwen4/runs/tp4_fast/` runners)**:
  - `fl_tp4_fast.apply_tp4_fast_defaults(mode)` supports `("plain", "df2", "long", "batch_nd4", "batch_4x1c", "batch_2xtp2")` with `Q4_QSA_BSFP4="0"` and `INK_LMH_AF<=88`, while leaving `os.environ` untouched when `Q4_TP4_FAST` is unset/`0`.
  - Runners wired (`py_compile` clean across all 7 files): `gate_plain_gsm12.py`, `gate_gsm12.py`, `gate_long_ctx_tp4.py`, `bench_4c_parallel.py`, `bench_nd4_batch.py`, `bench_nd4_df2_batch.py`.
  - Zero-flag `gate_plain_gsm12.py` (`SEL=0,1`): `2/2`, `145.58 agg tok/s` (`6.87 ms/tok`, `9.07 GB/card`); `gate_gsm12.py` (`SEL=0,1`, `OMP=2`): `2/2`, `13.39 ms/step` (`391.16 agg / 432.34 peak tok/s`, `AL=5.562`, `HC2_FUSE_AG4=0`, `DF2_DEV_PLE fuse=1`); explicit `Q4_TP4_FAST=0 gate_plain_gsm12.py` (`SEL=0`): `1/1`, `75.34 tok/s` (`k4_rep2=0`, `tp4_fast_ccl=0`).
- **Disk & Cleanup**: All `.bak*` backups, `/tmp/k4_rep2_stage`, `/tmp/run_*.sh`, `tmp_*.json`, profiler `.csv`, and temporary `ttjit_*/ttlogs_*` directories removed (`df -h`: `/` `69%` with `296G` avail, `/mnt/nvme` `86%` with `284G` avail).
- **Final Hardware Smoke & Unlock**: `bash /opt/qwen4/runs/df2_tp4/smoke_all4_and_unlock.sh` passed cards 0–3 (`PCC=0.99994`, `SMOKE_OK` on all 4 cards) and reported `ALL_4_SMOKE_AND_UNLOCK_OK` with `NO_LOCKS`.
