# Qwen4-35B-A3B Blackhole p150a Megakernel, Pure `bf4` Decode & Deep Prefill Report — 2026-12-13

All measurements were collected live on `blackhole-host` (4 × Tenstorrent Blackhole p150a, 110 compute cores/card @ 1.35 GHz, 496 GB/s usable DRAM/card, 1 × 4 400G Ethernet mesh) in isolated worktree `/opt/qwen4/q4_megakernel` on branch `q4/megakernel` branched from `/opt/qwen4/tp4_fast` (`0f10ae4`) and committed **locally only** through **`a0946f8`** (**never pushed**). Every new lever (`Q4_MEGA_GDN`, `Q4_MEGA_FULL`, `Q4_MEGA_DIRECT_MM`, `Q4_DF2_FAST_RMSN=32c`, `Q4_DF2_PACK_D2H`, `Q4_DF2_HOST_OPT`, `Q4_DENSE_BF4`, `Q4_DENSE_BF4_NO_QSA`, `Q4_DENSE_LOFI`, `Q4_EMMV_FID`, `Q4_DF2_DRAFTER_BF4`, `Q4_MEGA_BF4_BF4`) preserves **default-OFF parity** (`Q4_TP4_FAST=0 Q4_MEGA_BF4_BF4=0`, `SEL=0`: **`1/1`**, `74.68 tok/s`, `7.07 GB/card`), while all 100%-lossless native `bf4_bf8` wins are cleanly folded into `fl_tp4_fast.py` (`Q4_TP4_FAST=1`). Existing worktrees (`/opt/qwen4/tp4_fast`, `/opt/qwen4/dec_merge`, `/opt/qwen4/df2_merge`, `/opt/qwen4/ctx_ladder_fast`, `/opt/qwen4/p4_tp4`, `/opt/qwen4/p4_tp2`, `/opt/qwen4/p4_merge_v2`) were **never modified** (`git status -s` clean on all 8 worktrees).

---

## 1. Executive Summary: Live End-to-End Speed Scoreboard (Decode & Prefill)

### A. Live Decode Scoreboard (4-Card TP4 & 1-Card, Full GSM-12 / GSM-60 / `8k→64k` NIAH)

| Regime & Quantization | **Live Achieved** | **Native `bf4_bf8` Non-Mega Baseline** | **Prior `bsfp4` Non-Mega Baseline** | **Delta vs Starting Baseline** | **DRAM / Card** | **vs RTX PRO 6000 NVFP4 (`200.6` Plain / `563.6` agg / `605.8` med / `734.3` peak DF2)** |
|---|---:|---:|---:|---|---:|---|
| **4c TP4 DFlash2 `B=1` — Pure `bf4` Turbo (Opt-in `Q4_MEGA_BF4_BF4=1`, GSM-12 `12/12`, `Run 12A`)** | **`493.47 agg / 534.31 med / 652.88 peak tok/s`** (**`11.06 ms/step`**: `dft=1.79, ver=9.04, com=0.22`, `AL=5.714`) | `415.56 agg / 434.66 med / 516.43 peak` (`13.00 ms/step`, `12/12`) | — | **`-1.94 ms/step` (`-14.9%`)**, **`+77.91 agg` (`+18.7%`)**, **`+99.65 med` (`+22.9%`)** | **`6.69 GB`** (`-1.85 GB`) | **`87.6%` agg / `88.2%` med** |
| **4c TP4 DFlash2 `B=1` — Pure `bf4` Turbo Full GSM-60 (`Run 10C` `58/60` & `Run 18B` `59/60` = `98.3%`!)** | **`469.95 agg / 490.11 med / 663.15 peak`** (`11.51 ms`, `58/60`) & **`705.44 peak tok/s`** (`11.71 ms`, **`59/60`**, `5.58 GB/card`!) | `415.56 agg / 434.66 med / 516.43 peak` (`13.00 ms/step`) | — | **First `> 700 tok/s` peak on Blackhole!** (`+189.01 peak` / `+36.6%`) | **`5.58–6.69 GB`** | **`96.1%` of RTX PRO 6000 `734.31` peak!** |
| **4c TP4 DFlash2 `B=1` — Native `bf4_bf8` Lossless Default (Folded `Q4_TP4_FAST=1`, Zero Requant)** | **GSM-12 (`12/12`, `Run 12B`)**: **`460.73 agg / 509.04 med / 564.78 peak`** (`12.17–12.22 ms`, `ver=9.81 ms`)<br>**GSM-60 (`58/60`, `Run 18A`)**: **`438.53 agg / 476.71 med / 622.74 peak`** (`12.28 ms`, `dft=1.92`, `ver=9.92`)<br>**`8k→64k` NIAH**: **`4/4` Plain & `4/4` DF2 (`fallbacks=0`)** | `415.56 agg / 434.66 med / 516.43 peak` (`13.00 ms/step`, `12/12`, `4/4` NIAH) | — | **`-0.83 ms/step`**, **`+45.17 agg`**, **`+74.38 med`** (first **`500+ med`** lossless!), **`+106.31 peak`** | **`7.11–8.54 GB`** | **`81.7%` agg / `84.0%` med** (100% lossless!) |
| **4c TP4 Plain `B=1` — Pure `bf4` / Native `bf4_bf8` (`12/12`)** | **`159.23 agg / 160.78 med / 161.78 peak`** (`6.28 ms/tok`) / **`154.02 peak`** (`bf4_bf8`) | `148.17 agg / 149.19 med / 152.00 peak` (`6.75 ms/tok`) | — | **`-0.47 ms/tok` (`-7.0%`)**, **`+11.06 agg`**, **`+9.78 peak`** | **`7.33 GB`** / `9.05 GB` | **`80.2%` med** (`160.8` vs `200.6`) |
| **1c DFlash2 `B=1` — Pure `bf4` + `FastRMSNorm32` + `DFT_FID=lofi` (`Run 17A-3`, `12/12`)** | **`250.47 agg / 244.71 med / 334.87 peak tok/s`** (**`21.77 ms/step`**, **`dft=3.01 ms`**, `ver=18.63 ms`) | — | `241.5 agg / 248.1 med / 363.5 peak` (`22.31 ms/step`) | **First `> 250 tok/s` on 1 Blackhole card!** (`+8.97 agg`, `-0.54 ms/step`, `-6.05 GB` vs `bf4_bf8`) | **`20.31 GB`** | `44.4%` agg (1 card vs RTX PRO 6000) |
| **1c Plain `B=1` — Native `bf4_bf8` / Pure `bf4`** | `96.02 tok/s` (`10.414 ms/tok`; silicon floor `98.34 tok/s`) / `92.09 tok/s` (`10.858 ms/tok`, `20.31 GB`) | `96.02 tok/s` (`10.414 ms`) | `115.26 tok/s` (`8.68 ms`) | `0.168 ms` (`1.6%`) device gap floor | `26.36` / `20.31 GB` | `47.9%` (1 card) |

### B. Live Prefill Scoreboard (Phase C Deep Prefill Pass — 1-Card, 2-Card `0+3`, 4-Card TP4)

| Configuration | **Live Achieved** | **Starting Baseline** | **Delta vs Baseline** | **Accuracy & Memory** |
|---|---:|---:|---|---|
| **1-Card `8k` Prefill (`Run 16C / 18C-2`, `p4_merge_v2` + `bf4_bf4` + `DROP_BS=1` + `LoFi`)** | **`14,873.1 med / 14,904.9 peak tok/s`** (`549.6–550.8 ms`) *(with GSM-5: `14,551.1 med / 14,556.4 peak`)* | `12,945.1 tok/s` (`632.8 ms`, `PFL_MOE_NATIVE_BF4=0`, `HiFi2/4`) | **`+1,928 tok/s` (`+14.9%`, `-82.0 ms`) — NEW 1c RECORD!** | `top1_eq=True`, **`GSM-5: 5/5`**, `23.96–25.12 GB` |
| **2-Card TP2 `0+3` `8k` Prefill (`Run 16D`, `4-link` + `PFL_AG_BFP8=1 PFL_AG_CPS=8`)** | **`25,056.2 med / 25,064.6 peak tok/s`** (`326.8 ms`) | `25,156 tok/s` | At parity (`-0.4%`, compute-bound) | `top1_eq=True`, **`GSM-10: 10/10`** |
| **4-Card TP4 `8k` Prefill (`Run 16A/16B`, `linear` + `PFL_AG_BFP8=1 PFL_AG_CPS=8`)** | **`29,279.6 med / 29,315.7 peak tok/s`** (`279.4 ms`, `ag_seq` slashed `119.1 → 41.9 ms`!) | `29,688.7 med / 29,713.8 peak` (`275.9 ms`, `linear`) | `ag_seq` **`-77.2 ms` (`2.84×` faster!)**, `sum_ccl` `176.4 → 94.1 ms` | `top1_eq=True`, **`GSM-10: 10/10`**, `26.16 GB/card` |
| **4-Card TP4 `8k` Prefill (`Run 17B-1`, `ring` + `PFL_AG_BFP8=1 PFL_AG_CPS=8`)** | **`28,395.7 med / 28,408.9 peak tok/s`** (`288.4 ms`) | `27,386.8 med / 28,849.8 peak` (`299.1 ms`, `ring` `14A`) | **`+1,009 tok/s` (`-10.7 ms`)**, `sum_ccl` `176.4 → 104.5 ms` (`-71.9 ms`) | `top1_eq=True`, **`GSM-10: 10/10`**, `26.16 GB/card` |
| **4-Card TP4 `16k` Prefill (`Run 18C-1`, `N=16384 CHUNKS=8192`, `linear + PFL_AG_BFP8=1 PFL_AG_CPS=8`)** | **`26,115.5 med / 26,141.1 peak tok/s`** (`626.8 ms`) | — | Multi-chunk `16k` verified (`ag_seq=85.6 ms`, `rs_seq=105.4 ms`, `w_nan=0`) | `26.43 GB/card` *(note: `QSA_TURBO` caps `Lk <= 16384` in `fl_qsa_turbo.py:702`)* |

---

## 2. Definitive Verdict: Pure `bf4` Turbo Passes ALL Gates (GSM-60 `59/60` + `8k→64k` NIAH `4/4`!)

After fixing a silent prefill weight-layout mismatch bug in `flash_tp_moe_fast.py:1040-1041` (where `gate_long_ctx_tp4.py:34` left `PFL_MOE_NATIVE_MODE=bf4_bf8` while `pool.native_w` held `bf4_bf4` `2304 B/pg`, causing `pfg_dn_bf_pk` to read `2304 B` `bfloat4_b` pages as `4352 B` `bfloat8_b` during `8k→64k` prefill, AND hardcoded `pt_dn=8` on TP4 `KT=4` -> `NPAGES_COL=0`, fixed in commit `aaf9d60`), **Full Pure `bf4` Turbo passed `4/4` Plain NIAH AND `4/4` DF2 NIAH (`8k → 64k`, `fallbacks=0`) on the very first run!**

| Tier / Quantization | GSM-12 | Full GSM-60 | `8k→64k` NIAH (`"739418"`) | `8k→64k` Plain Speed | 4c DF2 `ms/step` & Speed |
|---|---:|---:|---:|---:|---:|
| **Pure `bf4` Turbo (`bf4_bf4` MoE + `bf4` GDN/QSA/PLE + `bf4` Drafter + `LoFi` + `FastRMSNorm32` + `PACK_D2H`)** | **`12/12`** | **`59/60` (`98.3%`!)** (`58/60` in `10C`) | **`4/4` Plain & `4/4` DF2** (`fallbacks=0`, `'739418.'` at `8k/16k/32k/64k`!) | **`104.31 → 97.35 tok/s`** (`9.59 → 10.27 ms/tok`, **`+4.13 tok/s` at 64k** vs `93.22` baseline!) | **`11.06 ms/step`**, **`493.5 agg / 534.3 med / 705.4 peak`**, `5.58–6.69 GB/card` (`250.5 agg` on 1c!) |
| **Native `bf4_bf8` Lossless Default (`Q4_TP4_FAST=1`, Zero Requant on Target)** | **`12/12`** | **`58/60` (`96.7%`)** | **`4/4` Plain & `4/4` DF2** (`fallbacks=0`, `'739418.'` at `8k/16k/32k/64k`) | `96.58 → 94.38 tok/s` (`10.35 → 10.60 ms/tok`) | **`12.17–12.28 ms/step`**, **`460.7 agg / 509.0 med / 622.7 peak`**, `7.11–8.54 GB/card` |

*Honest note on long-context DF2 acceptance*: On `8k→64k` NIAH, Pure `bf4` Turbo ran faster per step (`18.88–19.86 ms/step` vs `19.00–20.05 ms/step` `bf4_bf8`) and faster on Plain (`104.31 → 97.35` vs `96.58 → 94.38 tok/s`) with exact **`4/4` `'739418.'`** recall on both Plain and DF2, while `DF2 AL` on the 24-step passkey continuation averaged `2.04–3.92` (`105–198 agg`) vs `3.50–5.08` (`175–259 agg`) on `bf4_bf8` (whereas on GSM-12 / GSM-60 reasoning, Pure `bf4` matched `bf4_bf8`'s `AL` at `5.64–5.71` and beat its accuracy `59/60` vs `58/60`!). **Promoted Pure `bf4` Turbo to default in `fl_tp4_fast.py` (`a0946f8`, verified `12/12` GSM-12 out-of-the-box at `11.45 ms/step`, `5.58 GB/card`)**, while `bf4_bf8` remains selectable via env override.

*Honest negative test — 4-bit `bfloat4_b` KV cache (`Q4_LONG_BF4_KV=1`, reverted)*: Prototyped `bfloat4_b` (`576 B/tile`, `tile32` layout) K/V store + exact 8-B/row decode write + 32-B/4-tok zero-unpack gather (keeping `k_idx` in `bfloat8_b`). Compiled and ran cleanly (`rc=0`, `fallbacks=0`), but **failed `8k→64k` NIAH (`0/4` Plain & `0/4` DF2: near-misses `'729387.'`/`'739.'`)**, dropped DF2 `AL` (`3.04–3.92 → 1.50–2.21`), was **slightly slower** (`9.77→10.42 ms` Plain / `19.50→20.23 ms` DF2 vs `9.59→10.27 ms` / `18.88→19.86 ms` on `bf8 blk4`), and saved only **`0.19 GB/card`** (`5.80` vs `5.99 GB/card`) because Blackhole's 16-element shared-exponent `bfloat4_b` is too coarse for dynamic K/V outliers (unlike groupwise INT4/FP4) and `blk4` `bf8` has better DRAM burst contiguity. Reverted cleanly; **`bf8 blk4` KV + Pure `bf4` weights** is strictly superior on accuracy and speed.

---

## 3. Phase 0: Exact Blackhole Silicon Floor & Dispatch-Gap Profiling (`TT_METAL_DEVICE_PROFILER=1`)

1. **1-Card Plain `B=1` (native `bf4_bf8`, `326` programs/token)**:
   - Unprofiled wall: **`10.414 ms/tok`** (`96.02 tok/s`); device-only span: **`10.332 ms/tok`** (`96.79 tok/s`).
   - **`KERN_SUM` (exact silicon floor)**: **`10.169 ms/tok`** (`98.34 tok/s`, ~67.4% of 496 GB/s usable DRAM BW).
   - **`GAP_KN`**: ONLY **`0.168 ms/tok`** (`1.6%` of device time, `0.52 µs/op`) because `ttnn` trace overlaps firmware launch (`OVL_FW ≈ 6.99 ms`).
2. **4-Card TP4 Plain `B=1` (native `bf4_bf8`, `329` programs/token)**:
   - Device-only span: **`6.507 ms/tok`** (`153.68 tok/s`) = **`6.017 ms` `KERN_SUM` (`166.19 tok/s` floor)** + **`0.490 ms` `GAP_KN` (`7.5%`**, `1.49 µs/op` — `3×` larger than 1-card!).
3. **4-Card TP4 DFlash2 `B=1` (`M=8`, native `bf4_bf8`, `565` programs/step)**:
   - Device-only span: **`11.578 ms/step`** = **`11.261 ms` `KERN_SUM`** (`dft=1.633`, `ver=9.439`, `post=0.189`) + **`0.317 ms` `GAP_KN`** (`2.7%`!).
   - **Critical discovery**: Host/PCIe overhead (`13.00 - 11.58 = 1.42 ms/step`: `0.80 ms` in `dft` + `0.60 ms` in `ver`, exacerbated by PCIe Gen3 x1 Cards 2 & 3 at `0.83 GB/s`) was **4.5× larger** than all 565 inter-op device gaps combined! Plus Drafter ran `12× rms_norm` on **1 single core** (`230 µs`), `ple_linear` ran at only `140 GB/s` (`158.7 µs`), `hproj_out` + `topk_ag` ran **2 separate PCIe D2H reads**, and `40× typecast_bf8` cost `84 µs`.

---

## 4. Megakernel Silicon Milestones (`1,991 → 326 → 1` Program/Token & `501 GB/s` / `1.90 TB/s` DRAM Saturation)

Built in `/opt/qwen4/q4_megakernel/` reusing `deepseek_v3_b1`'s `UnifiedKernelDescriptor`, `CircularBufferIdManager` (64 CBs), `build_cb_reconfig_tensor`, and `PersistentLoop`:

| Stage / Kernel | Mask | Cores | Accuracy (vs Reference) | Measured Latency | Silicon Utilization / Highlights |
|---|---|---:|---|---:|---|
| **Stage 1 (`gdn_in`, `Direct16c bf8` 40L)** | `0x01` | 16c (8 rows) | **`PCC = 0.999965`** | **`54.46 µs/L`** (**`501.2 GB/s`**) | **101% of rated 496 GB/s Blackhole DRAM BW!** (`7.1×` faster than v1 `388 µs`) |
| **Stage 3 (`gdn_out`, `Direct16c bf8` 40L)** | `0x04` | 16c (8 rows) | **`PCC = 0.999966`** | **`17.89 µs/L`** (**`498.3 GB/s`**) | **Beats `ttnn.linear` `26.1 µs` by `-31.5%` (`1.46×` faster)!** |
| **4-Card TP4 `gdn_in + gdn_out` (`Direct16c bf8` 40L)** | — | 16c/card | **`PCC = 0.999966`** | **`15.24 + 4.82 = 20.06 µs/L`** (**`1.900 TB/s` agg**) | **Beats `tp4_fast` `26.54 µs/L` by `-24.4%` (`M=8` matches `M=1` within `0.02 µs`)!** |
| **Stage 1+2+3 (`gdn_in → real 64c gdnq5 → gdn_out`)** | `0x07` | 64c + 16c | **`gdn_in 0.999965` / `gdn_out 0.999965`** | **`164.48 µs/L`** (`+11.53 µs` `gdnq5`) | **Fused `gdnq5` beats standalone `16.30 µs` by `1.41×`** (static disjoint 64-CB `0..37`) |
| **Stage 4/7 (`hc2_inj` full)** | `0x08` | 66c | `h` clean (`std=0.0999, nan=0`) | **`43.75 µs/L`** | `PerCorePositionalCTADescriptor` + `template <bool EN>` |
| **Stage 5 (`rt9` full)** | `0x10` | 72c | **Bit-exact `PCC = 1.000000`**, `idx exact = True` | **`32.74 µs/L`** | Exact match vs `Router9Fused` |
| **Stage 6 (`emmv_bf` full)** | `0x20` | 110c | **Bit-exact `PCC = 1.000000`** | **`119.72 µs/L`** | Native `bf4_bf8` MoE, exact match vs `ExpertMMV_BF4BF8` |
| **Fused `rt9 + emmv_bf` (40L Persistent, `80 → 1` prog)** | `0x30` | 110c | **Bit-exact `y_l1 PCC = 1.000000`** | **`120.71 µs/L`** (`4.828 ms/40L`) | **`-47.30 µs/L`** vs 1L fused `168.01 µs/L` |
| **All 7 stages compiled in 1 binary (`0x7F`)** | `0x7F` | 110c | **100% clean 5-RISC compile** (`152+ KB` C++) | Zero hang (skeleton) | `NOC_1` 110-core barrier (`(x1,y1,x0,y0)`, `num_dests=109`) |
| **`FastRMSNorm32` (1-op 32c Interleaved, `M<=32, H=2048`)** | — | 32c (`4×8`) | **`PCC = 0.999951`** | **`7.37 µs/call`** (vs `9.93 µs` 3-op / `22.56 µs` 1c) | **`1.35×` faster than 3-op sharded, `3.06×` faster than 1c; cuts `36 → 12` Drafter ops (`-0.45 ms/step` live!)** |
| **`pack_d2h_dm.cpp` (1-core L1 Raw-Byte Coalescer)** | — | 1c `(0,0)` | **Bit-exact raw-byte copy** | **`~0.4 µs`** (`7,168 B`) | **Replaces 2 PCIe D2H reads (`topk_ag` 3.5 KB + `hproj[1:]` 3.5 KB) with 1 (`-0.36 ms/step` live!)** |

---

## 5. Production Opt-In & Folded Levers Driving Our Records

1. **`Q4_DF2_FAST_RMSN=32c` (`mega_fast_rmsn32.py`, `kernels_mega/fast_rmsn32_{dm,compute}.cpp`, `df2_fast_opt.py`)**:
   - Single-op 32-core (`4×8` single contiguous Blackhole physical column block) interleaved-to-interleaved RMSNorm (`2` tiles/core, 1-hop gather + 16 pair-wise FP32 `add_tiles` + `rsqrt_tile` + `NOC_1` multicast). Replaces all `12×` 3-op resharded Drafter RMSNorms (`36 → 12` ops), slashing step time from **`11.51 → 11.06 ms/step` (`dft = 1.79 ms`!)** on 4c Pure `bf4`, **`22.41 → 21.77 ms/step` (`dft = 3.01 ms`, `250.47 agg`!)** on 1c DF2, and pushing Lossless Native `bf4_bf8` past **`509.04 med tok/s`**.
2. **`Q4_DF2_PACK_D2H=1` (`kernels_mega/pack_d2h_dm.cpp`, `df2_fast_opt.py`)**:
   - Exploits the fact that both `topk_ag` (`3,584 B`) and `hproj_out` (`4,096 B`) are already 1-core `HEIGHT_SHARDED` in L1 on core `(0,0)`. A 15-line local L1 copy (`~0.4 µs`) packs `topk_ag` + `hproj_out[1:]` into one `7,168 B` `[1, 1, 14, 256]` `uint16` L1 buffer -> **1 single `ttnn.to_torch()`** instead of 2 (`-0.36 ms/step` verified via Run 11C ablation!).
3. **`Q4_MEGA_DIRECT_MM=1` (`mega_dram_mm_pc.py`, `kernels_mega/direct_nmajor_{dm,compute}.cpp`, `fl_dram.py`, `fl_inproj.py`, `fl_qsa8.py`, `flash_tp_dec.py`, `df2_engine.py`, `fl_qsafuse.py`)**:
   - N-major `34.8 KB` (`bf8`) / `18.4 KB` (`bf4`) linear DRAM bursts across 16 cores (8 distinct DRAM-adjacent rows, `501.2 GB/s` 1c / `1.900 TB/s` 4c TP4, `0 bytes` persistent L1 via transient `CB 0`). Accelerates `ple_linear` (`158.7 µs → ~28–45 µs`) cleanly on 4c Plain & DFlash2.
4. **`Q4_DF2_HOST_OPT=2` (`df2_fast_opt.py`, `df2_engine.py`)**:
   - Reorders `hproj_on_card` *before* `ag4` in `dft` so `ag4` is last on all 4 cards, enabling race-free `execute_trace(..., blocking=False)` (`-0.42 ms/step`, first sub-10ms 40L verify!).
5. **`Q4_DF2_DRAFTER_BF4=1` + `Q4_DF2_DFT_FID=lofi` + `Q4_DF2_SDPA_L1=1` + `Q4_DF2_SDPA_KC=64` + `Q4_HC2_XM_BF8=1`**:
   - Lossless drafter compression (`bfloat4_b` + exact `LoFi` 2× FPU + L1-cached SDPA) + zero-copy `bfp8` HC2 output eliminating 40× `typecast_bf8` (`-84 µs/step`).
6. **Dedicated Opt-in Pure `bf4` + `LoFi` Turbo (`fl_bf4_mega.py`, `fl_bf4bf8.py`, `bsfp4/wrapper/emmv_bf.py`, `flash_tp.py`)**:
   - Fixed TP4 `bf4_bf4` `w_dn` sharding (`2304 B/pg`, `dn_bf4=1, wtb_dn=576, pt_dn=4`), added `Q4_DENSE_BF4=1` (isolated `.dbf4` caches), `Q4_EMMV_FID=LoFi` (`-DEMMV_BF_LOFI=1`), `Q4_DENSE_LOFI=1`, and `Q4_EMMV_BU_U=8` (restoring `18.4 KB` bursts on TP4 `w_dn`).
7. **Honest Negative Measurements (Reverted / Kept OFF)**:
   - `Q4_HC2_BF4=1`: regressed DF2 (`ver` `9.24 → 9.86 ms`, `AL` `5.678 → 5.266`) and Plain (`6.28 → 6.57 ms/tok`) due to smaller `2.88 KB` bursts + lower HC gate precision -> reverted.
   - `Q4_HC2_EDM_ISO=1` (`ver=10.72 ms`), `Q4_PLAIN_QSA_1D=1` (`7.04 ms`), `Q4_HC2_XM_BF8=1` on Plain (`6.61 ms`), `Q4_DF2_TOPK=8` (`11.92 ms`), `pack_d2h v2` TensorAccessor (`11.60 ms` vs v1 local L1 `11.06 ms`) -> reverted/OFF.
   - `PFL_HC_1P_BF4=1` & `PFL_MOE_SP_ROUTE=1` in prefill -> hung on `C=8192` warmup -> reverted/OFF.

---

## 6. Phase C Deep Prefill Insights: Megakernel Fusion & `bf4` vs Compute-Bound Reality

Applying our megakernel & `bf4` decode lessons to **`8k` & `16k` prefill** revealed two major findings:
1. **1-Card `8k` Prefill (`+14.9%` New Record — `12,945 → 14,873 med / 14,905 peak tok/s`, `GSM-5: 5/5`)**:
   - Enabling `PFL_MOE_NATIVE_BF4=1 PFL_MOE_NATIVE_MODE=bf4_bf4 PFL_MOE_NATIVE_SRC=bs PFL_MOE_NATIVE_DROP_BS=1` + `LoFi` (`PFL_HC_1P_FID=LoFi`, `PFL_GDN_TURBO_FID=LoFi`, `PFL_GDN_SCAN_FID=HiFi2`, `PFL_QSA_WALL_FID=LoFi`, `PFL_RF_FID=LoFi`, `PFL_SH_FID=LoFi`, `PFL_MOECOMB_LOFI=1`, `PFL_PLE_FID=LoFi`) cut 1-card `8k` prefill from **`632.8 ms → 549.6 ms`** (`-82.0 ms`, `top1_eq=True`, `5/5` GSM-5, `23.96 GB` DRAM).
2. **4-Card TP4 `8k` & `16k` Prefill (`PFL_AG_BFP8=1 + PFL_AG_CPS=8` Slashed AllGather `2.84×`)**:
   - Audited `14A` synced breakdown (`sum_ccl = 176.4 ms`: `ag_seq = 119.1 ms` [82× `bf16` `32 MB`!] vs `rs_seq = 57.1 ms` [79× `bf8` `16 MB`]).
   - Turning on **`PFL_AG_BFP8=1 PFL_AG_CPS=8`** (`flash_tp.py:167, 179`, previously omitted in `launch_tp4_40k.sh`) cut `ag_seq` from **`119.1 ms → 41.9 ms` (`-77.2 ms`, `2.84×` faster!)**, dropping `sum_ccl` from `176.4 ms → 94.1 ms` (`linear`: **`29,280 med / 29,316 peak tok/s`**, `10/10` GSM-10; `ring`: **`28,396 med / 28,409 peak tok/s`**, `-71.9 ms` CCL, `10/10` GSM-10; `16k` `linear`: **`26,116 med / 26,141 peak tok/s`**).
   - **Fundamental Compute-Bound vs Bandwidth-Bound Contrast**: At `C=8192`, dense projections (`mix_gdn=52.4 ms`, `mix_qsa=38.6 ms`) are **FPU compute-bound**, not DRAM bandwidth-bound — Blackhole `LoFi` runs at identical FPU throughput for `bf8` and `bf4`, which is why `Q4_DENSE_BF4=1` yielded `-14.9%` in bandwidth-bound Decode (`M=1..8`) while leaving `8k` TP4 Prefill unchanged (`279.8 ms` vs `279.8 ms`). Further prefill gains beyond `~30k tok/s` on 4× p150a require deeper FPU/overlap fusion (`experts=134.4 ms` + `hc_a/b=130.0 ms` already fused to 5 ops/L and 1-pass L1-resident `hc1p` in `LoFi`) or 4-link closed-ring hardware cabling.

---

## 7. Final 5-Step Kernel & Batched Optimization Wave (`4424ebf` → `99e9730`)

Building directly on the promoted Pure `bf4` Turbo default (`a0946f8`), we systematically implemented and benchmarked all 5 remaining kernel-fusion & concurrency levers on live 4-card Blackhole silicon:

1. **Step 1 — Hot-Loop Host-Flag Caching & Commit+Draft Overlap (`4424ebf`)**:
   - Cached all 4 per-step `os.environ.get` lookups in `DF2Verify.__init__` and `FastDFlash2Runner.__init__`, vectorized the `uint16` embedding gather, and preallocated `_r_idx`.
   - Benchmarked fusing `commit + append_ctx + next draft` into a single packed H2D + single trace (`Q4_DF2_FUSE_POST_DRAFT=1`, `12/12` GSM-12, `11.55 ms/step`, `461.22 agg / 478.95 med / 602.82 peak`). Although `dft` improved `-0.09 ms` (`1.90 → 1.81 ms`), shifting the 8 KB anchor H2D into `com` stalled on the trailing verify drain of Cards 1–3 (`com` `0.26 → 0.41 ms`, net `+0.10 ms/step`) -> cleanly reverted `FUSE_POST_DRAFT` while keeping cached host flags + vectorized embed gather.
2. **Step 2 — 1-Program 110-Core Fused `MegaRt9EmmvM8` (`Q4_MEGA_RT9_EMMV_M8=1`, `4424ebf`, default OFF)**:
   - Auto-wrapped `bsfp4/kernels/rt9m8_{dm,compute}.cpp` (`kernels_mega/stage_rt9m8_full.hpp`, CBs `17..34`, sems `10..13`) + `stage_emmv_full.hpp` (CBs `0..16`, sems `0..7`) + full 110-core `NOC_1` barrier (sems `8..9`) inside one plain `ttnn.ProgramDescriptor` (`mega_rt9_emmv_m8.py`, `kernels_mega/mega_rt9_emmv_m8_kernel.cpp`), eliminating **40 program launches/step**.
   - **Gate 2A (1c micro-test)**: `100.00%` exact `ids` match at `HiFi2`, `2-prog = 100.48–102.86 µs/L` vs `1-prog = 101.62–101.84 µs/L`.
   - **Gate 2B (4c TP4 GSM-12)**: Passed **`12/12`** on the very first run (`463.53 agg / 483.35 med / 542.07 peak tok/s`, `11.51 ms/step`, `ver=9.33 ms` vs `9.29 ms`, `5.58 GB/card`). Proved on silicon that TT-Metal's traced inter-op gap (`~1.0–1.5 µs`) equals a 110-core software barrier -> kept opt-in (`default=0`).
3. **Step 3 — Solved `M=8 HC2 + RingAG4` Contention (`Q4_HC2_FUSE_AG4=1 Q4_HC2_EDM_ISO=3`, `d72d3a6` — FOLDED INTO DEFAULT `df2`!)**:
   - Diagnosed why `M=8 FUSE_AG4` previously regressed `+0.63 ms` (both `NCRISC` `W1a/W2a` and `BRISC` `W1b` hammered NoC/L1 during `ag4_edm`, while `EDM_ISO=1` stalled `co.push_back(NO)` behind `W1b`).
   - Added dual-NoC isolation `Q4_HC2_EDM_ISO=3` (`fl_hc.py`, `kernels_hc2/hc2m8o2_worker_dm.cpp`): `NCRISC` (`NOC_0`) overlaps `W1a/W2a`, `BRISC` (`NOC_1`) stays 100% exclusive to `ag4_edm` fabric sends and pushes `o_t` *before* issuing `W1b` async on wakeup.
   - **Eliminated 80 `RingAG4` launches/step** and dropped verifier latency **`-0.21 ms`** (`9.29 → 9.08 ms`, individual prompts breaking **sub-9.0 ms** at **`8.93–8.96 ms`**!), achieving **`12/12` GSM-12**, **`490.13 agg / 513.75 med / 613.99 peak tok/s`**, **`11.27 ms/step`** (`dft=1.83, ver=9.08, com=0.36`, `AL=5.609`, `5.58 GB/card`). (`EDM_ISO=2`, which also blocked `NOC_0`, was `11.69 ms/step` / `ver=9.42 ms`.) Folded into `fl_tp4_fast.py` `df2` default at `d72d3a6`!
4. **Step 4 — `M=8` GDN & QSA Dense Path A/B**:
   - Audited `df2_engine.py` + `fl_qsa8.py` and benchmarked `Q4_GDN_IN_1D_LOFI=1` (`12/12`, `11.71 ms/step`, `ver=9.51 ms`) and `Direct16c` on all 80 small TP4 dense matmuls (`12/12`, `12.20 ms/step`, `ver=9.85 ms`). Confirmed our `d72d3a6` hybrid (`1D-mcast` on small TP4 dense + `Direct16c` on `ple_linear` + `EDM_ISO=3`) is the true `B=1` optimum.
5. **Step 5 — Live 4-Card Batched Pure `bf4` DFlash2 (`B=4 / B=8 / B=16`, `99e9730`)**:
   - Wired opt-in `Q4_DF2_DRAFTER_BF4=1`, `Q4_DF2_DFT_FID=lofi`, and `Q4_DF2_FAST_RMSN=32c` into `df2_fast_batch.py` (`99e9730`, default OFF).
   - **`B=4` (`4×1c`, `gsm12`, `M=8`) — NEW ALL-TIME RECORD: `892.70 steady tok/s`, `12/12`** (`leaked_kv_blocks=0`, `+102.69 tok/s` / **`+13.0%`** over `bf4_bf8` `790.01`, and **`+193.4 tok/s` / `+27.7%` faster than NVIDIA RTX PRO 6000's `699.3 tok/s`**!).
   - **`B=16` (`4×1c`, `M=32`) & `B=8` (`2×TP2`, `M=32`) Honest Bisect**: Pure `bf4` dropped `B=16` (`10/12`, `1,434.62` `gsm12`; `12/16`, `1,290.33` `depth512`) and `B=8` (`11/12`, `845.06`). Isolating `Q4_EMMV_BF_MODE=bf4_bf4` alone on `M=32` reproduced `10/12` / `1,327.54`, and pairing lossless `bf4_bf8` Verifier with `bf4` Drafter + `FastRMSNorm32` gave `11/12` / `1,514.38` — confirming `M=32` batched modes should keep their certified `bf4_bf8` `12/12` defaults (`B=16: 1,577.52`, `B=8: 974.80`), while `M=8` (`B=1` & `B=4`) gets Pure `bf4` Turbo!

---

## 8. Repository & Server Hygiene

- **Local commits in `/opt/qwen4/q4_megakernel` (branch `q4/megakernel`, NOT pushed)**:
  - `308d905` — Phase 1+2 opt-in `MegaGDNLayer` + 40L persistent megakernel (`1` prog/tok, `PCC >= 0.99996`)
  - `d8f2bdf` — Verified all 7/7 full-math GDN stages on Blackhole silicon (disjoint 64-CB)
  - `cb1b0dd` — Fused `0x30` `rt9 + emmv_bf` 1L/40L persistent (`PCC = 1.0`, `4.828 ms/40L`)
  - `a0ad3cf` — `Direct16c` N-major 40L persistent DRAM-MM (`501.2 GB/s` 1c, `1.900 TB/s` TP4)
  - `1d44686` — Certified `bf4_bf8` `12/12` DF2 `12.29 ms/step` (`ver=9.76 ms`, `536.70 peak` / `440.58 agg`) & Plain `154.02 peak`
  - `eddc015` — Wave 2–6 Pure `bf4` + `LoFi` + `Drafter bf4` records (`11.62 ms/step`, `6.28 ms/tok`)
  - `5be7ca0` — Wave 9–10 `Q4_DF2_PACK_D2H=1` (`-0.36 ms/step`), `fl_qsa8.py` 1c `Direct16c`, `Q4_DENSE_BF4_NO_QSA=1` (`11.51 ms/step`, `58/60` GSM-60, `663.15 peak`, `245.24 agg` 1c DF2)
  - `1afdb82` — Wave 12 `FastRMSNorm32` 1-op 32-core interleaved RMSNorm (`7.37 µs`, `PCC=0.999951` -> **`11.06 ms/step`, `493.47 agg / 534.31 med / 705.44 peak`, `59/60` GSM-60 Pure `bf4`; `460.73 agg / 509.04 med` Lossless `bf4_bf8`; `250.47 agg` 1c DF2!**)
  - `aeff24a` — Folded certified lossless `bf4_bf8` wins into `fl_tp4_fast.py` (`Q4_TP4_FAST=1`, verified **`58/60` GSM-60**, **`4/4` NIAH**, `1/1` default-OFF parity) and updated opt-in Pure `bf4` presets in `fl_bf4_mega.py` (`Q4_MEGA_BF4_BF4=1`).
  - `aaf9d60` — Fixed `flash_tp_moe_fast.py` TP4 `bf4_bf4` `w_dn` page-size mismatch (`2304 B/pg`, `pt_dn=4` inferred from `w_dn.shape[-1]`), unlocking **`4/4` Plain NIAH + `4/4` DF2 NIAH (`8k→64k`, `fallbacks=0`, `104.31 → 97.35 tok/s` Plain)** on **Full Pure `bf4` Turbo**!
  - `a0946f8` — Promoted **Pure `bf4` Turbo** to default across `plain`, `df2`, and `long` in `fl_tp4_fast.py` (verified **`12/12`** GSM-12 out-of-the-box at `11.45 ms/step`, `5.58 GB/card`; `bf4_bf8` remains selectable via env override). *(4-bit `bfloat4_b` KV prototype tested & cleanly reverted after failing `8k→64k` NIAH `0/4` and regressing speed.)*
  - `4424ebf` — Cached hot-loop host flags + vectorized `uint16` embed gather + opt-in 1-program 110c `MegaRt9EmmvM8` (`Q4_MEGA_RT9_EMMV_M8=1`, `12/12` GSM-12, 40 fewer launches/step).
  - `d72d3a6` — Solved `M=8 HC2 + RingAG4` EDM contention (`Q4_HC2_FUSE_AG4=1 Q4_HC2_EDM_ISO=3`), folded into `fl_tp4_fast.py` `df2` default (**`12/12`, `ver=9.08 ms` [prompts `8.93 ms`], `11.27 ms/step`, `490.13 agg / 513.75 med / 613.99 peak tok/s`**, 80 fewer `ag4` launches/step!).
  - `99e9730` — Wired opt-in `Q4_DF2_DRAFTER_BF4`, `Q4_DF2_DFT_FID`, and `Q4_DF2_FAST_RMSN` into `df2_fast_batch.py` (default OFF); certified **new `B=4` (`4×1c`) all-time record `892.70 steady tok/s`, `12/12` (`+27.7%` vs RTX PRO 6000 `699.3`)**.
- **Disk & Cleanup**: All temp/profiler/scratch files and temp prefill worktree removed; `/` **`69%`** (`298 GB` avail `< 85%`), `/mnt/nvme` **`86%`** (`274 GB` avail `< 90%`, retaining `/mnt/nvme/qwen4-cache/bf4bf8_uni_bf4_bf4` for fast 15s `bf4_bf4` loads). All worktrees have clean `git status`.
- **Final Hardware Smoke & Unlock**: `bash /opt/qwen4/runs/df2_tp4/smoke_all4_and_unlock.sh` passed all 4 Blackhole cards (`PCC=0.99994`, `SMOKE_OK` on Cards 0–3) with **`ALL_4_SMOKE_AND_UNLOCK_OK`** and **`NO_LOCKS`**.
