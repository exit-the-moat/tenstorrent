# Qwen 4 35B-A3B on 1, 2 and 4 Tenstorrent p150a

A ground-up `ttnn` + custom Tensix kernel port of **Qwen 4 35B-A3B** (plus its **DFlash2** `M=8` block-speculative drafter) to Tenstorrent Blackhole p150a cards: 1 card, 2 cards (TP2 / EP2), and 4 cards (TP4 / EP4 / 2×TP2 / 4×1c DP). Includes plain greedy decode, DFlash2 speculative decode (both 100% lossless native `bf4_bf8` and opt-in Pure `bf4` Turbo), `8k`/`16k` chunked prefill, a 2-card **`8k → 1,048,576` (1M)** sparse-attention Turbo Ladder with `blk4_bf8` KV, a live 2-card OpenAI-compatible HTTP/SSE server, and a 256k multi-compaction Monte Carlo payback simulator.

Episode 7 of the [Exit the Moat](https://www.youtube.com/@ExitTheMoat) channel. Not affiliated with or endorsed by Tenstorrent, Alibaba / Qwen, or NVIDIA.

This folder holds the source code, benchmark reports, and payback simulation. There are no model weights or binary caches here; first runs build their on-disk weight caches from the original checkpoint.

> **Starting from scratch on a single Blackhole p150a card?** Follow the dedicated step-by-step **[`README-1CARD.md`](README-1CARD.md)** guide with every exact command to launch the pinned container, run microbenchmarks, and serve Qwen 4 35B-A3B with DFlash2, 1024-token shared paged KV (`bf4_bf8` or `bf4` with `bf8` KV), and Phase-4 Turbo Prefill — no `tt-metal` rebuild required.

---

## The model, and what runs on the cards

- **Architecture:** 35B total parameters, ~3B active per token: 40 layers (30 Gated DeltaNet recurrent layers + 10 QSA sparse-attention layers), 256 routed experts (top-8 active) + 1 shared expert, Hyper-Connections (`hc2`), Per-Layer Embeddings (PLE), and 1,048,576-token native context.
- **Weight & KV precision:**
  - **Lossless Native `bf4_bf8` (`Q4_EMMV_BF_MODE=bf4_bf8`, zero requant):** MoE gate/up in `bfloat4_b`, down projection in `bfloat8_b`, dense projections in `bfloat8_b`, `SharedFusedBF8` in `HiFi4`.
  - **Pure `bf4` Turbo (`Q4_MEGA_BF4_BF4=1`, promoted default in `fl_tp4_fast.py` for `B=1` & `B=4`):** MoE `bf4_bf4` + `LoFi`, dense GDN/PLE projections in `bfloat4_b` + `LoFi`, DFlash2 drafter in `bfloat4_b` + `LoFi`, while keeping **QSA & KV cache in `bfloat8_b` (`blk4_bf8`)**.
- **On the cards:** All 40 layers (Hyper-Connections, GDN recurrent scan + lazy-commit, QSA sparse indexer + gather-SDPA, fused Router9 + 110-core ExpertMMV + SharedFused, on-card PLE, LM head + on-card argmax/top-k) plus the 5-layer DFlash2 drafter and `R=8` verify pass. The host handles tokenization, sampling/tree-walk bookkeeping, and HTTP/SSE streaming.

---

## Pinned Versions & Hardware

- **Blackhole rig (all TT rows):** 4 × Tenstorrent Blackhole p150a (110 compute cores/card @ 1.35 GHz, 496 GB/s usable DRAM/card), firmware `19.15.0`, `tt-kmd 2.11.0`, consumer host PC (PCIe Gen3: Card 0 x16, Card 1 x2, Cards 2 & 3 x1 at `0.83 GB/s`), cabled as a `1×4` 400G Ethernet ring with 2 QSFP-DD cables (4 links) between Cards `0 + 3`.
- **TT software:** `tt-metal` commit `3c0de7d6d` inside container `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af`.
- **Port commits (run dates 8–14 Dec 2026):**
  - `port/` — branch `q4/megakernel @ 99e9730` + unified serving fixes (`fc988f8`): `Direct16c` megakernel, `FastRMSNorm32`, `HC2 + RingAG4 EDM_ISO=3`, `8k`/`16k` prefill, live 4-card batched `B=4/8/16/32`, `1024`-token paged KV (`Q4_PAGED_LONG=1`, `PagedPrefixTree`), deferred auto-DRAM KV (`alloc_long_kv`), and `Q4_DF2_VER_TOPK` speculative sampling.
  - `ctx-ladder-and-server/` — Phase-4 Turbo Prefill + 2-card `8k → 1M` `blk4_bf8` Turbo Ladder + unified OpenAI HTTP/SSE server `serve_openai_tp2.py` (`FLASH_ND=1|2|4`, `bf4`/`bf4_bf8`, `0..MAX_CTX` auto-sized DRAM KV, `tools` & `thinking`).
- **RTX PRO 6000 Blackwell reference (10 Dec 2026):** 1 × NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB GDDR7, 600 W TDP, Driver `580.82.07`, CUDA `13.0`), SGLang Qwen4 PR #55182 (`a790f5cd`), `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`. Full raw JSONs in `results/`.

---

## Verified Scoreboard

Every number below comes directly from the reports and JSON files in `results/` and `payback-sim/`.

### 1. Single-Stream Decode (`B=1`, GSM-12 / GSM-60 / `8k→64k` NIAH)

| Configuration | Live Speed (`tok/s`) | Step / Tok Latency | Accuracy Gates | DRAM / Card | vs RTX PRO 6000 NVFP4 |
|---|---:|---:|---|---:|---|
| **4c TP4 DFlash2 — Pure `bf4` Turbo** (`Run 12A`, `gsm12`) | **493.47 agg / 534.31 med / 652.88 peak** | `11.06 ms/step` (`dft=1.79, ver=9.04`) | GSM-12 **12/12** | `6.69 GB` | **87.6%** agg / **88.2%** med |
| **4c TP4 DFlash2 — Pure `bf4` Turbo** (`Run 18B`, `gsm60`) | **469.95 agg / 490.11 med / 705.44 peak** | `11.51–11.71 ms/step` | GSM-60 **59/60 (98.3%)**, `8k→64k` NIAH **4/4** | `5.58 GB` | **96.1%** of RTX `734.31` peak |
| **4c TP4 DFlash2 — Lossless `bf4_bf8`** (`Run 12B / 18A`) | **460.73 agg / 509.04 med / 622.74 peak** | `12.17–12.28 ms/step` | GSM-12 **12/12**, GSM-60 **58/60**, `8k→64k` NIAH **4/4** | `7.11–8.54 GB` | **81.7%** agg / **84.0%** med (lossless) |
| **4c TP4 Plain — Pure `bf4` / Lossless `bf4_bf8`** | **159.23 agg / 160.78 med / 161.78 peak** / `154.02` peak | `6.28 ms/tok` / `6.75 ms/tok` | GSM-12 **12/12**, `8k→64k` NIAH **4/4** | `7.33` / `9.05 GB` | **80.2%** med (`160.8` vs `200.6`) |
| **1c DFlash2 — Pure `bf4` + `FastRMSNorm32`** (`Run 17A-3`) | **250.47 agg / 244.71 med / 334.87 peak** | `21.77 ms/step` (`dft=3.01, ver=18.63`) | GSM-12 **12/12** (bsfp4 GSM-60 **59/60**, `363.5` peak) | `20.31 GB` | 44.4% agg (1 card) |
| **1c Plain — `bsfp4` / Native `bf4_bf8`** | **115.26 med** (`115.84` peak) / `96.02` | `8.68 ms/tok` / `10.41 ms/tok` | GSM-60 **60/60 (100%)** | `26.36 GB` | 57.5% med (1 card) |
| *Reference: RTX PRO 6000 NVFP4 (SGLang)* | *Plain **200.6** med / DF2 **563.6** agg / **605.8** med / **734.3** peak* | *`4.99 ms/tok` Plain* | *GSM-12 **12/12*** | *`42.41 GB` (+`1.26` dft)* | *100% baseline* |

### 2. Live 4-Card Concurrent Batched Decode (`B=4 / 8 / 16 / 32`, Zero Extrapolation)

All runs below executed simultaneously across all 4 cards with `leaked_kv_blocks=0` and `fallback_count=0`:

| Concurrency & Topology | Quant / Mode | Depth / Task | Accuracy | **Steady `tok/s`** | vs RTX PRO 6000 NVFP4 (`512` / `4k`) |
|---|---|---|---:|---:|---|
| **`B=4` (`4×1c` DP, `R=8`)** | **Pure `bf4` Turbo (`99e9730`)** | `gsm12` | **12/12** | **892.70** | **+27.7% faster** than RTX `699.3` DF2 (`+56.1%` vs `571.9` Plain) |
| **`B=4` (`4×1c` DP, `R=8`)** | Lossless `bf4_bf8` | `gsm12` / `512` | **12/12** / **4/4** | **790.01** / **774.85** | **+13.0% faster** than RTX `699.3` DF2 |
| **`B=4` (`1×4c` TP4 `b4r8`)** | Lossless `bf4_bf8` | `512` / `4k` / `16k` | **4/4** / **4/4** / **4/4** | **659.96** / **557.64** / **209.13** | 100% accurate through `16k` |
| **`B=8` (`2×TP2` DP, `B=4/pair`)** | Lossless `bf4_bf8` | `gsm12` / `512` / `4k` / `16k` | 11/12 / **8/8** / **8/8** / **8/8** | **974.80** / **942.54** / **883.42** / **380.48** | 86.6% (`512`) / 88.2% (`4k`) of RTX `1,088.5` / `1,001.2` |
| **`B=16` (`4×1c` DP + `VER_PREP=1`)** | Lossless `bf4_bf8` | `gsm12` / `512` | **12/12** / **16/16** | **1,577.52** / **1,574.12** | **93.1%** of RTX `1,691.4` DF2 (within 7%) |
| **`B=32` (`1×4c` TP4 Plain)** | Lossless `bf4_bf8` | `gsm12` / `512` / `4k` / `16k` | 11/12 / 15/32 / 16/32 / 29/32 | **996.77** / **1,011.53** / **958.09** / **855.69** | 38.2% of RTX `2,646.7` Plain |

### 3. Prefill (`8k` & `16k`)

| Configuration | Median / Peak (`tok/s`) | Latency | Accuracy & Memory |
|---|---:|---:|---|
| **1-Card `8k` Prefill** (`bf4_bf4` + `DROP_BS=1` + `LoFi`) | **14,873.1 / 14,904.9** | `549.6–550.8 ms` | `top1_eq=True`, GSM-5 **5/5**, `23.96 GB` |
| **1-Card `8k` Prefill** (co-resident `bsfp4` HiFi2) | **12,945.1 / 12,961.3** | `632.8 ms` | `top1_eq=True`, GSM-10 **10/10**, `24.36 GB` |
| **2-Card TP2 `0+3` `8k` Prefill** (4 eth links, co-resident) | **25,136.1 / 25,156.4** | `325.9 ms` | `top1_eq=True`, GSM-10 **10/10** |
| **4-Card TP4 `8k` Prefill** (`linear`, `PFL_AG_BFP8=1 PFL_AG_CPS=8`) | **29,279.6 / 29,315.7** (`29,714` `bf4_bf4`) | `275.7–279.4 ms` | `top1_eq=True`, GSM-10 **10/10**, `26.16 GB/card` |
| **4-Card TP4 `16k` Prefill** (`N=16384`, `CHUNKS=8192`) | **26,115.5 / 26,141.1** | `626.8 ms` | `w_nan=0`, `26.43 GB/card` |

### 4. 2-Card (`Cards 0 + 3`) `8k → 1M (1,048,576)` Context Turbo Ladder

Single-copy `bf4_bf8` MoE + `SharedFusedBF8(HiFi4)` + zero-copy `blk4_bf8` 1M KV (`5.36 GiB/card`) + `bf8` 1M `k_idx` (`0.34 GiB/card`), flat **`23.25 GiB/card`** DRAM across all depths (`-5.45 GiB/card` vs BF16), and **`8/8` verbatim NIAH (`"739418"`)**:

| Context Depth | Cum. Prefill (`tok/s`, Time) | Marg. `8k` Prefill | Plain `M=1` Decode | DFlash2 Verify | DFlash2 `tok/s` (`ms/step`) | NIAH |
|---:|---:|---:|---:|---:|---:|:---:|
| **8k** | **23,463** (`0.35 s`) | `23,463 tok/s` | **60.1 tok/s** (`16.64 ms`) | `21.63 ms` | **229.9** (`24.88 ms`, `AL=5.72`) | PASS |
| **16k** | **19,970** (`0.82 s`) | `17,383 tok/s` | **58.1 tok/s** (`17.20 ms`) | `22.47 ms` | **209.0** (`25.72 ms`, `AL=5.38`) | PASS |
| **32k** | **17,430** (`1.88 s`) | `15,063 tok/s` | **58.0 tok/s** (`17.25 ms`) | `22.72 ms` | **110.9** (`26.22 ms`, `AL=2.91`) | PASS |
| **64k** | **15,479** (`4.23 s`) | `13,425 tok/s` | **57.8 tok/s** (`17.30 ms`) | `23.00 ms` | **187.3** (`26.36 ms`, `AL=4.94`) | PASS |
| **128k** | **14,016** (`9.35 s`) | `12,070 tok/s` | **58.2 tok/s** (`17.19 ms`) | `23.15 ms` | **167.2** (`26.54 ms`, `AL=4.44`) | PASS |
| **256k** | **12,500** (`20.97 s`) | `10,807 tok/s` | **57.9 tok/s** (`17.28 ms`) | `23.50 ms` | **198.9** (`26.86 ms`, `AL=5.34`) | PASS |
| **512k** | **10,902** (`48.09 s`) | `8,928 tok/s` | **56.8 tok/s** (`17.61 ms`) | `24.44 ms` | **162.6** (`27.87 ms`, `AL=4.53`) | PASS |
| **1M (`1,048,576`)** | **9,254** (`113.3 s`) | `7,252 tok/s` | **55.6 tok/s** (`17.98 ms`) | `25.50 ms` | **106.2** (`28.84 ms`, `AL=3.06`) | **PASS (8/8)** |

### 5. Megakernel & Silicon Saturation Milestones

- **Dispatch collapse:** `1,991 → 324` programs/token in production Plain decode; `80 → 1` program in 40L persistent `rt9 + emmv_bf` (`PCC = 1.000000`, `4.828 ms/40L`); all 7 GDN layer stages compiled into 1 single 5-RISC binary (`0x7F`, 64 static disjoint CBs).
- **Direct16c N-major DRAM-MM (`mega_dram_mm_pc.py`):** **`501.2 GB/s`** on 1 card (`gdn_in` `54.46 µs/L`, `PCC = 0.999965`, 101% of rated 496 GB/s usable DRAM) and **`1.900 TB/s`** aggregate on 4-card TP4 (`20.06 µs/L`, `-24.4%` vs `tp4_fast`).
- **`FastRMSNorm32` (`mega_fast_rmsn32.py`):** 1-op 32-core interleaved RMSNorm (`7.37 µs/call`, `3.06×` faster than 1c, `PCC = 0.999951`), slashing `36 → 12` drafter ops (`-0.45 ms/step` live).
- **`pack_d2h_dm.cpp`:** 1-core L1 coalescer (`~0.4 µs`) replacing 2 PCIe D2H reads with 1 (`-0.36 ms/step` live).
- **`HC2 + RingAG4` Dual-NoC Isolation (`Q4_HC2_EDM_ISO=3`):** Eliminated 80 `RingAG4` launches/step and broke sub-9.0 ms 40L verify (`8.93–9.08 ms`, `12/12` GSM-12).

### 6. Precision Budget Findings (What Survives `bf4` vs What Requires `bf8` / `HiFi2+`)

| Component | Safe Precision | Verified Finding |
|---|---|---|
| MoE `gate/up` + `down` (`M=1`, `M=8` `B=1/4`) | **`bfloat4_b` + `LoFi`** | Passes GSM-60 **59/60 (98.3%)** & `8k→64k` NIAH **4/4** (`-14.9%` step time, `-1.85 GB/card`) |
| MoE (`M=32` batched `B=8/16`) | **`bf4_bf8` (`HiFi2`)** | Honest bisect: Pure `bf4` dropped `B=16` from **12/12** (`1,577.5`) to `10/12` (`1,434.6`); keep `bf4_bf8` at `M=32` |
| GDN / PLE Dense + DFlash2 Drafter | **`bfloat4_b` + `LoFi`** | Passes GSM-60 **59/60** & `8k→64k` NIAH **4/4** |
| Hyper-Connections (`hc2`) & Shared Expert | **`bfloat8_b` (`HiFi4`)** | `Q4_HC2_BF4=1` regressed both `AL` (`5.68 → 5.27`) and speed (`9.24 → 9.86 ms`) -> reverted |
| QSA Projections & Long-Context KV Cache | **`bfloat8_b` (`blk4_bf8`)** | Negative test: 4-bit `bfloat4_b` KV failed `8k→64k` NIAH **`0/4`**, dropped `AL`, and saved only `0.19 GB/card` -> reverted |

### 7. 256k Multi-Compaction 24/7 Agentic Payback Simulation (`payback-sim/`)

Simulates 24/7 multi-hour, multi-compaction agentic coding sessions on a 256k context window (`€7,936` 4× p150a rig at `€0.35/kWh`) vs live OpenRouter `qwen/qwen4-35b-a3b` pricing (`€0.02208/1M` fresh in, `€0.001104/1M` cached in, `€0.13248/1M` out, 93.9% cache hit, 169:1 in:out ratio). Baseline scenario (`standard_256k`, 200-day Monte Carlo):

| Rig Topology & Concurrency | Max 256k in VRAM | Output (`M tok/mo`) | Eff. Agg (`tok/s`) | OpenRouter Value (`€/mo`) | Power (`€/mo`) | **Median Payback** |
|---|---:|---:|---:|---:|---:|---:|
| `B=1` (`1×4c TP4` Pure `bf4`) | 16.7 sx | 298.3M | 113.5 | €159.6 | €127.7 | **249.5 mo** |
| `B=4` (`4×1c DP` Pure `bf4`) | 15.1 sx | 905.9M | 344.7 | €484.6 | €229.9 | **31.2 mo** |
| `B=8` (`2×TP2 DP` `bf4_bf8`) | 23.7 sx | 1,396.2M | 531.3 | €746.8 | €242.7 | **15.7 mo** |
| **`B=16` (`2×TP2 DP` `bf4_bf8`, 100% VRAM)** | **23.7 sx** | **2,188.7M** | **832.8** | **€1,170.7** | **€255.5** | **8.7 mo** |
| `B=16` (`4×1c DP` + 32G Host L2 swap) | 5.0 sx (+10.8 L2) | 2,165.0M | 823.9 | €1,158.0 | €255.5 | **8.8 mo** |

*(Heavy-tool scenario `heavy_tool_256k`: `B=16` `2×TP2` drops to **6.3 mo**; heavy-thinking scenario `thinking_256k`: `B=16` `4×1c` is **14.7 mo** / `2×TP2` **15.4 mo**.)*

---

## Repository Layout

```text
qwen4-35b-p150x1-4/
├── README.md
├── port/                    # Full tracked source tree (99e9730 + paged KV & serving fixes)
│   ├── bsfp4/               # Block-scale FP4 & native bf4_bf8 / bf4_bf4 MoE kernels & prefill kernels
│   ├── kernels*/            # Custom Tensix C++ kernels (megakernel, GDN, QSA, HC2, PLE, Router9, DFlash2, paged KV)
│   ├── bench/               # Counted benchmark & accuracy gate scripts
│   ├── fl_*.py, flash_*.py  # 1c / 2c / 4c model runtime, opt-in fl_tp4_fast.py & fl_bf4_mega.py
│   ├── prefix_tree_kv.py    # 1024-token shared paged KV + GDN/PLE prefix tree & CPU unit tests
│   ├── df2_*.py             # DFlash2 M=8 speculative drafter & batched verify engines (incl. Q4_DF2_VER_TOPK)
│   └── mega_*.py            # Persistent megakernel, Direct16c DRAM-MM, FastRMSNorm32, MegaRt9EmmvM8
├── ctx-ladder-and-server/   # Overlay: Phase-4 Turbo Prefill + 1M ladder + OpenAI server (copy over port/ to run)
│   ├── serve_openai_tp2.py  # Unified OpenAI HTTP/SSE server (0.0.0.0:8089, ND=1/2/4, tools/thinking, prefix cache)
│   ├── bench_qsa_sparse_1m.py
│   ├── verify_1m_edge_and_peaked.py
│   ├── fl_gdn_turbo.py, kernels_gdn_pf/, kernels_hc1p/, kernels_hcp/, kernels_ple_pf/, kernels_sh_pf/
│   └── q4_presets.py
├── payback-sim/
│   ├── ep07_payback_sim.py
│   └── ep07_payback_sim_results.json
└── results/
    ├── qwen4-megakernel-report.md
    ├── qwen4-tp4-fast-report-2026-12-12.md
    ├── qwen4-night-report-2026-12-10.md
    ├── qwen4_rtxpro6000_nvfp4_bench_2026-12-10.json
    └── qwen4_rtxpro6000_nvfp4_dflash2_bench_2026-12-10.json
```

---

## Reproducing the Numbers

### 1. Payback Monte Carlo Simulator (runs on any CPU, Python 3.10+, stdlib only)

```bash
python payback-sim/ep07_payback_sim.py
```

Reproduces all three 256k multi-compaction scenarios (`standard_256k`, `heavy_tool_256k`, `thinking_256k`) and regenerates `payback-sim/ep07_payback_sim_results.json`.

### 2. Blackhole Container Environment

Launch inside the pinned TT-Metal image (`ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af`) using its built-in `tt-metal` (`/home/container_app_user/tt-metal`, no C++ rebuild required) with `port/` (or overlaid `port/` + `ctx-ladder-and-server/`) mounted at `/w`, persistent cache at `/out`, and your local Qwen 4 35B-A3B checkpoint + DFlash2 drafter mounted at `/models/qwen4` and `/models/df2`. For a complete copy-paste single-card walkthrough, see **[`README-1CARD.md`](README-1CARD.md)**.

```bash
source /home/container_app_user/tt-metal/python_env/bin/activate
unset WH_ARCH_YAML LD_LIBRARY_PATH

export TT_METAL_HOME=/home/container_app_user/tt-metal
export PYTHONPATH=/w:/home/container_app_user/tt-metal:/home/container_app_user/tt-metal/ttnn
export ARCH_NAME=blackhole
export TT_VISIBLE_DEVICES=0,1,2,3   # or 0 (1c), 0,3 (2c 2-cable pair)
export FLASH_ND=4                   # match card count: 1, 2, or 4
export FLASH_MODEL=/models/qwen4
export DF2_CKPT=/models/df2/model.safetensors
export Q4_CACHE_DIR=/out
export OMP_NUM_THREADS=2            # 2 for DFlash2; 8 for Plain decode / Prefill
```

### 3. Single-Stream & Batched Decode + Accuracy Gates (`port/`)

- **4-Card TP4 DFlash2 Pure `bf4` Turbo (GSM-12 / GSM-60):**
  ```bash
  Q4_TP4_FAST=1 Q4_MEGA_BF4_BF4=1 OMP_NUM_THREADS=2 \
    python /w/run_df2_gsm10.py --n 12     # or --n 60 for full GSM-60 (59/60)
  ```
- **4-Card TP4 DFlash2 Lossless Native `bf4_bf8` (Zero Requant):**
  ```bash
  Q4_TP4_FAST=1 Q4_EMMV_BF_MODE=bf4_bf8 Q4_DENSE_BF4=0 Q4_DENSE_LOFI=0 Q4_EMMV_FID=HiFi2 \
    OMP_NUM_THREADS=2 python /w/run_df2_gsm10.py --n 60
  ```
- **4-Card TP4 Plain Decode & GSM Gate:**
  ```bash
  Q4_TP4_FAST=1 OMP_NUM_THREADS=8 python /w/tp_gsm.py
  ```
- **1-Card Plain Decode & GSM-60 / NIAH Gates:**
  ```bash
  TT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 python /w/bench/gsm_s.py
  TT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 python /w/bench/niah_gate.py
  ```
- **4-Card Batched DFlash2 (`B=4 / B=8 / B=16`) & Plain (`B=32`):**
  ```bash
  # B=4 Pure bf4 Turbo (4x1c, 892.7 tok/s, 12/12 GSM-12)
  Q4_DF2_DRAFTER_BF4=1 Q4_DF2_DFT_FID=lofi Q4_DF2_FAST_RMSN=32c \
    python /w/df2_fast_batch.py

  # B=32 ND=4 Plain (996.8-1,011.5 steady tok/s)
  Q4_TP4_FAST=1 Q4_TP4_BATCH32=1 python /w/tp4_plain_batch.py
  ```
- **Megakernel Silicon Microbenchmarks (`Direct16c` 501 GB/s / 1.90 TB/s, `FastRMSNorm32`, 40L Persistent):**
  ```bash
  TT_VISIBLE_DEVICES=0 python /w/test_pc_dram_mm.py
  TT_VISIBLE_DEVICES=0 python /w/test_fast_rmsn.py
  TT_VISIBLE_DEVICES=0 python /w/test_fast_rmsn64.py
  TT_VISIBLE_DEVICES=0 python /w/test_mega_persistent_40l.py
  ```

### 4. 2-Card 1M Context Ladder & Unified OpenAI HTTP/SSE Server (`ctx-ladder-and-server/`)

Overlay `ctx-ladder-and-server/` on top of `port/` (in a separate working directory or directly over a copy of `port/`), then run on 1, 2 (`TT_VISIBLE_DEVICES=0,3`), or 4 cards:

- **1M-Token `blk4_bf8` Sparse Attention Benchmark & Edge Verification:**
  ```bash
  TT_VISIBLE_DEVICES=0,3 python /w/bench_qsa_sparse_1m.py
  TT_VISIBLE_DEVICES=0,3 python /w/verify_1m_edge_and_peaked.py
  ```
- **Unified OpenAI-Compatible HTTP/SSE Server (`0.0.0.0:8089`, `FLASH_ND=1|2|4`, `bf4`/`bf4_bf8`, auto-sized DRAM KV):**
  ```bash
  TT_VISIBLE_DEVICES=0,3 OMP_NUM_THREADS=2 python /w/serve_openai_tp2.py
  # Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions
  ```
- **CPU Prefix-Tree Unit Tests (no Blackhole hardware required):**
  ```bash
  python port/test_prefix_tree_kv.py
  ```

### 5. Recent Serving, Paged KV & Prefill Updates

- **1024-token Shared Paged KV & Prefix Cache (`Q4_PAGED_LONG=1`, `prefix_tree_kv.py`):** `USE_PT` page-table indirection across all 8 `blk4`/indexer C++ kernels (`kernels/longkv/`, `kernels_idx/`, `kernels_qsa_pf/`) with C++17 `_pt_load` guards when `USE_PT=0`, paired with `PagedPrefixTree` host GDN/PLE checkpoints and shared-safe LRU eviction (`GET /health` exposes `prefix_cache` stats).
- **Deferred Auto-DRAM KV Sizing (`alloc_long_kv`, `compute_auto_max_ctx`):** Allocates KV + indexer stores after weights and traces are sized (`SERVE_MAX_CTX=auto`), filling available DRAM up to `SERVE_DRAM_HEADROOM_GB`.
- **DFlash2 Speculative Creative Sampling (`Q4_DF2_VER_TOPK=32`):** Opt-in on-card multi-row top-K in `DF2Verify` enables speculative rejection sampling (`temperature > 0.05` / `repetition_penalty != 1.0`) without dropping back to `M=1` decode, while `Q4_LMH_TOPK > 0` skips the `ND=1` `DEMB_OUT` scalar copy.
- **OpenAI Server Upgrades (`serve_openai_tp2.py`):** OpenAI `tools` / `tool_calls` / `role: "tool"` / `tool_choice` formatting, `reasoning_effort` & `preserve_thinking` / `enable_thinking`, turn-boundary stripping (`<|im_end|>`, `<|endoftext|>`, `<|im_start|>`) while preserving `<think>` and `<tool_call>` tags, `PREFILL_BUCKETS` pre-trace warmup, and `cancel_ev` prefill cancellation.
- **Prefill & Long-Context Stability Fixes:** Clamped GDN prefill sub-chunk slices to `min(gmax, C - st)` when `C` is not a multiple of 2048; `start == 0` cache guard + `start > 0` deallocation in `_rope_bufs` and `brope`; `Q4_LONG_IDX_SP2=0` default to prevent `>16k` multi-request `all_gather_async` deadlocks; unconditional `pos_all` read before `p_loc < 64` in `qsa_sparse_gather_blk4_dm.cpp`; and full Phase-4 Turbo Prefill wiring in `ctx-ladder-and-server/`.

---

## Licence

Apache-2.0 (see repository root `LICENSE`). Third-party kernel/runtime notices are preserved in source headers.
