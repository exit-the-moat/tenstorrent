# Qwen-Image 2.1 (7.1B Single-Stream DiT) on 1–4 Tenstorrent p150a

Unified text-to-image and multi-reference image editing (up to 10 reference stills) with **Qwen-Image 2.1 Full (40 steps)** and **Official Turbo (8 steps)** (`Qwen/Qwen-Image-2.1-Turbo`) on 1, 2, or 4 Tenstorrent p150a (Blackhole) cards — running directly on the stock `tt-metal` serving container with standalone Python + 110-core `ttnn.generic_op` C++ Tensix kernels (zero `tt-metal` core patches required).

- **1080p Official Turbo (`8` steps, `SP=4`, incl. TE + PNG save):** **`2.930 s`** (**`1,100 img/h`** single-stream)
- **1080p Full (`40` steps, `SP=4`, incl. TE + PNG save):** **`9.935 s`** (**`349 img/h`**)
- **1440p (`2560×1440`, `SP=4`, incl. TE + PNG save):** **`6.247 s`** Turbo / **`21.449 s`** Full
- **Unified Multi-Reference Edit (`SP=4`, 1 / 3 / 10 refs, frozen `causal_condition` K/V prefix vault + `0.5 s` on-card VAE encoder):** **`10.31 s` / `6.92 s` / `18.33 s`** Turbo (`c10` = `41,149` cached prefix tokens)
- **4-Card Cluster Burst (`DP=4`, sustained `4×1c`, incl. TE + PNG save):** **`1,884 img/h`** Turbo / **`495 img/h`** Full

Every number below comes from the counted proof logs in [`results/`](results/).

Episode 8 of the [Exit the Moat](https://www.youtube.com/@ExitTheMoat) channel ([Video](https://youtu.be/dlS7Ee4zTN4) · [Companion Music Video](https://youtu.be/yGxUOM6HSn0) · [Short](https://youtube.com/shorts/1ZSs54Ra5aE)). Not affiliated with or endorsed by Tenstorrent or Qwen.

## Weights & Licence

**No model weights, checkpoints, or converted caches are included in this repository.**

- Obtain `Qwen/Qwen-Image-2.1` and `Qwen/Qwen-Image-2.1-Turbo` directly from Hugging Face under their Apache-2.0 / upstream licences. Converted BFP8 weight caches are built locally on first run.
- All code and custom Tensix kernels in this folder are released under Apache-2.0 (see [`../LICENSE`](../LICENSE)).

## What you need (pinned versions)

| Component | Version / Pin |
|---|---|
| Hardware | 1, 2, or 4 Tenstorrent p150a (Blackhole, 110 Tensix cores @ 1.35 GHz, 32 GB GDDR6/card) |
| Interconnect (`SP=2` / `SP=4`) | Pair `0,3`: 2× QSFP-DD (4 links, [`mgd/mgd_1x2_2cable.textproto`](mgd/mgd_1x2_2cable.textproto)); pair `1,2`: 1× QSFP-DD (2 links, [`mgd/p150_x2_1cable_mesh_graph_descriptor.textproto`](mgd/p150_x2_1cable_mesh_graph_descriptor.textproto)); 4-card ring: [`mgd/mgd_1x4_ring_relaxed.textproto`](mgd/mgd_1x4_ring_relaxed.textproto) |
| Driver (`tt-kmd`) | `2.11.0` |
| Firmware | `19.15.0` |
| Container image | `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af` |
| Source commit | `14026b8` (exported cleanly in [`src/`](src/)) |
| Run dates | **29 Nov – 11 Dec 2026** |

## What we measured

All timings include on-card text encoding (`--enc card`), DiT denoising, VAE decode, and lossless PNG save (`compress_level=1`) unless noted.

### Single-stream latency & throughput (`1080p`, `1440p`, and Multi-Ref Edit)

| Mode / Cards | Resolution | Model | Steps | Mean Total (s) | Mean s/step | VAE + Save (s) | Warm Throughput | Proof |
|---|---|---|---:|---:|---:|---:|---:|---|
| Baseline Ref (`1c` BF8/LoFi) | `1920×1088` | Full | 40 | `29.623` | `0.6746` | `2.409` | `116.6 img/h` | [`qi21-overnight-report-2026-12-11.md`](results/qi21-overnight-report-2026-12-11.md) |
| **Opt `1c`** | `1920×1088` | Full | 40 | **`27.357`** | `0.6430` | `1.402` | `129.9 img/h` | `results/queue.jsonl` |
| **Opt `sp2 (1,2)` / `(0,3)`** | `1920×1088` | Full | 40 | **`15.860`** / `16.034` | `0.3559` | `1.333` | `221.9 img/h` | `results/queue.jsonl` |
| **Opt `sp4 (0,3,1,2)`** | `1920×1088` | Full | 40 | **`9.935`** | **`0.2206`** | **`0.780`** | **`349.4 img/h`** | `results/queue.jsonl` |
| Baseline HiFi / LoFi (`1c`) | `1920×1088` | Turbo | 8 | `12.596` / `8.287` | `0.9925` / `0.6320` | `3.153` / `2.505` | — | `results/runs.jsonl` |
| **Opt `1c`** | `1920×1088` | Turbo | 8 | **`7.061`** | `0.6809` | `1.378` | `486.1 img/h` | `results/queue.jsonl` |
| **Opt `sp2 (1,2)` / `(0,3)`** | `1920×1088` | Turbo | 8 | **`4.519`** / `4.522` | `0.3643` | `1.317` | `739.2 img/h` | `results/queue.jsonl` |
| **Opt `sp4 (0,3,1,2)`** | `1920×1088` | Turbo | 8 | **`2.930`** | **`0.2276`** | **`0.779`** | **`1,099.9 img/h`** | `results/queue.jsonl` |
| **Opt `sp4 (0,3,1,2)`** | `2560×1440` | Full | 40 | **`21.449`** | `0.4872` | `1.615` | `163.9 img/h` | `results/queue.jsonl` |
| **Opt `sp4 (0,3,1,2)`** | `2560×1440` | Turbo | 8 | **`6.247`** | `0.5390` | `1.582` | `534.8 img/h` | `results/queue.jsonl` |
| **Edit `sp4` (`e1` / `c3` / `c10`)** | `1920×1088` | Full | 40 | `41.05*` / **`15.31`** / **`37.80`** | `0.242` / `0.291` / `0.611` | `~1.0` | `114.1 img/h` | `results/runs.jsonl` |
| **Edit `sp4` (`e1` / `c3` / `c10`)** | `1920×1088` | Turbo | 8 | **`10.31*`** / **`6.92`** / **`18.33`** | `0.257` / `0.321` / `0.576` | `~1.0` | `298.4 img/h` | `results/runs.jsonl` |

\* `e1` runs first in the edit queue and includes one-time first-run VAE compile (`~6 s` Turbo, `~29 s` Full).

### Sustained 4-card cluster bursts (`1080p`, `--warm`, incl. TE + PNG save)

| Mode | Model | Workers × Cards | Steady-State Aggregate | Mean Total / Job | Proof |
|---|---|---|---:|---:|---|
| `dp2 (0,3)` | Full / Turbo | `2 × 1c` | `244.0` / `927.3 img/h` | `29.15 s` / `7.41 s` | `results/logs/dp2_cert_*.log` |
| `dp2sp2 (0,3 + 1,2)` | Full / Turbo | `2 × 2c` | `438.9` / `1,462.7 img/h` | `16.03 s` / `4.56 s` | `results/logs/dp2sp2_cert_*.log` |
| **`dp4 (0,1,2,3)`** | **Full / Turbo** | **`4 × 1c`** | **`495.4` / `1,883.6 img/h`** | `28.70 s` / `7.28 s` | `results/logs/dp4_cert_*.log` |

### Key engineering findings & rejected levers

1. **The 300 W Doppler board-power wall (1 card):** Sustained single-card 1080p runs stay thermally cool (`77.8 °C` ASIC vs `90 °C` thermal limit) yet hit `305.7 W` mean (`396 W` peak) board input power, causing the Doppler power arbiter to pull `aiclk` down to `1,102 MHz` (`-18%`). Splitting across 4 cards (`SP=4`) resolves the power bottleneck and scales smoothly (`27.36 s → 9.94 s` Full; `7.06 s → 2.93 s` Turbo).
2. **`SP=4` ring routing fix:** Locking `QI21_SP_TOPOLOGY=linear` (`FabricConfig.FABRIC_1D` + `ttnn.Topology.Linear`) on the 4-card ring MGD fixes `Could not find any forwarding direction from src (M0, D0) to dst (M0, D3)`.
3. **`pack_kv=False` + 110-core `HiFi2` FA tiling + `compress_level=1`:** Disabling KV packing wins across `1c`, `SP=2`, and `SP=4`; lossless PNG `compress_level=1` cuts `~1.0–1.1 s` per image.
4. **Unified 1–10 Reference Editing:** Runs the vision tower + on-card VAE encoder (`14–34 s CPU → 0.5 s` on card) once to build a frozen `causal_condition` K/V prefix vault (up to `41,149` tokens for 10 references); denoising only updates the `8,160` target tokens each step.
5. **Rejected — Block-Sparse FlashAttention (`fa_sparse=0.35`/`0.50`) at 1080p:** At 1080p there are only `63` key blocks, clamped to `32` kept (`~50%` dropped). Visual gating caught duplicated `"EXIT THE MOAT"` text and a hallucinated knit beanie (`PSNR = 16.71–23.94 dB`). Kept **dense (`fa_sparse=0.0`)** everywhere.
6. **Rejected — Mixed-fidelity `HiFi2_QK`:** Dropped mid-step DiT PCC to `0.997565` (`< 0.998` gate). Turbo stays on full `HiFi2` FA (`DiT PCC = 0.9980–0.9996`).

## Reproduce

Adjust the paths in [`scripts/run.sh`](scripts/run.sh) and [`scripts/qi21_fast.sh`](scripts/qi21_fast.sh) to point at your local Hugging Face cache, work directory, and `mgd/*.textproto` files:

```bash
# 1080p Official Turbo on 4 cards (SP=4, ~2.93 s/img saved to PNG)
scripts/qi21_fast.sh --model turbo --mode sp4 --cards 0,3,1,2 --res 1920x1088 --prompts moat,keyart,portrait --seeds 0,1

# 1080p Full (40 steps) on 4 cards (SP=4, ~9.94 s/img)
scripts/qi21_fast.sh --model full --mode sp4 --cards 0,3,1,2 --res 1920x1088 --prompts moat,keyart,portrait --seeds 0,1

# 1440p Official Turbo on 4 cards (SP=4, ~6.25 s/img)
scripts/qi21_fast.sh --model turbo --mode sp4 --cards 0,3,1,2 --res 2560x1440 --prompts moat --seeds 2

# 4-Card Data-Parallel burst (DP=4, ~1,884 img/h Turbo / ~495 img/h Full)
scripts/qi21_fast.sh --model turbo --mode dp4 --cards 0,1,2,3 --res 1920x1088 --prompts moat,keyart,portrait --seeds 0,1,2,3
```
