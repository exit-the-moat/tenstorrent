# MiniMax-H3-Image (50B DiT + 32B Qwen3-VL) on 1–4 Tenstorrent p150a

Native **16.8-megapixel** (`4736×3552` T2I and `4096×4096` multi-reference image editing) and **`2048×2048`** 6-step distilled image generation with **MiniMax-H3-Image** ([MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)) on 1, 2, or 4 Tenstorrent p150a (Blackhole) cards.

Built directly on top of the custom 110-core Blackhole `tt-metal` kernels from Episode 7 ([`../minimax-h3-p150x1-2/`](../minimax-h3-p150x1-2)), adding the 50-block `minimax_h3_image` DiT module, a `13B → 43.7 MB` precomputed 7-point AdaLN modulation LUT, an on-device 24-channel `proj_in` + 4-card Mesh-SPMD 2D ViT Image VAE (`85×` smaller PCIe upload, `2.16 s` @ 16.8 MP), a 4-card `TP=4` Qwen3-VL-32B text encoder (`119 ms` warm, `6.5 GB/card`), a persistent warm engine (`h3img_engine.py`), opt-in `bfloat4_b` FFN (`21.4 GB/card` full pipeline resident), and visually gated opt-in 16 MP Block-Sparse FlashAttention (`0.35`):

- **16.8 MP T2I (`4736×3552`, `SP=4` Dense `bf8`):** **`9.223 s`** DiT (`7.23×` vs stock 1c) · **`12.40 s`** in-mem / **`13.65 s`** PNG
- **16.8 MP T2I (`4736×3552`, `SP=4` opt-in Sparse FA `0.35`):** **`7.928 s`** DiT (`8.41×`) · **`11.09 s`** in-mem / **`12.35 s`** PNG
- **`2048×2048` T2I (`SP=4` Dense `bf8`):** **`2.236 s`** DiT (`5.03×`) · **`3.18 s`** in-mem / **`3.52 s`** PNG (`3.45 s` w/ opt-in `bf4` FFN)
- **16.8 MP Multi-Ref Edit (`4096×4096`, `SP=4` Dense / Sparse `0.35`):** **`11.334 s`** / **`10.382 s`** DiT · **`15.24 s`** / **`14.22 s`** in-mem
- **4-Card Cluster Burst (`DP=4`, pre-encoded prompts):** **`2,190 img/h`** (`2,092` PNG) @ `2048²` · **`451 img/h`** (`432` PNG) @ `16.8 MP`
- **Zero-Waste Step-2 Clean-Jump Previews (`33%` DiT compute):** **`0.74 s`** @ `2048²` · **`2.98 s`** @ `16.8 MP` T2I · **`3.69 s`** @ `16.8 MP` Edit

Every number below comes from the counted JSON proofs and logs in [`results/`](results/).

Episode 8 of the [Exit the Moat](https://www.youtube.com/@ExitTheMoat) channel ([Video](https://youtu.be/dlS7Ee4zTN4) · [Companion Music Video](https://youtu.be/yGxUOM6HSn0) · [Short](https://youtube.com/shorts/1ZSs54Ra5aE)). Not affiliated with or endorsed by Tenstorrent or MiniMax.

## Weights & Licence

**No model weights, checkpoints, or converted caches are included in this repository.**

- **MiniMax-H3-Image** (`MiniMaxAI/MiniMax-H3-Image`) requires **MiniMax's own authorization / licence** before use. Obtain weights directly from MiniMax / Hugging Face under their terms.
- Its `text_encoder` (Qwen3-VL-32B) is bit-identical (matching SHA-256) to `MiniMaxAI/MiniMax-H3/text_encoder` and can be symlinked directly to avoid duplicating `67 GB`.
- Do not redistribute converted weights. Label every published output clearly as AI-generated, and do not use outputs to train other models.
- All code and patches in this folder are released under Apache-2.0 (see [`../LICENSE`](../LICENSE)).

## What you need (pinned versions)

| Component | Version / Pin |
|---|---|
| Hardware | 1, 2, or 4 Tenstorrent p150a (Blackhole, 110 Tensix cores @ 1.35 GHz, 32 GB GDDR6/card) |
| Interconnect (`SP=2` / `SP=4`) | Pair `0,3`: [`mgd/mgd_1x2_2cable.textproto`](mgd/mgd_1x2_2cable.textproto) (4 links); pair `1,2`: [`mgd/p150_x2_1cable_mesh_graph_descriptor.textproto`](mgd/p150_x2_1cable_mesh_graph_descriptor.textproto) (2 links); 4-card ring: [`mgd/mgd_1x4_ring_relaxed.textproto`](mgd/mgd_1x4_ring_relaxed.textproto) with `FabricConfig.FABRIC_1D` + `Topology.Linear` |
| Driver (`tt-kmd`) | `2.11.0` |
| Firmware | `19.15.0` |
| Container image | `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af` |
| `tt-metal` patches | Apply [`../minimax-h3-p150x1-2/patches/000*.patch`](../minimax-h3-p150x1-2/patches/) first, then [`patches/0001-h3-image-transformer.patch`](patches/0001-h3-image-transformer.patch) and [`patches/0002-ccl-manager-reduce-scatter-return.patch`](patches/0002-ccl-manager-reduce-scatter-return.patch) |
| Run dates | **14 Dec 2026** |

## What we measured

### Master speed scoreboard (warm persistent engine: DiT + Refiner + Mesh-SPMD 2D ViT VAE)

| Topology / Mode | `2048²` DiT | `2048²` Total (in-mem / PNG) | `16.8 MP` T2I DiT | `16.8 MP` Total (in-mem / PNG) | `16.8 MP` Edit DiT | `16.8 MP` Edit Total (in-mem / PNG) | Cluster Throughput (`2048²` / `16.8 MP` PNG) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock `1c` Baseline** (`HiFi2`, stock `joint_sdpa`) | `11.26 s` | — | `66.68 s` | — | `~81 s` | — | — |
| **`1c` Turbo v1** (fused heads/RMS + `h3_fa_bf8` `LoFi`) | `5.86 s` | — | `30.89 s` | — | `37.24 s` | — | — |
| **`1c` Turbo v4 Dense `bf8`** | `5.45 s` | `6.46 s` / `6.75 s` | `29.20 s` | `32.23 s` / `33.50 s` | `35.23 s` | `39.50 s` / `40.81 s` | `533` / `107 img/h` |
| **`SP=2 (0,3)` Turbo v4 Dense** | `3.17 s` | `4.22 s` / `4.56 s` | `15.19 s` | `18.74 s` / `20.02 s` | `18.75 s` | `22.74 s` / `24.06 s` | `789` / `180 img/h` |
| **`SP=4 (0,3,1,2)` Dense (Default)** | **`2.236 s`** (`5.03×`) | **`3.18 s`** / `3.52 s` | **`9.223 s`** (`7.23×`) | **`12.40 s`** / `13.65 s` | **`11.334 s`** | **`15.24 s`** / `16.37 s` | `1,023` / `264 img/h` |
| **`SP=4` Opt-In `bf4` FFN** (`-6.3 GB/card`) | **`2.177 s`** (`5.17×`) | **`3.14 s`** / `3.45 s` | `9.127 s` (`7.31×`) | `12.30 s` / `13.56 s` | `11.181 s` | `15.09 s` / `16.21 s` | `1,043` / `265 img/h` |
| **`SP=4` Opt-In Sparse FA `0.35`** (16 MP) | — | — | **`7.928 s`** (`8.41×`) | **`11.09 s`** / `12.35 s` | **`10.382 s`** | **`14.22 s`** / `15.33 s` | `—` / `292 img/h` |
| **`DP2×SP2` Dense** (8 img/res burst) | `3.25 s/pair` | `4.57 s` / `4.89 s` | `15.42 s/pair` | `19.48 s` / `20.75 s` | — | — | `1,472` / `347 img/h` |
| **`DP=4 (4×1c)` Dense** (16 img/res burst) | `5.43 s/card` | `6.58 s` / `6.88 s` | `28.60 s/card` | `31.94 s` / `33.31 s` | — | — | **`2,092`** / **`432 img/h`** |
| *Published Ref: 4× H200 (vLLM-Omni, HF card)* | *`0.88 s` (E2E)* | *`0.88 s`* | *`3.84 s` (E2E)* | *`3.84 s`* | — | — | *~3.2–3.6× faster latency @ ~10× hardware cost* |

Add **`0.119 s` (119 ms)** for warm 4-card `TeTP4` Qwen3-VL-32B text encoding (`PCC = 0.999994`, `6.5 GB/card`). With opt-in `bfloat4_b` FFN (`13.7 GB/card`), the entire **82B pipeline** (`TeTP4 6.5 GB + DiT 13.7 GB + Refiner 0.8 GB + 2D ViT VAE 0.43 GB = 21.4 GB/card`) stays resident simultaneously inside each card's `32 GB` GDDR6.

### Three memory shortcuts & honest negative results

1. **Collapse `13B` AdaLN → `43.7 MB` LUT (`pylib/h3img_adaln_cache.py`):** Precomputes all `7 × 2 × 50` fixed-schedule modulation vectors once (`58 s` CPU overhead → **`0.0 s`**).
2. **`85×` smaller VAE upload + 4-card Mesh-SPMD tiles (`pylib/h3img_vae_tt.py`):** Moves 24-ch `proj_in` onto the card (`604 MB fp32 → 7 MB bf16` over PCIe) and shards tiles across all 4 cards (`2.16 s` @ 16.8 MP, `PCC = 0.999549`, zero seams).
3. **4-card `TP=4` Qwen3-VL-32B (`pylib/h3img_te_tp4.py` + `patches/0002`):** Fixes the missing `return` in `CCLManager.reduce_scatter_persistent_buffer` (`models/tt_dit/parallel/manager.py`), accelerating warm encoding `16×` (`1.9 s → 119 ms`).
4. **Why 16 MP Block-Sparse FA `0.35` passed here (unlike QI2.1 at 1080p):** At `16.8 MP` (`16,428` visual tokens = `131` key blocks of 128), `35%` still preserves `~5,900` visual tokens (more than a full `2048²` image) plus `100%` of text & reference tokens. Kept strictly opt-in (`H3_SDPA_SPARSE=0` default).
5. **Three rejected H3 levers (kept OFF):**
   - Residual-norm block skipping: failed visual gate (blurry/washed output).
   - Interleaved `KV` all-gather (`235 MB/block`): regressed `SP=4` latency (`9.22 s → 9.40 s`).
   - TT-Metal Trace Replay: `100.00 dB` bit-exact, but host dispatch is only `~14 ms/step`, so wall-clock moved only `0.1–0.7%` (`9.22 s → 9.21 s`).

### Accuracy gates (vs CPU FP32 reference)

- **2D ViT Image VAE decoder (Card 0, `bf8`, `LoFi`):** `PCC = 0.999549`
- **4-card `TeTP4` Qwen3-VL-32B (`hidden_states[50]`):** `PCC = 0.999994`
- **DiT Step-0 velocity (`512×512`) — Turbo v4 Default / opt-in `bf4` FFN:** `PCC = 0.997519` / `0.991421`
- **Cross-card `DP=4` & Trace Replay parity:** `100.00 dB` (`max_abs = 0.0`)

## Reproduce

### 1. Apply the `tt-metal` patches

Clone `tt-metal` at `de59f8a658b1`, apply the 7 Episode 7 MiniMax-H3 kernel patches, then apply the 2 Episode 8 patches:

```bash
git clone https://github.com/tenstorrent/tt-metal.git
cd tt-metal
git checkout de59f8a658b1
git apply /path/to/minimax-h3-p150x1-2/patches/000*.patch
git apply /path/to/minimax-h3-image-p150x1-4/patches/000*.patch
```

### 2. Precompute the 43.7 MB AdaLN LUT & prepare prompt bundles

Adjust directory paths in `scripts/run_card.sh`, `scripts/run_mesh.sh`, and `scripts/h3img_fast.sh` to match your local model and cache roots:

```bash
# Precompute 7-point AdaLN modulation LUT (43.7 MB) once
python3 pylib/h3img_adaln_cache.py

# Prepare a 16.8 MP T2I or Edit prompt bundle (on-card TE + ViT + Venc)
scripts/run_card.sh 0 /work/pylib/h3img_prep.py prep \
  --prompt "Artisan sourdough loaf on a weathered oak table..." \
  --width 4736 --height 3552 --seed 42 --out /path/to/work/b_t2i_16mp.pt
```

### 3. Run persistent 4-card `SP=4` engine (Dense default, opt-in `bf4` FFN, or opt-in 16 MP Sparse `0.35`)

```bash
# 4-card SP=4 Dense default (~12.40 s in-mem / 13.65 s PNG @ 16.8 MP)
scripts/run_mesh.sh 0,3,1,2 /work/pylib/h3img_engine.py sp4_dense \
  --bundles /path/to/work/b_t2i_2048.pt,/path/to/work/b_t2i_16mp.pt \
  --out-dir /path/to/out/sp4_dense --warm 1 --repeats 2

# 4-card SP=4 Opt-In BF4 FFN (-6.3 GB/card VRAM, 21.4 GB full pipeline resident)
H3_FFN_WDTYPE=bf4 scripts/run_mesh.sh 0,3,1,2 /work/pylib/h3img_engine.py sp4_bf4 \
  --bundles /path/to/work/b_t2i_2048.pt,/path/to/work/b_t2i_16mp.pt \
  --out-dir /path/to/out/sp4_bf4 --warm 1 --repeats 2

# 4-card SP=4 Opt-In 16 MP Block-Sparse FA 0.35 (~7.93 s DiT / 11.09 s in-mem)
H3_SDPA_SPARSE=0.35 H3_SDPA_SPARSE_MODE=col2 scripts/run_mesh.sh 0,3,1,2 /work/pylib/h3img_engine.py sp4_sparse35 \
  --bundles /path/to/work/b_t2i_16mp.pt \
  --out-dir /path/to/out/sp4_sparse35 --warm 1 --repeats 2
```
