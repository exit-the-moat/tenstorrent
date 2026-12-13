# MiniMax H3 (33B Audio-Video DiT) on 1 or 2 Tenstorrent p150a

Generate 5.2-second 768p clips (`768x1344`, 124 frames at 24 fps) with 32 kHz stereo audio from text (`T2VA`),
first/last keyframes (`FL2VA`), or multi-image references (`Ref2VA`) using MiniMax's 33B single-stream Omni-Transformer
([MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)) on one or two Tenstorrent p150a (Blackhole) cards.

The 50-block DiT (20B core in BFP8 + 13B AdaLN tables computed per-timestep on the host), the 36-layer ViT video VAE
decoder, the Qwen3-VL-32B text encoder (layers 0..49), the vision tower, the reference VAE encoder, and the 2-block
token refiner all run on the cards. On two p150a cards connected by direct Ethernet links (`SP=2`) with custom BF8
FlashAttention, fused non-SDPA Tensix kernels, rectangular Ref2VA J-row sharding, and zero-CCL 2-card parallel VAE
decode:

- **2-card SP=2 Ref2VA (4 refs, 4-step Turbo):** **4.7–6.0 min** end-to-end (**4.9 min median** across 6 certified clips)
- **2-card SP=2 Ref2VA (4 refs, 50-step Regular + dynamic block-sparse 0.35):** **13.7–14.0 min** (`c16` / `c36`; `12.2 min` on `c39`)
- **2-card parallel Fast VAE decode (`bf8`, LoFi, batch 4):** **15.8 s** (vs 56.9 s 1-card bf16)

Every number below comes from the certified `.run.json` files and the 1-card bring-up log in [`results/`](results/).

Episode 7 of the [Exit the Moat](https://www.youtube.com/@ExitTheMoat) channel. Not affiliated with or endorsed by
Tenstorrent or MiniMax.

## Weights & Licence

**No model weights, checkpoints, or converted caches are included in this repository.**

- **MiniMax H3** (`MiniMaxAI/MiniMax-H3`, rev `12253298`) requires **MiniMax's own authorization / license** before
  use. Obtain weights directly from MiniMax / Hugging Face under their terms.
- **4-step Turbo LoRAs** (`lightx2v/Minimax-h3-Turbo`, rev `ff0edf44`: `minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors`
  and `minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors`) are governed by the H3 community license terms.
- Do not redistribute converted weights. Label every published output clearly as AI-generated, and do not use outputs to
  train other models.
- The code and patches in this folder are released under Apache-2.0 (see repository [`../LICENSE`](../LICENSE)).

## What you need (pinned versions)

| Component | Version / Pin |
|---|---|
| Hardware | 1 or 2 Tenstorrent p150a (Blackhole); 2× QSFP-DD cables (4 links) for 2-card `SP=2` |
| Driver (`tt-kmd`) | `2.11.0` |
| Firmware | `19.15.0` |
| Container image | `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af` |
| `tt-metal` base | `de59f8a658b1` (branch `ep6/h3` branched from `c7293a4d7340d18185c5bfccd85595ed5a0ba7d5`; all 7 patches add new files under `models/tt_dit/models/transformers/minimax_h3/` only, so they apply cleanly to either base) |
| Certified commits | `b08ab2e35bb3eefa1912433a89038d15ff2675f9` (patches `0001`–`0006`: SP=2 + custom `h3_fa_bf8` + Ref2VA J-sharding)<br>`78792d1d2b37a3af660fc0b25b8761cd51d7a23c` (patches `0001`–`0007`: adds opt-in `h3_fa_bf8_sparse` + 110-core `h3_pool128`) |
| Host Python venv | PyTorch 2.15 (CPU), `diffusers` 0.43, `transformers` 5.24 |
| Run dates | **29 Nov – 10 Dec 2026** |

## What we measured

All clips are `768x1344`, 124 frames (5.2 s at 24 fps) + 32 kHz stereo audio.

### Optimization ladder (1-card baseline -> 2-card SP=2)

| Configuration | Cards | Steps | DiT Loop | VAE Decode | End-to-End | Source |
|---|---|---|---|---|---|---|
| 1-card T2VA baseline (`bf8`, HiFi2, `k256`) | 1 | 49 | 2,048 s (41.1 s/step) | 56.9 s (bf16) | ~38 min | [`minimax-h3-p150a-2026-11-29.md`](results/minimax-h3-p150a-2026-11-29.md) |
| 1-card T2VA **P1** (`k512`, LoFi matmuls, step tables) | 1 | 49 | 1,820 s (36.8 s/step) | 56.9 s (bf16) | ~34 min | [`minimax-h3-p150a-2026-11-29.md`](results/minimax-h3-p150a-2026-11-29.md) |
| 1-card T2VA **P2** (`P1 + bf8 q/k/v + LoFi SDPA`) | 1 | 49 | 1,527 s (28.4 s/step) | 53 s (bf16) | ~29 min | [`minimax-h3-p150a-2026-11-29.md`](results/minimax-h3-p150a-2026-11-29.md) |
| 1-card T2VA **Turbo4** (4-step LoRA, shift 6/3) | 1 | 4 | 113 s (28.3 s/step) | 56 s (bf16) | ~5 min | [`minimax-h3-p150a-2026-11-29.md`](results/minimax-h3-p150a-2026-11-29.md) |
| 1-card Ref2VA (3 refs @768, **P3**) | 1 | 49 | 1,741 s (35.5 s/step) | 55 s (bf16) | ~33 min | [`minimax-h3-p150a-2026-11-29.md`](results/minimax-h3-p150a-2026-11-29.md) |
| 1-card Ref2VA (3 refs @768, **Turbo4**) | 1 | 4 | 142 s (35.5 s/step) | 55 s (bf16) | ~8 min | [`minimax-h3-p150a-2026-11-29.md`](results/minimax-h3-p150a-2026-11-29.md) |
| **2-card SP=2 Ref2VA (4 refs, Turbo4)** | 2 | 4 (5-pt) | **136–171 s** | **15.8 s** (55–62 s incl. load+mux) | **4.7–6.0 min (4.9 min median)** | `results/c*_turbo4.run.json` |
| **2-card SP=2 Ref2VA (4 refs, Full 50-step + Sparse 0.35)** | 2 | 49 (50-pt) | **575–619 s** | **15.8 s** (54–66 s incl. load+mux) | **13.7–14.0 min** (`12.2 min` on `c39`) | `results/c*_full50.run.json` |

### Certified 2-card SP=2 Ref2VA proof runs (`results/*.run.json`, 10 Dec 2026)

Every clip below used 4 reference images (`768x1344`, 124 frames), custom BF8 FlashAttention (`h3_fa_bf8` /
`h3_fa_bf8_sparse`), fused non-SDPA kernels, rectangular J-row sharding (`H3_SP_SHARD_J=auto`), and 2-card parallel
Fast VAE (`--fast --batch 4 --fidelity lofi`):

| Clip | Mode | Commit | Prep | Tables | DiT Loop | VAE + Mux | Total |
|---|---|---|---:|---:|---:|---:|---:|
| [`c16_cut_s0_turbo4.run.json`](results/c16_cut_s0_turbo4.run.json) | Ref2VA Turbo4 SP=2 | `b08ab2e35` | 76 s | 15 s | 137 s | 55 s | **283 s (4.7 min)** |
| [`c03_cut_s1_turbo4.run.json`](results/c03_cut_s1_turbo4.run.json) | Ref2VA Turbo4 SP=2 | `b08ab2e35` | 83 s | 15 s | 140 s | 55 s | **293 s (4.9 min)** |
| [`c13_cut_s0_turbo4.run.json`](results/c13_cut_s0_turbo4.run.json) | Ref2VA Turbo4 SP=2 | `b08ab2e35` | 73 s | 15 s | 152 s | 55 s | **295 s (4.9 min)** |
| [`c27_cut_s1_turbo4.run.json`](results/c27_cut_s1_turbo4.run.json) | Ref2VA Turbo4 SP=2 | `b08ab2e35` | 82 s | 18 s | 136 s | 62 s | **298 s (5.0 min)** |
| [`c36_cut_s0_turbo4.run.json`](results/c36_cut_s0_turbo4.run.json) | Ref2VA Turbo4 SP=2 | `b08ab2e35` | 126 s | 16 s | 148 s | 55 s | **345 s (5.8 min)** |
| [`c39_cut_s2_turbo4.run.json`](results/c39_cut_s2_turbo4.run.json) | Ref2VA Turbo4 SP=2 | `b08ab2e35` | 107 s | 21 s | 171 s | 61 s | **360 s (6.0 min)** |
| [`c16_cut_s0_full50.run.json`](results/c16_cut_s0_full50.run.json) | Ref2VA Full50 SP=2 Sparse35 | `78792d1d2` | 142 s | 39 s | 577 s | 66 s | **824 s (13.7 min)** |
| [`c36_cut_s0_full50.run.json`](results/c36_cut_s0_full50.run.json) | Ref2VA Full50 SP=2 Sparse35 | `78792d1d2` | 126 s | 35 s | 619 s | 58 s | **838 s (14.0 min)** |
| [`c39_cut_s2_full50.run.json`](results/c39_cut_s2_full50.run.json) | Ref2VA Full50 SP=2 Sparse35 | `78792d1d2` | 82 s | 22 s | 575 s | 54 s | **733 s (12.2 min)** |

### Accuracy gates (vs CPU FP32 reference)

- Joint SDPA padding (non-tile-aligned `N` and `L`): **PCC 0.9997**
- DiT per-block vs CPU FP32 (`256x448`, 124 f, step 0): video rows **0.9990 – 0.99999**, J rows **>= 0.99996**
- Step-0 velocity PCC vs CPU FP32 (FL2VA): video **0.9994**, audio **0.9974**
- Qwen3-VL-32B card text encoder (`hidden_states[50]`, bf8): **PCC 0.999994**
- ViT VAE decoder (single tile vs CPU FP32): **PCC 0.99997**
- Reference VAE encoder on card (`h3_venc_tt.py`, 256 px tiles vs CPU FP32): **PCC 0.99991 – 0.99996**

## Reproduce

### 1. Apply the tt-metal patches

Clone `tt-metal` at `de59f8a658b1` (matching the serving container image) and apply all 7 patches in order:

```bash
git clone https://github.com/tenstorrent/tt-metal.git
cd tt-metal
git checkout de59f8a658b1
git apply /path/to/minimax-h3-p150x1-2/patches/000*.patch
```

To reproduce the exact `b08ab2e35` dense-attention tree used for the 6 Turbo4 runs, apply `0001` through `0006` (or apply
all 7 and set `H3_SDPA_SPARSE=0`).

### 2. Optional: merge a 4-step Turbo LoRA into the full bf16 weights

```bash
python3 scripts/h3_lora_merge.py \
  /path/to/minimax-h3/transformer_ref \
  /path/to/minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors \
  /path/to/minimax-h3/transformer_ref_turbo4
```

### 3. Prepare bundle and AdaLN tables (host + card helpers)

Adjust the root paths in `scripts/run.sh`, `scripts/h3_fast.sh`, and `scripts/job.sh` to match your local model and
work directories (the shipped scripts use `/mnt/nvme/h3` and `/opt/llm/hf/minimax-h3` as on our box).

```bash
# Prep (Ref2VA example with 4 references, all prep accelerated on card):
python3 scripts/h3_prep.py \
  --workflow ref2va --dit transformer_ref_turbo4 \
  --prompt-file prompt.txt --refs ref1.png,ref2.png,ref3.png,ref4.png \
  --ref-short-edge 768 --height 768 --width 1344 --frames 124 --steps 5 --seed 0 \
  --te-card --vit-card --venc-card \
  --out /path/to/work/clip_bundle.pt

# AdaLN tables + token refiner (fast active-modality pruning):
H3_REFINER_CARD=1 H3_TABLES_FAST=1 python3 scripts/h3_tables.py \
  /path/to/work/clip_bundle.pt /path/to/work/clip_tables.pt --fast
```

### 4. Run 2-card SP=2 DiT, parallel Fast VAE, and audio mux

Using `scripts/h3_fast.sh` (runs DiT -> mandatory post-Ethernet `tt-smi -r` -> 2-card parallel Fast VAE -> CPU audio
decode + MP4 mux):

```bash
# 2-card SP=2 Ref2VA Turbo4 (dense custom FA, matches b08ab2e35 runs):
H3_SDPA_SPARSE=0 scripts/h3_fast.sh \
  --cards 0,3 --mode ref2va \
  --bundle /path/to/work/clip_bundle.pt \
  --tables /path/to/work/clip_tables.pt \
  --steps 5 --out /path/to/out/clip_turbo4

# 2-card SP=2 Ref2VA Full 50-step (dynamic block-sparse 0.35 col2, matches 78792d1d2 runs):
H3_SDPA_SPARSE=0.35 H3_SDPA_SPARSE_MODE=col2 scripts/h3_fast.sh \
  --cards 0,3 --mode ref2va \
  --bundle /path/to/work/clip_bundle.pt \
  --tables /path/to/work/clip_tables.pt \
  --steps 50 --out /path/to/out/clip_full50
```

Or run each stage explicitly inside the container via `scripts/run.sh`:

```bash
# DiT (2-card SP=2):
scripts/run.sh -d 0,3 \
  -e H3_SP=2 -e H3_SP_LINKS=4 -e H3_SP_TOPOLOGY=linear -e H3_SP_ATTN=ag -e H3_SP_SHARD_J=auto \
  -e H3_FAST_NONSDPA=1 -e H3_CUSTOM_FA=1 -e H3_FA_MCAST=col5 \
  -e H3_QKV_BF8=1 -e H3_MM_FID=lofi -e H3_SDPA_FID=lofi -e H3_KCHUNK=512 \
  -e TT_MESH_GRAPH_DESC_PATH=/path/to/mgd_1x2_2cable.textproto \
  -- python3 -u scripts/h3_run.py --mode loop --blocks 50 --dit transformer_ref_turbo4 \
     --bundle /path/to/work/clip_bundle.pt --tables /path/to/work/clip_tables.pt \
     --cache /path/to/cache/dit_ref_turbo4 --out /path/to/out/clip_latents.pt

# Reset cards after Ethernet fabric teardown:
tt-smi -r 0 3

# 2-card zero-CCL parallel Fast VAE decode (15.8 s warm):
scripts/run.sh -d 0,3 -- python3 -u scripts/h3_vae_tt.py \
  /path/to/work/clip_bundle.pt /path/to/out/clip_latents.pt /path/to/out/clip \
  --fast --batch 4 --fidelity lofi --cards 0,3 --cache /path/to/cache/vae_bf8

# Audio VAE decode + MP4 mux (host CPU):
python3 scripts/h3_mux.py \
  /path/to/work/clip_bundle.pt /path/to/out/clip_latents.pt \
  /path/to/out/clip_video.npy /path/to/out/clip.mp4
```

## Layout

| Path | Contents |
|---|---|
| `patches/` | 7 git patches (`0001`–`0007`) adding `models/tt_dit/models/transformers/minimax_h3/` (`transformer_h3.py`, `fused_heads.py`, `fused_rms_mod.py`, `h3_fa_bf8.py`, `h3_fa_bf8_sparse.py`, `h3_pool128.py`, and 15 custom Blackhole Tensix `.cpp` kernels) |
| `scripts/` | Launchers (`run.sh`, `h3_fast.sh`, `job.sh`) and Python pipeline (`h3_prep.py`, `h3_tables.py`, `h3_run.py`, `h3_vae_tt.py`, `h3_te_tt.py`, `h3_vit_tt.py`, `h3_venc_tt.py`, `h3_mux.py`, `h3_lora_merge.py`, CPU reference & sweep tools) |
| `results/` | 9 certified 2-card SP=2 `.run.json` proof files (6 Turbo4 + 3 Full50) and the sanitized 1-card bring-up & optimization log (`minimax-h3-p150a-2026-11-29.md`) |
