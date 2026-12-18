#!/bin/bash
set -euo pipefail
PY=/mnt/nvme/h3/venv/bin/python3
mkdir -p /opt/h3img/work /opt/h3img/cache/vae_bf8 /opt/h3img/cache/vae_bf16

echo "=== 1. CPU FP32 Image VAE tile reference ==="
$PY /opt/h3img/pylib/h3img_ref.py vae-tile --out /opt/h3img/work/vaeref_tile.pt --seed 0

echo "=== 2. Blackhole Card-0 Image VAE PCC Gate (fast bf8 lofi) ==="
/opt/h3img/scripts/run_card.sh 0 /work/pylib/h3img_vae_tt.py vaepcc --ref-tile /opt/h3img/work/vaeref_tile.pt --cache /opt/h3img/cache/vae_bf8 --fast --fidelity lofi

echo "=== 3. Blackhole Card-0 Qwen3-VL TE prep for T2I bundles ==="
/opt/h3img/scripts/prep_t2i_bundles.sh

echo "=== 4. Blackhole Card-0 Edit bundle prep (official reference1.png) ==="
$PY /opt/h3img/pylib/h3img_prep.py \
  --prompt-file /opt/h3img/hf/minimax-h3-image/examples/revised_prompt.edit.txt \
  --refs /opt/h3img/hf/minimax-h3-image/examples/reference1.png \
  --width 4096 --height 4096 --min-area 1024 --seed 0 \
  --te-card --vit-card --venc-card --card 0 \
  --out /opt/h3img/work/b_edit_4096.pt

echo "=== VAE_AND_PREP_STAGE_DONE ==="
