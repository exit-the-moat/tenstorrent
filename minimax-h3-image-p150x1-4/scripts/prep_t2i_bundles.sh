#!/bin/bash
set -euo pipefail
PY=/mnt/nvme/h3/venv/bin/python3
PREP=/opt/h3img/pylib/h3img_prep.py
PFILE=/opt/h3img/hf/minimax-h3-image/examples/revised_prompt.t2i.txt
mkdir -p /opt/h3img/work

echo "=== TE CONFIG ==="
cat /opt/llm/hf/minimax-h3/text_encoder/config.json | head -n 45

echo "=== 1. Prep 512x512 (card 0 TE) ==="
$PY $PREP --prompt-file "$PFILE" --width 512 --height 512 --min-area 1024 --seed 0 --te-card --card 0 --out /opt/h3img/work/b_t2i_512.pt

echo "=== 2. Prep 2048x2048 (reuse embeds) ==="
$PY $PREP --prompt-file "$PFILE" --width 2048 --height 2048 --min-area 1024 --seed 0 --embeds /opt/h3img/work/b_t2i_512.pt --out /opt/h3img/work/b_t2i_2048.pt

echo "=== 3. Prep 4096x4096 (reuse embeds) ==="
$PY $PREP --prompt-file "$PFILE" --width 4096 --height 4096 --min-area 1024 --seed 0 --embeds /opt/h3img/work/b_t2i_512.pt --out /opt/h3img/work/b_t2i_4096.pt

echo "=== 4. Prep 4736x3552 official T2I (reuse embeds) ==="
$PY $PREP --prompt-file "$PFILE" --width 4736 --height 3552 --min-area 1024 --seed 0 --embeds /opt/h3img/work/b_t2i_512.pt --out /opt/h3img/work/b_t2i_4736x3552.pt

echo "=== ALL T2I BUNDLES READY ==="
ls -lh /opt/h3img/work/b_t2i_*.pt
