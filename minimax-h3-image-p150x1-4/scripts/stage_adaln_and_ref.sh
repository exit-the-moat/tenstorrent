#!/bin/bash
set -euo pipefail
PY=/mnt/nvme/h3/venv/bin/python3
export H3IMG_DIR=/mnt/nvme/h3img/hf/minimax-h3-image
export H3_THREADS=16

echo "=== 1. Precomputing fixed-timestep AdaLN cache (7 timesteps x 2 modalities x 50 blocks = ~45 MB) ==="
$PY /opt/h3img/pylib/h3img_adaln_cache.py --out /mnt/nvme/h3img/cache/adaln_fixed.pt --io-out /mnt/nvme/h3img/cache/io_small.pt

echo "=== 2. Exact CPU FP32 DiT reference (512x512, S=582, 50 blocks) ==="
$PY /opt/h3img/pylib/h3img_ref.py dit --bundle /opt/h3img/work/b_t2i_512.pt --out /opt/h3img/work/ref_t2i_512_fp32.pt --step 0 --blocks 50 --dump-blocks 0,1,2,25,49 --dtype fp32

echo "=== ADALN_AND_REF_DONE ==="
ls -lh /mnt/nvme/h3img/cache/adaln_fixed.pt /mnt/nvme/h3img/cache/io_small.pt /opt/h3img/work/ref_t2i_512_fp32.pt
