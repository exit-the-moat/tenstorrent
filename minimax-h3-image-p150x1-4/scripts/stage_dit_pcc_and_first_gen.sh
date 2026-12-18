#!/bin/bash
set -euo pipefail
FAST=/opt/h3img/scripts/h3img_fast.sh
mkdir -p /opt/h3img/out /mnt/nvme/h3img/cache/dit_bf8

echo "=== 1. Card-0 DiT BF8 cache build + pcc-blocks (LoFi FA + fast non-SDPA) ==="
H3_MM_FID=lofi H3_SDPA_FID=lofi H3_CUSTOM_FA=1 H3_FAST_NONSDPA=1 \
  $FAST --cards 0 --mode pcc-blocks --bundle /opt/h3img/work/b_t2i_512.pt \
  --ref-dump /opt/h3img/work/ref_t2i_512_fp32.pt --out /opt/h3img/out/pcc_blk_lofi.png --no-vae

echo "=== 2. Card-0 pcc-step (LoFi FA vs HiFi2 FA) ==="
H3_MM_FID=lofi H3_SDPA_FID=lofi H3_CUSTOM_FA=1 H3_FAST_NONSDPA=1 \
  $FAST --cards 0 --mode pcc-step --bundle /opt/h3img/work/b_t2i_512.pt \
  --ref-dump /opt/h3img/work/ref_t2i_512_fp32.pt --out /opt/h3img/out/pcc_step_lofi.png --no-vae

H3_MM_FID=lofi H3_SDPA_FID=hifi2 H3_CUSTOM_FA=1 H3_FAST_NONSDPA=1 \
  $FAST --cards 0 --mode pcc-step --bundle /opt/h3img/work/b_t2i_512.pt \
  --ref-dump /opt/h3img/work/ref_t2i_512_fp32.pt --out /opt/h3img/out/pcc_step_hifi2fa.png --no-vae

echo "=== 3. First 1-card full 6-step T2I: 2048x2048 (4 MP) ==="
H3_MM_FID=lofi H3_SDPA_FID=lofi H3_CUSTOM_FA=1 H3_FAST_NONSDPA=1 \
  $FAST --cards 0 --mode loop --bundle /opt/h3img/work/b_t2i_2048.pt \
  --out /opt/h3img/out/t2i_2048_1c_lofi.png

echo "=== 4. First 1-card full 6-step T2I: 4736x3552 (16 MP official feast) ==="
H3_MM_FID=lofi H3_SDPA_FID=lofi H3_CUSTOM_FA=1 H3_FAST_NONSDPA=1 \
  $FAST --cards 0 --mode loop --bundle /opt/h3img/work/b_t2i_4736x3552.pt \
  --out /opt/h3img/out/t2i_16mp_1c_lofi.png

echo "=== 5. First 1-card full 6-step Edit: 4096x4096 (16 MP official reference1.png) ==="
H3_MM_FID=lofi H3_SDPA_FID=lofi H3_CUSTOM_FA=1 H3_FAST_NONSDPA=1 \
  $FAST --cards 0 --mode loop --bundle /opt/h3img/work/b_edit_4096.pt \
  --out /opt/h3img/out/edit_16mp_1c_lofi.png

echo "=== STAGE_DIT_FIRST_GEN_DONE ==="
ls -lh /opt/h3img/out/*.png
