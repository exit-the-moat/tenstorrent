#!/bin/bash
set -euo pipefail
FAST=/opt/h3img/scripts/h3img_fast.sh
PY=/mnt/nvme/h3/venv/bin/python3

echo "=== 1. Non-turbo stock 1-card baseline (2 steps timed) ==="
H3_FAST_NONSDPA=0 H3_CUSTOM_FA=0 H3_MM_FID=hifi2 H3_SDPA_FID=hifi2 H3_QKV_BF8=0 H3_KCHUNK=256 \
  $FAST --cards 0 --mode loop --steps 2 --bundle /opt/h3img/work/b_t2i_2048.pt \
  --out /opt/h3img/out/base_2048_2s.png --no-vae

H3_FAST_NONSDPA=0 H3_CUSTOM_FA=0 H3_MM_FID=hifi2 H3_SDPA_FID=hifi2 H3_QKV_BF8=0 H3_KCHUNK=256 \
  $FAST --cards 0 --mode loop --steps 2 --bundle /opt/h3img/work/b_t2i_4736x3552.pt \
  --out /opt/h3img/out/base_16mp_2s.png --no-vae

echo "=== 2. Card-0 Per-Block Op Profile (2048x2048 & 4736x3552) ==="
H3_PROF=1 H3_PROF_BLOCKS=4 H3_MM_FID=lofi H3_SDPA_FID=lofi H3_CUSTOM_FA=1 H3_FAST_NONSDPA=1 \
  $FAST --cards 0 --mode prof --bundle /opt/h3img/work/b_t2i_2048.pt \
  --out /opt/h3img/out/prof_2048_1c.png --no-vae

H3_PROF=1 H3_PROF_BLOCKS=4 H3_MM_FID=lofi H3_SDPA_FID=lofi H3_CUSTOM_FA=1 H3_FAST_NONSDPA=1 \
  $FAST --cards 0 --mode prof --bundle /opt/h3img/work/b_t2i_4736x3552.pt \
  --out /opt/h3img/out/prof_16mp_1c.png --no-vae

echo "=== 3. HiFi2 FA Quality Comparison on 16 MP T2I & Edit ==="
H3_MM_FID=lofi H3_SDPA_FID=hifi2 H3_CUSTOM_FA=1 H3_FAST_NONSDPA=1 \
  $FAST --cards 0 --mode loop --bundle /opt/h3img/work/b_t2i_4736x3552.pt \
  --out /opt/h3img/out/t2i_16mp_1c_hifi2fa.png

H3_MM_FID=lofi H3_SDPA_FID=hifi2 H3_CUSTOM_FA=1 H3_FAST_NONSDPA=1 \
  $FAST --cards 0 --mode loop --bundle /opt/h3img/work/b_edit_4096.pt \
  --out /opt/h3img/out/edit_16mp_1c_hifi2fa.png

$PY /opt/h3img/scripts/img_cmp.py /opt/h3img/out/t2i_16mp_1c_lofi.png /opt/h3img/out/t2i_16mp_1c_hifi2fa.png
$PY /opt/h3img/scripts/img_cmp.py /opt/h3img/out/edit_16mp_1c_lofi.png /opt/h3img/out/edit_16mp_1c_hifi2fa.png

echo "=== 4. SP=2 (Cards 0,3 4-link) 2048x2048 + 4736x3552 + Edit 4096x4096 ==="
H3_MM_FID=lofi H3_SDPA_FID=lofi H3_CUSTOM_FA=1 H3_FAST_NONSDPA=1 \
  $FAST --cards 0,3 --mode loop --bundle /opt/h3img/work/b_t2i_2048.pt \
  --out /opt/h3img/out/t2i_2048_sp2.png

H3_MM_FID=lofi H3_SDPA_FID=lofi H3_CUSTOM_FA=1 H3_FAST_NONSDPA=1 \
  $FAST --cards 0,3 --mode loop --bundle /opt/h3img/work/b_t2i_4736x3552.pt \
  --out /opt/h3img/out/t2i_16mp_sp2.png

H3_MM_FID=lofi H3_SDPA_FID=lofi H3_CUSTOM_FA=1 H3_FAST_NONSDPA=1 \
  $FAST --cards 0,3 --mode loop --bundle /opt/h3img/work/b_edit_4096.pt \
  --out /opt/h3img/out/edit_16mp_sp2.png

$PY /opt/h3img/scripts/img_cmp.py /opt/h3img/out/t2i_16mp_1c_lofi.png /opt/h3img/out/t2i_16mp_sp2.png
$PY /opt/h3img/scripts/img_cmp.py /opt/h3img/out/edit_16mp_1c_lofi.png /opt/h3img/out/edit_16mp_sp2.png

echo "=== 5. SP=4 (Cards 0,3,1,2) 2048x2048 + 4736x3552 + Edit 4096x4096 ==="
H3_MM_FID=lofi H3_SDPA_FID=lofi H3_CUSTOM_FA=1 H3_FAST_NONSDPA=1 H3_SP_TOPOLOGY=ring \
  $FAST --cards 0,3,1,2 --mode loop --bundle /opt/h3img/work/b_t2i_2048.pt \
  --out /opt/h3img/out/t2i_2048_sp4.png

H3_MM_FID=lofi H3_SDPA_FID=lofi H3_CUSTOM_FA=1 H3_FAST_NONSDPA=1 H3_SP_TOPOLOGY=ring \
  $FAST --cards 0,3,1,2 --mode loop --bundle /opt/h3img/work/b_t2i_4736x3552.pt \
  --out /opt/h3img/out/t2i_16mp_sp4.png

H3_MM_FID=lofi H3_SDPA_FID=lofi H3_CUSTOM_FA=1 H3_FAST_NONSDPA=1 H3_SP_TOPOLOGY=ring \
  $FAST --cards 0,3,1,2 --mode loop --bundle /opt/h3img/work/b_edit_4096.pt \
  --out /opt/h3img/out/edit_16mp_sp4.png

$PY /opt/h3img/scripts/img_cmp.py /opt/h3img/out/t2i_16mp_1c_lofi.png /opt/h3img/out/t2i_16mp_sp4.png
$PY /opt/h3img/scripts/img_cmp.py /opt/h3img/out/edit_16mp_1c_lofi.png /opt/h3img/out/edit_16mp_sp4.png

echo "=== STAGE_PROF_AND_SP_DONE ==="
