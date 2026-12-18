#!/bin/bash
set -euo pipefail
FAST=/opt/h3img/scripts/h3img_fast.sh
PY=/mnt/nvme/h3/venv/bin/python3

echo "=== 1. PCC Gate: PRELOAD_MODS + FUSE_FFN_RMS + PACK_VJ (LoFi FA & HiFi2 FA) ==="
H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=1 H3_PACK_VJ=1 H3_FF1_ACT_BF8=0 H3_SDPA_FID=lofi \
  $FAST --cards 0 --mode pcc-step --bundle /opt/h3img/work/b_t2i_512.pt \
  --ref-dump /opt/h3img/work/ref_t2i_512_fp32.pt --out /opt/h3img/out/pcc_v2_lofi.png --no-vae

H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=1 H3_PACK_VJ=1 H3_FF1_ACT_BF8=1 H3_SDPA_FID=lofi \
  $FAST --cards 0 --mode pcc-step --bundle /opt/h3img/work/b_t2i_512.pt \
  --ref-dump /opt/h3img/work/ref_t2i_512_fp32.pt --out /opt/h3img/out/pcc_v2_ff1bf8.png --no-vae

echo "=== 2. 1-Card Turbo v2 (PRELOAD+FUSE_FFN_RMS+PACK_VJ+FF1_ACT_BF8) at 2048 & 16 MP ==="
H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=1 H3_PACK_VJ=1 H3_FF1_ACT_BF8=1 H3_SDPA_FID=lofi \
  $FAST --cards 0 --mode loop --bundle /opt/h3img/work/b_t2i_2048.pt \
  --out /opt/h3img/out/t2i_2048_1c_v2.png

H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=1 H3_PACK_VJ=1 H3_FF1_ACT_BF8=1 H3_SDPA_FID=lofi \
  $FAST --cards 0 --mode loop --bundle /opt/h3img/work/b_t2i_4736x3552.pt \
  --out /opt/h3img/out/t2i_16mp_1c_v2.png

$PY /opt/h3img/scripts/img_cmp.py /opt/h3img/out/t2i_16mp_1c_lofi.png /opt/h3img/out/t2i_16mp_1c_v2.png

echo "=== 3. SP=2 (Cards 0,3 4-link) Turbo v2 at 2048, 16 MP T2I, 16 MP Edit ==="
H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=1 H3_PACK_VJ=1 H3_FF1_ACT_BF8=1 H3_SDPA_FID=lofi \
  $FAST --cards 0,3 --mode loop --bundle /opt/h3img/work/b_t2i_2048.pt \
  --out /opt/h3img/out/t2i_2048_sp2_v2.png

H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=1 H3_PACK_VJ=1 H3_FF1_ACT_BF8=1 H3_SDPA_FID=lofi \
  $FAST --cards 0,3 --mode loop --bundle /opt/h3img/work/b_t2i_4736x3552.pt \
  --out /opt/h3img/out/t2i_16mp_sp2_v2.png

H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=1 H3_PACK_VJ=1 H3_FF1_ACT_BF8=1 H3_SDPA_FID=lofi \
  $FAST --cards 0,3 --mode loop --bundle /opt/h3img/work/b_edit_4096.pt \
  --out /opt/h3img/out/edit_16mp_sp2_v2.png

echo "=== 4. SP=4 (Cards 0,3,1,2 FABRIC_1D Linear) Turbo v2 at 2048, 16 MP T2I, 16 MP Edit ==="
H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=1 H3_PACK_VJ=1 H3_FF1_ACT_BF8=1 H3_SDPA_FID=lofi H3_SP_TOPOLOGY=linear \
  $FAST --cards 0,3,1,2 --mode loop --bundle /opt/h3img/work/b_t2i_2048.pt \
  --out /opt/h3img/out/t2i_2048_sp4_v2.png

H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=1 H3_PACK_VJ=1 H3_FF1_ACT_BF8=1 H3_SDPA_FID=lofi H3_SP_TOPOLOGY=linear \
  $FAST --cards 0,3,1,2 --mode loop --bundle /opt/h3img/work/b_t2i_4736x3552.pt \
  --out /opt/h3img/out/t2i_16mp_sp4_v2.png

H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=1 H3_PACK_VJ=1 H3_FF1_ACT_BF8=1 H3_SDPA_FID=lofi H3_SP_TOPOLOGY=linear \
  $FAST --cards 0,3,1,2 --mode loop --bundle /opt/h3img/work/b_edit_4096.pt \
  --out /opt/h3img/out/edit_16mp_sp4_v2.png

echo "=== 5. Cross-Topology Parity (1c vs SP2 vs SP4) ==="
$PY /opt/h3img/scripts/img_cmp.py /opt/h3img/out/t2i_16mp_1c_v2.png /opt/h3img/out/t2i_16mp_sp2_v2.png
$PY /opt/h3img/scripts/img_cmp.py /opt/h3img/out/t2i_16mp_1c_v2.png /opt/h3img/out/t2i_16mp_sp4_v2.png
$PY /opt/h3img/scripts/img_cmp.py /opt/h3img/out/edit_16mp_1c_lofi.png /opt/h3img/out/edit_16mp_sp2_v2.png
$PY /opt/h3img/scripts/img_cmp.py /opt/h3img/out/edit_16mp_1c_lofi.png /opt/h3img/out/edit_16mp_sp4_v2.png
echo "=== STAGE_OPT_LADDER_DONE ==="
