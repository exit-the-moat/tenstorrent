#!/bin/bash
set -euo pipefail
FAST=/opt/h3img/scripts/h3img_fast.sh

echo "=== 1. PCC Ablation: isolate PRELOAD_MODS, FUSE_FFN_RMS, PACK_VJ, FF1_ACT_BF8 ==="
for cfg in \
  "base:0:0:0:0" \
  "preload:1:0:0:0" \
  "fuse_ffn:1:1:0:0" \
  "pack_vj:1:0:1:0" \
  "all_v2:1:1:1:0" \
  "all_v2_ff1bf8:1:1:1:1"
do
  IFS=: read -r name pm ff pv f1 <<< "$cfg"
  echo "--- ABLATE $name (PRELOAD=$pm FUSE_FFN=$ff PACK_VJ=$pv FF1_BF8=$f1) ---"
  H3_PRELOAD_MODS=$pm H3_FUSE_FFN_RMS=$ff H3_PACK_VJ=$pv H3_FF1_ACT_BF8=$f1 H3_SDPA_FID=lofi \
    $FAST --cards 0 --mode pcc-step --bundle /opt/h3img/work/b_t2i_512.pt \
    --ref-dump /opt/h3img/work/ref_t2i_512_fp32.pt --out /opt/h3img/out/pcc_abl_${name}.png --no-vae
done

echo "=== 2. 50-Block Profile on 16 MP (4736x3552) + tt-smi telemetry ==="
tt-smi -s | grep -E "aiclk|asic_temperature|power|current" | head -n 16 || true
H3_PROF=1 H3_PROF_BLOCKS=50 H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=1 H3_PACK_VJ=1 H3_FF1_ACT_BF8=1 H3_SDPA_FID=lofi \
  $FAST --cards 0 --mode prof --bundle /opt/h3img/work/b_t2i_4736x3552.pt \
  --out /opt/h3img/out/prof_16mp_50b.png --no-vae
tt-smi -s | grep -E "aiclk|asic_temperature|power|current" | head -n 16 || true
echo "=== STAGE_ABLATE_PROF_DONE ==="
