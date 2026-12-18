#!/bin/bash
set -euo pipefail
FAST=/opt/h3img/scripts/h3img_fast.sh
MESH=/opt/h3img/scripts/run_mesh.sh
PY=/mnt/nvme/h3/venv/bin/python3
B_ALL="/opt/h3img/work/b_t2i_2048.pt,/opt/h3img/work/b_t2i_4736x3552.pt,/opt/h3img/work/b_edit_4096.pt"
mkdir -p /opt/h3img/out/warm_v3

echo "=== 1. PCC Gate: Turbo v3 (swept MM + adaptive FA + PRELOAD + PACK_VJ + FF1_BF8, FUSE_FFN=0) ==="
H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=0 H3_PACK_VJ=1 H3_FF1_ACT_BF8=1 H3_FA_MCAST=auto H3_FA_KT=auto \
  $FAST --cards 0 --mode pcc-step --bundle /opt/h3img/work/b_t2i_512.pt \
  --ref-dump /opt/h3img/work/ref_t2i_512_fp32.pt --out /opt/h3img/out/pcc_v3.png --no-vae

echo "=== 2. 4-Card TP=4 Qwen3-VL-32B Text Encoder Cache Build + PCC Gate ==="
H3_SP_TOPOLOGY=linear $MESH 0,3,1,2 /work/pylib/test_te_tp4.py tetp4 || echo "TE_TP4_FAILED"

echo "=== 3. SP=4 (0,3,1,2) Persistent Warm Engine (Turbo v3 Eager, FUSE_KV_AG=0) ==="
H3_SP_TOPOLOGY=linear H3_SP_FUSE_KV_AG=0 \
  $MESH 0,3,1,2 /work/pylib/h3img_engine.py eng_sp4_ag0 \
  --bundles "$B_ALL" --out-dir /opt/h3img/out/warm_v3/sp4_ag0 --warmup 1 --reps 2 --vae-batch 16

echo "=== 4. SP=4 (0,3,1,2) Persistent Warm Engine (Turbo v3 Eager, FUSE_KV_AG=1) ==="
H3_SP_TOPOLOGY=linear H3_SP_FUSE_KV_AG=1 \
  $MESH 0,3,1,2 /work/pylib/h3img_engine.py eng_sp4_ag1 \
  --bundles "$B_ALL" --out-dir /opt/h3img/out/warm_v3/sp4_ag1 --warmup 1 --reps 2 --vae-batch 16 || echo "FUSE_KV_AG_FAILED"

echo "=== 5. SP=4 (0,3,1,2) Persistent Warm Engine WITH TT-Metal Trace Replay ==="
H3_SP_TOPOLOGY=linear H3_SP_FUSE_KV_AG=1 H3_TRACE_MB=256 \
  $MESH 0,3,1,2 /work/pylib/h3img_engine.py eng_sp4_tr \
  --bundles "$B_ALL" --out-dir /opt/h3img/out/warm_v3/sp4_tr --warmup 1 --reps 2 --vae-batch 16 --trace || echo "SP4_TRACE_FAILED"

echo "=== 6. 1-Card (Card 0) Persistent Warm Engine (Turbo v3 Eager + Trace) ==="
$MESH 0 /work/pylib/h3img_engine.py eng_1c \
  --bundles "$B_ALL" --out-dir /opt/h3img/out/warm_v3/c1 --warmup 1 --reps 2 --vae-batch 16

H3_TRACE_MB=256 $MESH 0 /work/pylib/h3img_engine.py eng_1c_tr \
  --bundles "$B_ALL" --out-dir /opt/h3img/out/warm_v3/c1_tr --warmup 1 --reps 2 --vae-batch 16 --trace || echo "C1_TRACE_FAILED"

echo "=== 7. SP=2 (Cards 0,3 4-link) Persistent Warm Engine (Turbo v3 Eager + Trace) ==="
H3_SP_FUSE_KV_AG=1 $MESH 0,3 /work/pylib/h3img_engine.py eng_sp2 \
  --bundles "$B_ALL" --out-dir /opt/h3img/out/warm_v3/sp2 --warmup 1 --reps 2 --vae-batch 16

echo "=== 8. Parity Checks (FUSE_KV_AG & Trace vs Eager) ==="
for f in b_t2i_2048_sp4_r0.png b_t2i_4736x3552_sp4_r0.png b_edit_4096_sp4_r0.png; do
  if [[ -f "/opt/h3img/out/warm_v3/sp4_ag0/$f" && -f "/opt/h3img/out/warm_v3/sp4_ag1/$f" ]]; then
    $PY /opt/h3img/scripts/img_cmp.py "/opt/h3img/out/warm_v3/sp4_ag0/$f" "/opt/h3img/out/warm_v3/sp4_ag1/$f"
  fi
  ftr="${f/_sp4_r0.png/_sp4_tr_r0.png}"
  if [[ -f "/opt/h3img/out/warm_v3/sp4_ag1/$f" && -f "/opt/h3img/out/warm_v3/sp4_tr/$ftr" ]]; then
    $PY /opt/h3img/scripts/img_cmp.py "/opt/h3img/out/warm_v3/sp4_ag1/$f" "/opt/h3img/out/warm_v3/sp4_tr/$ftr"
  fi
done
echo "=== STAGE_TURBO_V3_DONE ==="
