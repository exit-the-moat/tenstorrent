#!/bin/bash
set -euo pipefail
bash /opt/h3img/scripts/stage_ablate_prof.sh

echo "=== 3. SP=4 (0,3,1,2) Kernel Sweep (FA mcast/kt + Matmul bf8/bf4) ==="
bash /opt/h3img/scripts/run_card.sh 0,3,1,2 python3 /opt/h3img/pylib/bench_tune_kernels.py --sp 4 --out /opt/h3img/out/sweep_sp4.json
tt-smi -r 0 3 1 2 >/dev/null 2>&1 || true
sleep 5

echo "=== 4. SP=4 (0,3,1,2) Per-Block Profile at 2048^2 and 16 MP ==="
H3_PROF=1 H3_PROF_BLOCKS=10 H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=1 H3_PACK_VJ=1 H3_FF1_ACT_BF8=1 H3_SDPA_FID=lofi H3_SP_TOPOLOGY=linear \
  /opt/h3img/scripts/h3img_fast.sh --cards 0,3,1,2 --mode prof --bundle /opt/h3img/work/b_t2i_2048.pt \
  --out /opt/h3img/out/prof_2048_sp4.png --no-vae

H3_PROF=1 H3_PROF_BLOCKS=10 H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=1 H3_PACK_VJ=1 H3_FF1_ACT_BF8=1 H3_SDPA_FID=lofi H3_SP_TOPOLOGY=linear \
  /opt/h3img/scripts/h3img_fast.sh --cards 0,3,1,2 --mode prof --bundle /opt/h3img/work/b_t2i_4736x3552.pt \
  --out /opt/h3img/out/prof_16mp_sp4.png --no-vae

echo "=== STAGE_TUNE_ALL_DONE ==="
