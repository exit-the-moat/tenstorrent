#!/bin/bash
set -euo pipefail
echo "=== 1. SP=4 (0,3,1,2) Kernel Sweep (FA mcast/kt + Matmul bf8/bf4) ==="
bash /opt/h3img/scripts/run_mesh.sh 0,3,1,2 /work/pylib/bench_tune_kernels.py sweeper4 --sp 4 --out /opt/h3img/out/sweep_sp4.json

echo "=== 2. SP=4 (0,3,1,2) Per-Block Profile at 2048^2 and 16 MP (clean FUSE_FFN=0) ==="
H3_PROF=1 H3_PROF_BLOCKS=10 H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=0 H3_PACK_VJ=1 H3_FF1_ACT_BF8=1 H3_SDPA_FID=lofi H3_SP_TOPOLOGY=linear \
  /opt/h3img/scripts/h3img_fast.sh --cards 0,3,1,2 --mode prof --bundle /opt/h3img/work/b_t2i_2048.pt \
  --out /opt/h3img/out/prof_2048_sp4.png --no-vae

H3_PROF=1 H3_PROF_BLOCKS=10 H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=0 H3_PACK_VJ=1 H3_FF1_ACT_BF8=1 H3_SDPA_FID=lofi H3_SP_TOPOLOGY=linear \
  /opt/h3img/scripts/h3img_fast.sh --cards 0,3,1,2 --mode prof --bundle /opt/h3img/work/b_t2i_4736x3552.pt \
  --out /opt/h3img/out/prof_16mp_sp4.png --no-vae

echo "=== 3. SP=1 (Card 0) Kernel Sweep (FA mcast/kt + Matmul bf8/bf4) ==="
bash /opt/h3img/scripts/run_mesh.sh 0 /work/pylib/bench_tune_kernels.py sweeper1 --sp 1 --out /opt/h3img/out/sweep_sp1.json

echo "=== STAGE_TUNE_SP4_DONE ==="
