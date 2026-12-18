#!/bin/bash
set -euo pipefail
MESH=/opt/h3img/scripts/run_mesh.sh

echo "=== 1. Verified 4-Card TP=4 Qwen3-VL-32B Text Encoder PCC Gate (exact 326 tokens) ==="
H3_SP_TOPOLOGY=linear $MESH 0,3,1,2 /work/pylib/test_te_tp4.py tetp4_pcc

echo "=== 2. 1-Card Block-Sparse FA (0.35) 16 MP Benchmark ==="
H3_SDPA_SPARSE=0.35 H3_SDPA_SPARSE_MODE=col2 \
  $MESH 0 /work/pylib/h3img_engine.py eng_1c_sp35 \
  --bundles "/opt/h3img/work/b_t2i_4736x3552.pt" \
  --out-dir /opt/h3img/out/gates/c1_sparse_0p35 --warmup 1 --reps 2 --vae-batch 16

echo "=== 3. Cluster Throughput Bursts (DP=4 & DP2xSP2, Dense BF8 Turbo v4) ==="
bash /opt/h3img/scripts/stage_cluster_burst.sh
echo "=== STAGE_FINAL_CLUSTER_DONE ==="
