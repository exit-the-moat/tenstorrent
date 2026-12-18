#!/bin/bash
# Concurrent Cluster Throughput Burst Benchmark for MiniMax-H3-Image:
#   1. DP=4 (4 x 1c independent warm engines on Cards 0, 1, 2, 3) -> aggregate img/h @ 2048^2 & 16 MP!
#   2. DP2xSP2 (2 x 2c warm meshes on Cards 0,3 and 1,2) -> aggregate img/h @ 2048^2 & 16 MP!
set -euo pipefail
MESH=/opt/h3img/scripts/run_mesh.sh
mkdir -p /opt/h3img/out/cluster/dp4 /opt/h3img/out/cluster/dp2sp2
B_BURST="/opt/h3img/work/b_t2i_2048.pt,/opt/h3img/work/b_t2i_4736x3552.pt"

echo "=== 1. DP=4 Concurrent Warm Burst (4 x 1c on Cards 0, 1, 2, 3; 4 reps/card = 16 images/res) ==="
pids=()
t0=$(date +%s.%N)
for c in 0 1 2 3; do
  $MESH "$c" /work/pylib/h3img_engine.py "dp4_c${c}" \
    --bundles "$B_BURST" --out-dir "/opt/h3img/out/cluster/dp4/c${c}" \
    --warmup 1 --reps 4 --vae-batch 16 > "/opt/h3img/out/cluster/dp4/c${c}.log" 2>&1 &
  pids+=($!)
done
sleep 25
echo "--- DP=4 live telemetry snapshot ---"
tt-smi -s | grep -E "aiclk|asic_temperature|board_power" | head -n 16 || true
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
t1=$(date +%s.%N)
echo "DP4_WALL_S=$(python3 -c "print(round($t1 - $t0, 2))") fail=$fail"
for c in 0 1 2 3; do
  echo "--- DP4 Card $c ENGINE_RUN ---"
  grep ENGINE_RUN "/opt/h3img/out/cluster/dp4/c${c}.log" || tail -n 15 "/opt/h3img/out/cluster/dp4/c${c}.log"
done

echo "=== 2. DP2xSP2 Concurrent Warm Burst (0,3 + 1,2; 4 reps/pair = 8 images/res) ==="
pids=()
t0=$(date +%s.%N)
NO_RESET=1 H3_SP_FUSE_KV_AG=0 $MESH 0,3 /work/pylib/h3img_engine.py dp2sp2_03 \
  --bundles "$B_BURST" --out-dir /opt/h3img/out/cluster/dp2sp2/p03 \
  --warmup 1 --reps 4 --vae-batch 16 > /opt/h3img/out/cluster/dp2sp2/p03.log 2>&1 &
pids+=($!)
NO_RESET=1 H3_SP_FUSE_KV_AG=0 $MESH 1,2 /work/pylib/h3img_engine.py dp2sp2_12 \
  --bundles "$B_BURST" --out-dir /opt/h3img/out/cluster/dp2sp2/p12 \
  --warmup 1 --reps 4 --vae-batch 16 > /opt/h3img/out/cluster/dp2sp2/p12.log 2>&1 &
pids+=($!)
sleep 45
echo "--- DP2xSP2 live telemetry snapshot ---"
tt-smi -s | grep -E "aiclk|asic_temperature|board_power" | head -n 16 || true
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
t1=$(date +%s.%N)
tt-smi -r 0 1 2 3
sleep 5
echo "DP2SP2_WALL_S=$(python3 -c "print(round($t1 - $t0, 2))") fail=$fail"
for tag in p03 p12; do
  echo "--- DP2xSP2 $tag ENGINE_RUN ---"
  grep ENGINE_RUN "/opt/h3img/out/cluster/dp2sp2/${tag}.log" || tail -n 15 "/opt/h3img/out/cluster/dp2sp2/${tag}.log"
done
echo "=== STAGE_CLUSTER_BURST_DONE ==="
