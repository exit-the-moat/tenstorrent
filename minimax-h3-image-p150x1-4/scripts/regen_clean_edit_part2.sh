#!/bin/bash
set -euo pipefail

echo "=== 4. Running SP=4 Dense v4 (Cards 0,3,1,2) ==="
bash /opt/h3img/scripts/run_mesh.sh 0,3,1,2 /work/pylib/h3img_engine.py sp4_moat \
  --cache /mnt/nvme/h3img/cache/dit_bf8 --vae-cache /mnt/nvme/h3img/cache/vae_bf8 \
  --bundles /opt/h3img/work/b_edit_4096.pt --out-dir /opt/h3img/out/warm_v4/sp4 --warmup 1 --reps 1

echo "=== 5. Running SP=4 Opt-In BF4 FFN (Cards 0,3,1,2) ==="
H3_FFN_WDTYPE=bf4 H3_CACHE_RO=/mnt/nvme/h3img/cache/dit_bf8 \
  bash /opt/h3img/scripts/run_mesh.sh 0,3,1,2 /work/pylib/h3img_engine.py sp4_moat_bf4 \
  --cache /mnt/nvme/h3img/cache/dit_ffn_bf4 --vae-cache /mnt/nvme/h3img/cache/vae_bf8 \
  --bundles /opt/h3img/work/b_edit_4096.pt --out-dir /opt/h3img/out/gates/sp4_bf4 --warmup 1 --reps 1

echo "=== 6. Running SP=4 Opt-In Sparse 0.50 (Cards 0,3,1,2) ==="
H3_SDPA_SPARSE=0.50 \
  bash /opt/h3img/scripts/run_mesh.sh 0,3,1,2 /work/pylib/h3img_engine.py sp4_moat_sp50 \
  --cache /mnt/nvme/h3img/cache/dit_bf8 --vae-cache /mnt/nvme/h3img/cache/vae_bf8 \
  --bundles /opt/h3img/work/b_edit_4096.pt --out-dir /opt/h3img/out/gates/sp4_sparse_0p50 --warmup 1 --reps 1

echo "=== 7. Running SP=4 Opt-In Sparse 0.35 (Cards 0,3,1,2) ==="
H3_SDPA_SPARSE=0.35 \
  bash /opt/h3img/scripts/run_mesh.sh 0,3,1,2 /work/pylib/h3img_engine.py sp4_moat_sp35 \
  --cache /mnt/nvme/h3img/cache/dit_bf8 --vae-cache /mnt/nvme/h3img/cache/vae_bf8 \
  --bundles /opt/h3img/work/b_edit_4096.pt --out-dir /opt/h3img/out/gates/sp4_sparse_0p35 --warmup 1 --reps 1

echo "=== 8. Clean Smoke & Unlock ==="
bash /opt/qwen4/runs/df2_tp4/smoke_all4_and_unlock.sh
echo "=== REGEN_CLEAN_EDIT_PART2_DONE ==="
