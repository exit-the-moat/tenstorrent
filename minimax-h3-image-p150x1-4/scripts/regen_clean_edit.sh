#!/bin/bash
set -euo pipefail

# 1. Remove ALL old Money Talks reference edit files
rm -rf /opt/h3img/work/b_edit_4096.pt \
       /opt/h3img/out/edit_16mp_* \
       /opt/h3img/out/warm_v3/*/b_edit_4096* \
       /opt/h3img/out/warm_v4/*/b_edit_4096* \
       /opt/h3img/out/gates/*/b_edit_4096* \
       /opt/h3img/out/sheets/sheet_h3img_edit_16mp.jpg

# 2. Write clean Exit the Moat 16.8 MP Edit prompt
cat > /opt/h3img/work/p_edit_moat.txt << 'EOF'
Edit the reference image: preserve the exact towering stone castle gate, steep stone steps, and dramatic architectural composition, but transform the scene into a crisp winter dawn with fresh snow blanketing the ledges, soft falling snowflakes, warm golden-orange sunrise light breaking through clouds, and four glowing emerald-green lanterns hung along the stone archway. In the lower-right foreground beside the stone stairs, place a weathered carved oak signpost with crisp, legible cream-painted lettering reading "EXIT THE MOAT" on the top board and "EP. 08" on the smaller board below it. Painterly, ultra-detailed cinematic 4K artwork.
EOF

echo "=== 1. Prepping clean Exit the Moat 4096x4096 Edit bundle (mv-steep-gate.png) ==="
/mnt/nvme/h3/venv/bin/python3 -u /opt/h3img/pylib/h3img_prep.py \
  --prompt-file /opt/h3img/work/p_edit_moat.txt \
  --refs /mnt/nvme/qi21/edit/inputs/mv-steep-gate.png \
  --width 4096 --height 4096 --seed 8 \
  --te-card --vit-card --venc-card \
  --out /opt/h3img/work/b_edit_4096.pt

echo "=== 2. Running 1c HiFi2 Ref (Card 0) ==="
H3_SDPA_FID=hifi2 H3_QKV_BF8=0 H3_CUSTOM_FA=0 \
  bash /opt/h3img/scripts/h3img_fast.sh --cards 0 \
  --bundle /opt/h3img/work/b_edit_4096.pt \
  --out /opt/h3img/out/edit_16mp_1c_hifi2fa.png

echo "=== 3. Running 1c Dense v4 (Card 0) ==="
bash /opt/h3img/scripts/h3img_fast.sh --cards 0 \
  --bundle /opt/h3img/work/b_edit_4096.pt \
  --out /opt/h3img/out/edit_16mp_1c_v4.png

echo "=== 4. Running SP=4 Dense v4 (Cards 0,3,1,2) ==="
bash /opt/h3img/scripts/run_mesh.sh --cards 0,3,1,2 -- \
  "python3 -u /work/pylib/h3img_engine.py --sp 4 --cache /mnt/nvme/h3img/cache/dit_bf8 --vae-cache /mnt/nvme/h3img/cache/vae_bf8 --bundles /opt/h3img/work/b_edit_4096.pt --out-dir /opt/h3img/out/warm_v4/sp4 --reps 1"

echo "=== 5. Running SP=4 Opt-In BF4 FFN (Cards 0,3,1,2) ==="
H3_FFN_WDTYPE=bf4 H3_CACHE_RO=/mnt/nvme/h3img/cache/dit_bf8 \
  bash /opt/h3img/scripts/run_mesh.sh --cards 0,3,1,2 -- \
  "python3 -u /work/pylib/h3img_engine.py --sp 4 --cache /mnt/nvme/h3img/cache/dit_ffn_bf4 --vae-cache /mnt/nvme/h3img/cache/vae_bf8 --bundles /opt/h3img/work/b_edit_4096.pt --out-dir /opt/h3img/out/gates/sp4_bf4 --reps 1"

echo "=== 6. Running SP=4 Opt-In Sparse 0.50 (Cards 0,3,1,2) ==="
H3_SDPA_SPARSE=0.50 \
  bash /opt/h3img/scripts/run_mesh.sh --cards 0,3,1,2 -- \
  "python3 -u /work/pylib/h3img_engine.py --sp 4 --cache /mnt/nvme/h3img/cache/dit_bf8 --vae-cache /mnt/nvme/h3img/cache/vae_bf8 --bundles /opt/h3img/work/b_edit_4096.pt --out-dir /opt/h3img/out/gates/sp4_sparse_0p50 --reps 1"

echo "=== 7. Running SP=4 Opt-In Sparse 0.35 (Cards 0,3,1,2) ==="
H3_SDPA_SPARSE=0.35 \
  bash /opt/h3img/scripts/run_mesh.sh --cards 0,3,1,2 -- \
  "python3 -u /work/pylib/h3img_engine.py --sp 4 --cache /mnt/nvme/h3img/cache/dit_bf8 --vae-cache /mnt/nvme/h3img/cache/vae_bf8 --bundles /opt/h3img/work/b_edit_4096.pt --out-dir /opt/h3img/out/gates/sp4_sparse_0p35 --reps 1"

echo "=== 8. Clean Smoke & Unlock ==="
bash /opt/qwen4/runs/df2_tp4/smoke_all4_and_unlock.sh
echo "=== REGEN_CLEAN_EDIT_DONE ==="
