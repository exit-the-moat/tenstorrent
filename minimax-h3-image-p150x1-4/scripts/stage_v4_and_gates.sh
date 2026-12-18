#!/bin/bash
set -euo pipefail
FAST=/opt/h3img/scripts/h3img_fast.sh
MESH=/opt/h3img/scripts/run_mesh.sh
PY=/mnt/nvme/h3/venv/bin/python3
B_ALL="/opt/h3img/work/b_t2i_2048.pt,/opt/h3img/work/b_t2i_4736x3552.pt,/opt/h3img/work/b_edit_4096.pt"
mkdir -p /opt/h3img/out/warm_v4 /opt/h3img/out/gates /mnt/nvme/h3img/cache/dit_ffn_bf4

echo "=== 1. Fixed 4-Card TP=4 Qwen3-VL-32B Text Encoder (cached load + PCC gate) ==="
H3_SP_TOPOLOGY=linear $MESH 0,3,1,2 /work/pylib/test_te_tp4.py tetp4 || echo "TE_TP4_FAILED"

echo "=== 2. Turbo v4 Warm Engine (shard_j=1 + on-device VAE proj_in + FUSE_KV_AG=0): SP=4, SP=2, 1c ==="
H3_SP_TOPOLOGY=linear H3_SP_FUSE_KV_AG=0 \
  $MESH 0,3,1,2 /work/pylib/h3img_engine.py eng_sp4_v4 \
  --bundles "$B_ALL" --out-dir /opt/h3img/out/warm_v4/sp4 --warmup 1 --reps 2 --vae-batch 16

H3_SP_FUSE_KV_AG=0 \
  $MESH 0,3 /work/pylib/h3img_engine.py eng_sp2_v4 \
  --bundles "$B_ALL" --out-dir /opt/h3img/out/warm_v4/sp2 --warmup 1 --reps 2 --vae-batch 16

$MESH 0 /work/pylib/h3img_engine.py eng_1c_v4 \
  --bundles "/opt/h3img/work/b_t2i_2048.pt,/opt/h3img/work/b_t2i_4736x3552.pt" \
  --out-dir /opt/h3img/out/warm_v4/c1 --warmup 1 --reps 2 --vae-batch 16

echo "=== 3. Strict Gate: bfloat4_b FFN (H3_FFN_WDTYPE=bf4, reuse qkv/out via H3_CACHE_RO) ==="
H3_PRELOAD_MODS=1 H3_FUSE_FFN_RMS=0 H3_PACK_VJ=1 H3_FF1_ACT_BF8=1 \
  H3_FFN_WDTYPE=bf4 H3_CACHE_RO=/mnt/nvme/h3img/cache/dit_bf8 \
  $FAST --cards 0 --mode pcc-step --bundle /opt/h3img/work/b_t2i_512.pt \
  --ref-dump /opt/h3img/work/ref_t2i_512_fp32.pt \
  --cache /mnt/nvme/h3img/cache/dit_ffn_bf4 \
  --out /opt/h3img/out/gates/pcc_ffn_bf4.png --no-vae

H3_FFN_WDTYPE=bf4 H3_CACHE_RO=/mnt/nvme/h3img/cache/dit_bf8 H3_SP_TOPOLOGY=linear H3_SP_FUSE_KV_AG=0 \
  $MESH 0,3,1,2 /work/pylib/h3img_engine.py eng_sp4_bf4 \
  --bundles "$B_ALL" --cache /mnt/nvme/h3img/cache/dit_ffn_bf4 \
  --out-dir /opt/h3img/out/gates/sp4_bf4 --warmup 1 --reps 2 --vae-batch 16

echo "=== 4. Strict Gate: Block-Sparse FA (0.50 & 0.35) at 16 MP T2I & Edit on SP=4 ==="
for sp_keep in 0.50 0.35; do
  tag="sp4_sparse_${sp_keep/./p}"
  echo "--- Sparse keep_ratio=$sp_keep ---"
  H3_SDPA_SPARSE=$sp_keep H3_SDPA_SPARSE_MODE=col2 H3_SP_TOPOLOGY=linear H3_SP_FUSE_KV_AG=0 \
    $MESH 0,3,1,2 /work/pylib/h3img_engine.py "eng_${tag}" \
    --bundles "/opt/h3img/work/b_t2i_4736x3552.pt,/opt/h3img/work/b_edit_4096.pt" \
    --out-dir "/opt/h3img/out/gates/${tag}" --warmup 1 --reps 2 --vae-batch 16 || echo "SPARSE_${tag}_FAILED"
done

echo "=== 5. Parity Comparisons vs Dense BF8 SP=4 v4 ==="
REF_T2I=/opt/h3img/out/warm_v4/sp4/b_t2i_4736x3552_sp4_r0.png
REF_EDIT=/opt/h3img/out/warm_v4/sp4/b_edit_4096_sp4_r0.png
for dir in sp4_bf4 sp4_sparse_0p50 sp4_sparse_0p35; do
  f1="/opt/h3img/out/gates/${dir}/b_t2i_4736x3552_sp4_r0.png"
  f2="/opt/h3img/out/gates/${dir}/b_edit_4096_sp4_r0.png"
  [[ -f "$f1" && -f "$REF_T2I" ]] && $PY /opt/h3img/scripts/img_cmp.py "$REF_T2I" "$f1"
  [[ -f "$f2" && -f "$REF_EDIT" ]] && $PY /opt/h3img/scripts/img_cmp.py "$REF_EDIT" "$f2"
done
echo "=== STAGE_V4_AND_GATES_DONE ==="
