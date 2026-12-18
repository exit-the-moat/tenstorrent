#!/bin/bash
# Safe 1/2/4-card mesh container launcher for MiniMax-H3-Image scripts (engine, sweeps, TE TP4).
# Usage: run_mesh.sh <cards_csv> <script_path> <tag> [script args...]
set -euo pipefail

CARDS_CSV="$1"
SCRIPT="$2"
TAG="$3"
shift 3

IMG="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af"
H="/home/container_app_user/tt-metal"
MEM="${MEM:-48g}"

IFS=',' read -ra SEL_CARDS <<< "$CARDS_CSV"
NCARDS=${#SEL_CARDS[@]}
ACQUIRED=()
cleanup() {
  for c in "${ACQUIRED[@]}"; do
    rm -rf "/opt/ep0/card${c}.lock"
  done
}
trap cleanup EXIT INT TERM

for c in "${SEL_CARDS[@]}"; do
  if [[ ",${H3IMG_LOCKED_CARDS:-}," != *",${c},"* ]]; then
    lk="/opt/ep0/card${c}.lock"
    if mkdir "$lk" 2>/dev/null; then
      echo "h3img-${TAG} $(date +%H:%M:%S) pid=$$" > "$lk/owner"
      ACQUIRED+=("$c")
    else
      echo "ERROR: card${c} locked by $(cat "$lk/owner" 2>/dev/null || echo unknown)" >&2
      exit 1
    fi
  fi
done

MGD=""
SP_LINKS="${H3_SP_LINKS:-1}"
SP_TOPO="${H3_SP_TOPOLOGY:-linear}"
if [[ "$NCARDS" == "2" ]]; then
  if [[ "$CARDS_CSV" == "0,3" || "$CARDS_CSV" == "3,0" ]]; then
    MGD="/opt/qwen4/mgd_1x2_2cable.textproto"
    SP_LINKS="${H3_SP_LINKS:-4}"
  else
    MGD="/opt/ep1/serve/p150_x2_1cable_mesh_graph_descriptor.textproto"
    SP_LINKS="${H3_SP_LINKS:-2}"
  fi
elif [[ "$NCARDS" == "4" ]]; then
  MGD="/opt/qwen4/mgd_1x4_ring_relaxed.textproto"
  SP_LINKS="${H3_SP_LINKS:-2}"
fi

mkdir -p /opt/h3img/jit /opt/h3img/logs /opt/h3img/tmp

ARGS_Q=""
for a in "$@"; do
  ARGS_Q+=" $(printf '%q' "$a")"
done

EXTRA_ENV=(
  -e "H3_SP=${NCARDS}"
  -e "H3_SP_LINKS=${SP_LINKS}"
  -e "H3_SP_TOPOLOGY=${SP_TOPO}"
  -e "H3_SP_ATTN=${H3_SP_ATTN:-ag}"
  -e "H3_SP_SHARD_J=${H3_SP_SHARD_J:-auto}"
  -e "H3_SP_FUSE_KV_AG=${H3_SP_FUSE_KV_AG:-0}"
  -e "H3_FAST_NONSDPA=${H3_FAST_NONSDPA:-1}"
  -e "H3_PRELOAD_MODS=${H3_PRELOAD_MODS:-1}"
  -e "H3_FUSE_FFN_RMS=${H3_FUSE_FFN_RMS:-0}"
  -e "H3_PACK_VJ=${H3_PACK_VJ:-1}"
  -e "H3_FF1_ACT_BF8=${H3_FF1_ACT_BF8:-1}"
  -e "H3_CUSTOM_FA=${H3_CUSTOM_FA:-1}"
  -e "H3_FA_MCAST=${H3_FA_MCAST:-auto}"
  -e "H3_FA_QT=${H3_FA_QT:-8}"
  -e "H3_FA_KT=${H3_FA_KT:-auto}"
  -e "H3_FA_EXP_APPROX=${H3_FA_EXP_APPROX:-1}"
  -e "H3_SDPA_SPARSE=${H3_SDPA_SPARSE:-0}"
  -e "H3_SDPA_SPARSE_MODE=${H3_SDPA_SPARSE_MODE:-col2}"
  -e "H3_SDPA_SPARSE_FIRST_BLK=${H3_SDPA_SPARSE_FIRST_BLK:-1}"
  -e "H3_SDPA_SPARSE_LAST_BLK=${H3_SDPA_SPARSE_LAST_BLK:-49}"
  -e "H3_MM_FID=${H3_MM_FID:-lofi}"
  -e "H3_SDPA_FID=${H3_SDPA_FID:-lofi}"
  -e "H3_WDTYPE=${H3_WDTYPE:-bf8}"
  -e "H3_FFN_WDTYPE=${H3_FFN_WDTYPE:-}"
  -e "H3_TRACE=${H3_TRACE:-0}"
  -e "H3_TRACE_MB=${H3_TRACE_MB:-0}"
  -e "H3_CACHE_RO=${H3_CACHE_RO:-}"
)
[[ -n "$MGD" ]] && EXTRA_ENV+=(-e "TT_MESH_GRAPH_DESC_PATH=${MGD}")

rc=0
podman run --rm --name "h3mesh-${TAG}-$$-$(date +%s)" \
  --device /dev/tenstorrent \
  -e "TT_VISIBLE_DEVICES=${CARDS_CSV}" \
  -e "TT_LOGGER_LEVEL=Error" \
  -e "TT_METAL_INSPECTOR=0" \
  -e "TT_METAL_HOME=${H}" \
  -e "ARCH_NAME=blackhole" \
  -e "HF_HUB_OFFLINE=1" \
  -e "TRANSFORMERS_OFFLINE=1" \
  -e "TT_METAL_CACHE=/work/jit" \
  -e "PYTHONDONTWRITEBYTECODE=1" \
  -e "H3IMG_DIR=/mnt/nvme/h3img/hf/minimax-h3-image" \
  -e "H3_DIR=/opt/llm/hf/minimax-h3" \
  "${EXTRA_ENV[@]}" \
  --security-opt=label=disable --ipc=host \
  --memory="$MEM" --memory-swap="$MEM" \
  -v /dev/hugepages-1G:/dev/hugepages-1G \
  -v /dev/shm:/dev/shm \
  -v "/opt/h3img/tt-metal-overlay/models/tt_dit:${H}/models/tt_dit:ro" \
  -v "/opt/h3img/pylib:/work/pylib:ro" \
  -v "/opt/h3img/jit:/work/jit" \
  -v "/opt/h3img/logs:/home/container_app_user/logs" \
  -v "/opt/h3img/tmp:/tmp" \
  -v "/opt/h3img:/opt/h3img" \
  -v "/mnt/nvme/h3img:/mnt/nvme/h3img" \
  -v "/mnt/nvme/h3/cache:/mnt/nvme/h3/cache:ro" \
  -v "/opt/llm/hf/minimax-h3:/opt/llm/hf/minimax-h3:ro" \
  -v "/opt/qwen4:/opt/qwen4:ro" \
  -v "/opt/ep1/serve:/opt/ep1/serve:ro" \
  -w /opt/h3img --user root --entrypoint /bin/bash "$IMG" \
  -c "source \$PYTHON_ENV_DIR/bin/activate; export PYTHONPATH=${H}:${H}/ttnn:/work/pylib; python3 -u ${SCRIPT}${ARGS_Q}" || rc=$?

if [[ "$NCARDS" -gt 1 && "${NO_RESET:-0}" != "1" ]]; then
  echo "[run_mesh] Post-ethernet teardown: resetting cards ${SEL_CARDS[*]}..."
  tt-smi -r "${SEL_CARDS[@]}"
  sleep 3
fi
exit "$rc"
