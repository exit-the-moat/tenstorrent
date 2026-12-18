#!/bin/bash
# Safe single-card container runner for MiniMax-H3-Image helper jobs (TE, ViT, Venc).
# Usage: run_card.sh <card_id> <script_path> <tag> [script args...]
set -euo pipefail

CARD="$1"
SCRIPT="$2"
TAG="$3"
shift 3

IMG="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af"
H="/home/container_app_user/tt-metal"
MEM="${MEM:-40g}"

# Acquire lock only if caller hasn't already locked this card (H3IMG_LOCKED_CARDS)
OWN_LOCK=0
if [[ ",${H3IMG_LOCKED_CARDS:-}," != *",${CARD},"* ]]; then
  LK="/opt/ep0/card${CARD}.lock"
  if ! mkdir "$LK" 2>/dev/null; then
    echo "ERROR: card${CARD} is locked by $(cat "$LK/owner" 2>/dev/null || echo unknown)" >&2
    exit 1
  fi
  echo "h3img-${TAG} $(date +%H:%M:%S) pid=$$" > "$LK/owner"
  OWN_LOCK=1
  trap 'rm -rf "/opt/ep0/card${CARD}.lock"' EXIT INT TERM
fi

mkdir -p /opt/h3img/jit /opt/h3img/logs /opt/h3img/tmp

ARGS_Q=""
for a in "$@"; do
  ARGS_Q+=" $(printf '%q' "$a")"
done

podman run --rm --name "h3img-${TAG}-$$-$(date +%s)" \
  --device /dev/tenstorrent \
  -e "TT_VISIBLE_DEVICES=${CARD}" \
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
  -w /opt/h3img --user root --entrypoint /bin/bash "$IMG" \
  -c "source \$PYTHON_ENV_DIR/bin/activate; export PYTHONPATH=${H}:${H}/ttnn:/work/pylib; python3 -u ${SCRIPT}${ARGS_Q}"
