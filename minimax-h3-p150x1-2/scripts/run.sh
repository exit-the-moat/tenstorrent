#!/bin/bash
# MiniMax H3 launcher (ep6/h3 turbo): runs a command in the TT serving image (0.20.0-de59f8a, prebuilt ttnn)
# with the ep6/h3 tt_dit overlay on explicit card(s) via -d <cards> or H3_CARDS (NEVER hardcodes device 2!).
# Usage: /mnt/nvme/h3/run.sh [-n name] [-d cards] [-c] [-e VAR=val] -- <cmd...>
set -euo pipefail
IMG="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af"
NAME="h3-job"
USE_CARD=0
CARDS="${H3_CARDS:-}"
EXTRA=()
HAS_TVD=0
HAS_LOGLVL=0

while [[ $# -gt 0 && "$1" != "--" ]]; do
  case "$1" in
    -n) NAME="$2"; shift 2;;
    -d|--cards) CARDS="$2"; USE_CARD=1; shift 2;;
    -c) USE_CARD=1; shift;;
    -e)
      EXTRA+=(-e "$2")
      [[ "$2" == TT_VISIBLE_DEVICES=* ]] && HAS_TVD=1
      [[ "$2" == TT_LOGGER_LEVEL=* ]] && HAS_LOGLVL=1
      shift 2;;
    *) echo "bad arg: $1" >&2; exit 2;;
  esac
done
[[ "${1:-}" == "--" ]] && shift

DEV_ARGS=()
if [[ "$USE_CARD" == "1" ]]; then
  DEV_ARGS+=(--device /dev/tenstorrent)
  if [[ "$HAS_TVD" == "0" ]]; then
    if [[ -z "$CARDS" ]]; then
      echo "ERROR: /mnt/nvme/h3/run.sh -c requires -d <cards> or H3_CARDS=<cards> (refusing to hardcode device 2)" >&2
      exit 2
    fi
    DEV_ARGS+=(-e "TT_VISIBLE_DEVICES=${CARDS}")
  fi
fi

if [[ "$HAS_LOGLVL" == "0" ]]; then
  EXTRA+=(-e "TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-Error}")
fi

H="/home/container_app_user/tt-metal"
mkdir -p /dev/shm/h3 /mnt/nvme/h3/ttlogs /mnt/nvme/h3/tmp /mnt/nvme/h3/jit

EXTRA_MOUNTS=()
[[ -d /mnt/nvme/h3_work ]] && EXTRA_MOUNTS+=(-v /mnt/nvme/h3_work:/mnt/nvme/h3_work)
[[ -d /opt/qwen4 ]] && EXTRA_MOUNTS+=(-v /opt/qwen4:/opt/qwen4:ro)
[[ -d /opt/ep1/serve ]] && EXTRA_MOUNTS+=(-v /opt/ep1/serve:/opt/ep1/serve:ro)

CMD_STR=""
for arg in "$@"; do
  CMD_STR+="$(printf '%q ' "$arg")"
done

exec podman run --rm --name "$NAME" \
  "${DEV_ARGS[@]}" "${EXTRA[@]}" \
  --security-opt=label=disable --ipc=host --device-write-bps /dev/sda:80mb \
  --memory="${H3_MEM:-28g}" --memory-swap="${H3_MEM_SWAP:-32g}" \
  -v /dev/hugepages-1G:/dev/hugepages-1G \
  -v /mnt/nvme/h3:/mnt/nvme/h3 \
  "${EXTRA_MOUNTS[@]}" \
  -v "/mnt/nvme/h3/tt-metal/models/tt_dit:${H}/models/tt_dit:ro" \
  -v /opt/llm/hf/minimax-h3:/opt/llm/hf/minimax-h3:ro \
  -v /dev/shm/h3:/dev/shm/h3 \
  -v /mnt/nvme/h3/ttlogs:/home/container_app_user/logs \
  -v /mnt/nvme/h3/tmp:/tmp \
  -e "TT_METAL_HOME=${H}" -e "ARCH_NAME=blackhole" \
  -e "HF_HUB_OFFLINE=1" -e "TRANSFORMERS_OFFLINE=1" \
  -e "TT_METAL_INSPECTOR=0" -e "TT_METAL_CACHE=/mnt/nvme/h3/jit" \
  -e "PYTHONDONTWRITEBYTECODE=1" \
  -w /mnt/nvme/h3/w --user root --entrypoint /bin/bash "$IMG" \
  -c "source \$PYTHON_ENV_DIR/bin/activate; export PYTHONPATH=${H}:${H}/ttnn:/mnt/nvme/h3/pylib; ${CMD_STR}"