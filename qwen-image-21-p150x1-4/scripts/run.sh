#!/bin/bash
# Isolated runner for Qwen-Image 2.1 supporting 1c (0,1,2,3), 2c (1,2 [2-link] or 0,3 [4-link]), and 4c Ring (0,3,1,2).
# Usage: /mnt/nvme/qi21_work/run.sh [-n name] [-d 0|1|2|3|1,2|0,3|0,3,1,2] [-e K=V] [--no-lock] -- <cmd...>
set -euo pipefail

IMG="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af"
NAME="qi21w-$$"
CARDS="1"
DO_LOCK=1
MEM="${QI21_MEM:-28g}"
SWAP="${QI21_SWAP:-32g}"
EXTRA=()
HAS_MGD=0
HAS_LINKS=0
HAS_LOGLVL=0

while [[ $# -gt 0 && "$1" != "--" ]]; do
  case "$1" in
    -n) NAME="$2"; shift 2;;
    -d|--cards) CARDS="$2"; shift 2;;
    --mem) MEM="$2"; shift 2;;
    --no-lock) DO_LOCK=0; shift;;
    -e)
      EXTRA+=(-e "$2")
      [[ "$2" == TT_MESH_GRAPH_DESC_PATH=* ]] && HAS_MGD=1
      [[ "$2" == QI21_SP_LINKS=* ]] && HAS_LINKS=1
      [[ "$2" == TT_LOGGER_LEVEL=* ]] && HAS_LOGLVL=1
      shift 2;;
    *) echo "bad arg: $1" >&2; exit 2;;
  esac
done
[[ "${1:-}" == "--" ]] && shift

IS_MULTI=0
DEFAULT_MGD=""
DEFAULT_LINKS=""
case "$CARDS" in
  0) LOCK_CARDS=(0);;
  1) LOCK_CARDS=(1);;
  2) LOCK_CARDS=(2);;
  3) LOCK_CARDS=(3);;
  1,2|2,1)
    CARDS="1,2"; LOCK_CARDS=(1 2); IS_MULTI=1
    DEFAULT_MGD="/opt/ep1/serve/p150_x2_1cable_mesh_graph_descriptor.textproto"
    DEFAULT_LINKS="2";;
  0,3|3,0)
    CARDS="0,3"; LOCK_CARDS=(0 3); IS_MULTI=1
    DEFAULT_MGD="/opt/qwen4/mgd_1x2_2cable.textproto"
    DEFAULT_LINKS="4";;
  0,3,1,2|4|all)
    CARDS="0,3,1,2"; LOCK_CARDS=(0 3 1 2); IS_MULTI=1
    DEFAULT_MGD="/opt/qwen4/mgd_1x4_ring_relaxed.textproto"
    DEFAULT_LINKS="2";;
  *) echo "FATAL: unsupported card selection '$CARDS' (allowed: 0, 1, 2, 3, 1,2, 0,3, 0,3,1,2)" >&2; exit 2;;
esac

EVLOG="/opt/ep0/port10/events.log"
ACQUIRED=()

cleanup() {
  local rc=$?
  rm -rf /dev/shm/qi21_* 2>/dev/null || true
  if [[ "$IS_MULTI" == "1" && "$DO_LOCK" == "1" && ${#ACQUIRED[@]} -gt 1 ]]; then
    echo "$(date '+%Y-%m-%d %H:%M:%S') qi21: post-ethernet tt-smi -r ${ACQUIRED[*]} ($NAME rc=$rc)" >> "$EVLOG"
    flock -w 120 /opt/ep0/tt_smi_reset.lock tt-smi -r "${ACQUIRED[@]}" >/dev/null 2>&1 || true
    sleep 3
  fi
  if [[ ${#ACQUIRED[@]} -gt 0 ]]; then
    for c in "${ACQUIRED[@]}"; do
      rm -rf "/opt/ep0/card${c}.lock" 2>/dev/null || true
    done
    echo "$(date '+%Y-%m-%d %H:%M:%S') qi21: locks ${ACQUIRED[*]} released ($NAME rc=$rc)" >> "$EVLOG"
  fi
  exit $rc
}
trap cleanup EXIT

if [[ "$DO_LOCK" == "1" ]]; then
  for c in "${LOCK_CARDS[@]}"; do
    waited=0
    while ! mkdir "/opt/ep0/card${c}.lock" 2>/dev/null; do
      if (( waited >= 600 )); then
        echo "FATAL: timed out waiting for /opt/ep0/card${c}.lock" >&2
        exit 3
      fi
      sleep 2
      waited=$((waited + 2))
    done
    echo "qi21:$NAME:$$" > "/opt/ep0/card${c}.lock/owner"
    ACQUIRED+=("$c")
  done
  echo "$(date '+%Y-%m-%d %H:%M:%S') qi21: locks ${ACQUIRED[*]} taken ($NAME cards=$CARDS)" >> "$EVLOG"
fi

if [[ "$IS_MULTI" == "1" && "${QI21_PRE_RESET:-1}" == "1" ]]; then
  echo "$(date '+%Y-%m-%d %H:%M:%S') qi21: pre-ethernet tt-smi -r ${LOCK_CARDS[*]} ($NAME)" >> "$EVLOG"
  flock -w 120 /opt/ep0/tt_smi_reset.lock tt-smi -r "${LOCK_CARDS[@]}" >/dev/null 2>&1 || true
  sleep 3
fi

if [[ "$HAS_LOGLVL" == "0" ]]; then
  EXTRA+=(-e "TT_LOGGER_LEVEL=Error")
fi
if [[ "$IS_MULTI" == "1" ]]; then
  [[ "$HAS_MGD" == "0" ]] && EXTRA+=(-e "TT_MESH_GRAPH_DESC_PATH=$DEFAULT_MGD")
  [[ "$HAS_LINKS" == "0" ]] && EXTRA+=(-e "QI21_SP_LINKS=$DEFAULT_LINKS")
fi

H="/home/container_app_user/tt-metal"
W="/mnt/nvme/qi21_work"
mkdir -p "$W/cache" "$W/cache_turbo" "$W/jit" "$W/logs" "$W/tmp" "$W/out" "$W/hf_home" "$W/ref_turbo"

podman run --rm --name "$NAME" \
  --device /dev/tenstorrent \
  --security-opt=label=disable --ipc=host --device-write-bps /dev/sda:80mb \
  --memory="$MEM" --memory-swap="$SWAP" \
  -v /dev/hugepages-1G:/dev/hugepages-1G \
  -v "$W:$W" \
  -v /mnt/nvme/qi21/cache:/mnt/nvme/qi21/cache:ro \
  -v /mnt/nvme/qi21/edit/enc_bf16:/mnt/nvme/qi21/edit/enc_bf16:ro \
  -v /mnt/nvme/qi21/edit/refcache:/mnt/nvme/qi21/edit/refcache:ro \
  -v /mnt/nvme/qi21/edit/ref:/mnt/nvme/qi21/edit/ref:ro \
  -v /mnt/nvme/qi21/edit/inputs:/mnt/nvme/qi21/edit/inputs:ro \
  -v /mnt/nvme/qi21/edit/edit_jobs.json:/mnt/nvme/qi21/edit/edit_jobs.json:ro \
  -v /mnt/nvme/qi21/edit/out:/mnt/nvme/qi21/edit/out:ro \
  -v /opt/ep3/qi21/ref:/opt/ep3/qi21/ref:ro \
  -v /opt/ep3/qi21/prompts.json:/opt/ep3/qi21/prompts.json:ro \
  -v /opt/ep3/qi21/out:/opt/ep3/qi21/out:ro \
  -v /opt/ep1/serve/p150_x2_1cable_mesh_graph_descriptor.textproto:/opt/ep1/serve/p150_x2_1cable_mesh_graph_descriptor.textproto:ro \
  -v /opt/qwen4/mgd_1x2_2cable.textproto:/opt/qwen4/mgd_1x2_2cable.textproto:ro \
  -v /opt/qwen4/mgd_1x4_ring_relaxed.textproto:/opt/qwen4/mgd_1x4_ring_relaxed.textproto:ro \
  -v /opt/llm/hf/qwen-image-2.1:/models/qwen-image-2.1:ro \
  -v /opt/llm/hf/qwen-image-2.1-turbo:/models/qwen-image-2.1-turbo:ro \
  -v "$W/tmp:/tmp" \
  -v "$W/hf_home:/root/.cache" \
  -e "TT_METAL_HOME=$H" \
  -e "ARCH_NAME=blackhole" \
  -e "HF_HUB_OFFLINE=1" \
  -e "TRANSFORMERS_OFFLINE=1" \
  -e "HF_HOME=/root/.cache/hf" \
  -e "TT_VISIBLE_DEVICES=$CARDS" \
  -e "TT_METAL_INSPECTOR=0" \
  -e "TT_METAL_LOGS_PATH=$W/logs" \
  -e "TT_METAL_CACHE=$W/jit" \
  -e "QI21_CACHE=$W/cache" \
  -e "QI21_TURBO_CACHE=$W/cache_turbo" \
  -e "QI21_CACHE_RO=/mnt/nvme/qi21/cache" \
  -e "QI21_ENC_CACHE=/mnt/nvme/qi21/edit/enc_bf16" \
  -e "QI21_REFCACHE=/mnt/nvme/qi21/edit/refcache" \
  -e "PYTHONDONTWRITEBYTECODE=1" \
  "${EXTRA[@]}" \
  -w "$W/src" --user root --entrypoint /bin/bash "$IMG" \
  -c "source \$PYTHON_ENV_DIR/bin/activate; export PYTHONPATH=$H:$H/ttnn:$W/src; $*"
