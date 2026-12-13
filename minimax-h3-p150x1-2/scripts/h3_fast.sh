#!/bin/bash
# Production Safe Card-Auto-Selecting MiniMax H3 Turbo Launcher (h3/turbo-merged)
# Drop-in safe replacement for /mnt/nvme/h3/run.sh & job.sh â€” NEVER hardcodes device 2!
#
# Usage:
#   /mnt/nvme/h3_work/h3_fast.sh --cards auto|0,3|1,2|0|3|0,3,1,2 --mode turbo4|full49|ref2va \
#       --bundle /path/bundle.pt [--tables /path/tables.pt] --out /path/out_prefix \
#       [--steps N] [--no-vae] [--no-mux] [--dry-run]
set -euo pipefail

IMG="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af"
LANE="${LANE:-h3_turbo}"
OWNER="${OWNER:-h3-fast}"
CARDS_REQ="auto"
MODE="turbo4"
BUNDLE=""
TABLES=""
OUT_PREFIX=""
STEPS=""
DO_VAE=1
DO_MUX=1
DRY_RUN=0
MEM="${MEM:-36g}"
VAE_FID="${H3_VAE_FID:-lofi}"
VAE_BATCH="${H3_VAE_BATCH:-4}"
SP_SHARD_J="${H3_SP_SHARD_J:-auto}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cards|-c) CARDS_REQ="$2"; shift 2;;
    --mode|-m)  MODE="$2"; shift 2;;
    --bundle)   BUNDLE="$2"; shift 2;;
    --tables)   TABLES="$2"; shift 2;;
    --out|-o)   OUT_PREFIX="$2"; shift 2;;
    --steps)    STEPS="$2"; shift 2;;
    --mem)      MEM="$2"; shift 2;;
    --no-vae)   DO_VAE=0; shift;;
    --no-mux)   DO_MUX=0; shift;;
    --dry-run)  DRY_RUN=1; shift;;
    -h|--help)
      sed -n '2,10p' "$0"; exit 0;;
    *) echo "Unknown arg: $1" >&2; exit 2;;
  esac
done

if [[ -z "$BUNDLE" || -z "$OUT_PREFIX" ]]; then
  echo "ERROR: --bundle and --out are required" >&2; exit 2
fi

ACQUIRED=()
cleanup() {
  for c in "${ACQUIRED[@]}"; do
    rm -rf "/opt/ep0/card${c}.lock"
  done
}
trap cleanup EXIT INT TERM

try_lock_cards() {
  local want=("$@")
  local got=()
  for c in "${want[@]}"; do
    local lk="/opt/ep0/card${c}.lock"
    if mkdir "$lk" 2>/dev/null; then
      echo "${OWNER} $(date +%H:%M:%S) pid=$$" > "$lk/owner"
      got+=("$c")
    else
      for g in "${got[@]}"; do rm -rf "/opt/ep0/card${g}.lock"; done
      return 1
    fi
  done
  ACQUIRED+=("${got[@]}")
  return 0
}

is_free() { [[ ! -e "/opt/ep0/card${1}.lock" ]]; }

SEL_CARDS=()
if [[ "$CARDS_REQ" == "auto" ]]; then
  if [[ "$DRY_RUN" == "1" ]]; then
    if is_free 0 && is_free 3; then SEL_CARDS=(0 3)
    elif is_free 1 && is_free 2; then SEL_CARDS=(1 2)
    else
      for c in 0 1 2 3; do
        if is_free "$c"; then SEL_CARDS=("$c"); break; fi
      done
    fi
  else
    if try_lock_cards 0 3; then SEL_CARDS=(0 3)
    elif try_lock_cards 1 2; then SEL_CARDS=(1 2)
    else
      for c in 0 1 2 3; do
        if try_lock_cards "$c"; then SEL_CARDS=("$c"); break; fi
      done
    fi
  fi
  if [[ ${#SEL_CARDS[@]} -eq 0 ]]; then
    echo "ERROR: No free Blackhole cards available (all /opt/ep0/card*.lock held)" >&2; exit 1
  fi
else
  IFS=',' read -ra SEL_CARDS <<< "$CARDS_REQ"
  if [[ "$DRY_RUN" != "1" ]]; then
    if ! try_lock_cards "${SEL_CARDS[@]}"; then
      echo "ERROR: Requested cards ($CARDS_REQ) busy:" >&2
      for c in "${SEL_CARDS[@]}"; do
        [[ -e "/opt/ep0/card${c}.lock" ]] && echo "  card$c: $(cat /opt/ep0/card${c}.lock/owner 2>/dev/null || echo locked)" >&2
      done
      exit 1
    fi
  fi
fi

CARDS_CSV=$(IFS=','; echo "${SEL_CARDS[*]}")
NCARDS=${#SEL_CARDS[@]}
SP=$NCARDS
MGD=""
SP_LINKS=1
SP_TOPO="linear"
if [[ "$NCARDS" == "2" ]]; then
  if [[ "$CARDS_CSV" == "0,3" || "$CARDS_CSV" == "3,0" ]]; then
    MGD="/opt/qwen4/mgd_1x2_2cable.textproto"
    SP_LINKS=4
  else
    MGD="/opt/ep1/serve/p150_x2_1cable_mesh_graph_descriptor.textproto"
    SP_LINKS=2
  fi
elif [[ "$NCARDS" == "4" ]]; then
  MGD="/opt/qwen4/mgd_1x4_ring_relaxed.textproto"
  SP_LINKS=2
  SP_TOPO="ring"
elif [[ "$NCARDS" != "1" ]]; then
  echo "ERROR: Unsupported card count $NCARDS (must be 1, 2, or 4)" >&2; exit 2
fi

DIT_SUB="transformer"
CACHE_RO="/mnt/nvme/h3/cache/dit"
case "$MODE" in
  turbo4) CACHE_RO="/mnt/nvme/h3/cache/dit_turbo4"; DIT_SUB="transformer" ;;
  full49) CACHE_RO="/mnt/nvme/h3/cache/dit";        DIT_SUB="transformer" ;;
  ref2va) CACHE_RO="/mnt/nvme/h3/cache/dit_ref";    DIT_SUB="transformer_ref" ;;
  *) echo "ERROR: Unknown --mode $MODE (expected turbo4|full49|ref2va)" >&2; exit 2 ;;
esac

echo "[h3_fast] cards=${CARDS_CSV} sp=${SP} links=${SP_LINKS} topo=${SP_TOPO} mgd=${MGD:-none} mode=${MODE} shard_j=${SP_SHARD_J}"

if [[ -z "$TABLES" ]]; then
  TABLES="${OUT_PREFIX}_tables.pt"
  echo "[h3_fast] building tables -> ${TABLES} (H3_TABLES_FAST=1 H3_REFINER_CARD=1)"
  if [[ "$DRY_RUN" != "1" ]]; then
    H3_REFINER_CARD=1 H3_TABLES_FAST=1 /mnt/nvme/h3/venv/bin/python3 \
      "/mnt/nvme/h3_work/pylib_${LANE}/h3_tables.py" "$BUNDLE" "$TABLES" --fast
  fi
fi

H="/home/container_app_user/tt-metal"
mkdir -p "/mnt/nvme/h3_work/jit_${LANE}" "/mnt/nvme/h3_work/logs_${LANE}" \
         "/mnt/nvme/h3_work/tmp_${LANE}" "/mnt/nvme/h3_work/cache_${LANE}" "$(dirname "$OUT_PREFIX")"

run_container() {
  local extra_env=("$@")
  local cmd="${extra_env[-1]}"
  unset 'extra_env[-1]'
  podman run --rm --name "h3-fast-$$-$(date +%s)" \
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
    "${extra_env[@]}" \
    --security-opt=label=disable --ipc=host \
    --memory="$MEM" --memory-swap="$MEM" \
    -v /dev/hugepages-1G:/dev/hugepages-1G \
    -v "/mnt/nvme/h3_work/${LANE}/models/tt_dit:${H}/models/tt_dit:ro" \
    -v "/mnt/nvme/h3_work/pylib_${LANE}:/work/pylib:ro" \
    -v "/mnt/nvme/h3_work/jit_${LANE}:/work/jit" \
    -v "/mnt/nvme/h3_work/logs_${LANE}:/home/container_app_user/logs" \
    -v "/mnt/nvme/h3_work/tmp_${LANE}:/tmp" \
    -v "/mnt/nvme/h3_work:/mnt/nvme/h3_work" \
    -v "/mnt/nvme/h3/cache:/mnt/nvme/h3/cache:ro" \
    -v "/mnt/nvme/h3/w:/mnt/nvme/h3/w:ro" \
    -v "/opt/llm/hf/minimax-h3:/opt/llm/hf/minimax-h3:ro" \
    -v "/opt/qwen4:/opt/qwen4:ro" \
    -v "/opt/ep1/serve:/opt/ep1/serve:ro" \
    -w /mnt/nvme/h3_work --user root --entrypoint /bin/bash "$IMG" \
    -c "source \$PYTHON_ENV_DIR/bin/activate; export PYTHONPATH=${H}:${H}/ttnn:/work/pylib; ${cmd}"
}

LAT_OUT="${OUT_PREFIX}_latents.pt"
STEPS_ARG=""
[[ -n "$STEPS" ]] && STEPS_ARG="--steps ${STEPS}"

DIT_ENV=(
  -e "H3_SP=${SP}"
  -e "H3_SP_LINKS=${SP_LINKS}"
  -e "H3_SP_TOPOLOGY=${SP_TOPO}"
  -e "H3_SP_ATTN=${H3_SP_ATTN:-ag}"
  -e "H3_SP_SHARD_J=${SP_SHARD_J}"
  -e "H3_FAST_NONSDPA=1"
  -e "H3_CUSTOM_FA=1"
  -e "H3_FA_MCAST=${H3_FA_MCAST:-col5}" \
    -e "H3_SDPA_SPARSE=${H3_SDPA_SPARSE:-0.35}" \
    -e "H3_SDPA_SPARSE_MODE=${H3_SDPA_SPARSE_MODE:-col2}" \
    -e "H3_SDPA_SPARSE_FIRST_BLK=${H3_SDPA_SPARSE_FIRST_BLK:-1}" \
    -e "H3_SDPA_SPARSE_LAST_BLK=${H3_SDPA_SPARSE_LAST_BLK:-49}"
  -e "H3_MM_FID=${H3_MM_FID:-lofi}"
  -e "H3_SDPA_FID=${H3_SDPA_FID:-lofi}"
  -e "H3_QKV_BF8=1"
  -e "H3_KCHUNK=512"
  -e "H3_CACHE_RO=${CACHE_RO}"
)
[[ -n "$MGD" ]] && DIT_ENV+=(-e "TT_MESH_GRAPH_DESC_PATH=${MGD}")

DIT_CMD="python3 -u /work/pylib/h3_run.py --mode loop --blocks 50 ${STEPS_ARG} --dit ${DIT_SUB} --bundle ${BUNDLE} --tables ${TABLES} --cache /mnt/nvme/h3_work/cache_${LANE}/${MODE} --out ${LAT_OUT}"
VAE_CMD="python3 -u /work/pylib/h3_vae_tt.py ${BUNDLE} ${LAT_OUT} ${OUT_PREFIX} --fast --batch ${VAE_BATCH} --fidelity ${VAE_FID} --cards ${CARDS_CSV} --cache /mnt/nvme/h3_work/cache_lin_sp2/vae_bf8"

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[DRY_RUN] DIT: ${DIT_CMD}"
  [[ "$DO_VAE" == "1" ]] && echo "[DRY_RUN] VAE: ${VAE_CMD}"
  [[ "$DO_MUX" == "1" ]] && echo "[DRY_RUN] MUX: h3_mux.py ${BUNDLE} ${LAT_OUT} ${OUT_PREFIX}_video.npy ${OUT_PREFIX}.mp4"
  exit 0
fi

# 1. Run DiT
dit_rc=0
run_container "${DIT_ENV[@]}" "$DIT_CMD" || dit_rc=$?

# Mandatory post-ethernet reset if SP > 1 (locks remain held!)
if [[ "$SP" -gt 1 ]]; then
  echo "[h3_fast] Post-ethernet teardown: resetting cards ${SEL_CARDS[*]}..."
  tt-smi -r "${SEL_CARDS[@]}"
  echo "$(date -Iseconds) h3_fast post-ethernet reset cards ${SEL_CARDS[*]} (rc=${dit_rc})" >> /opt/ep0/port10/events.log
fi
if [[ "$dit_rc" -ne 0 ]]; then
  exit "$dit_rc"
fi

# 2. Run zero-CCL /dev/shm Parallel Fast VAE on the same locked cards
if [[ "$DO_VAE" == "1" ]]; then
  run_container "$VAE_CMD"
fi

# 3. Audio decode + MP4 mux on CPU
if [[ "$DO_MUX" == "1" && "$DO_VAE" == "1" ]]; then
  /mnt/nvme/h3/venv/bin/python3 "/mnt/nvme/h3_work/pylib_${LANE}/h3_mux.py" \
    "$BUNDLE" "$LAT_OUT" "${OUT_PREFIX}_video.npy" "${OUT_PREFIX}.mp4"
fi
echo "[h3_fast] DONE -> ${OUT_PREFIX}.mp4"
