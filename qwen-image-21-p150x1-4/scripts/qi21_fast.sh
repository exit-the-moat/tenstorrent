#!/bin/bash
# Qwen-Image 2.1 Unified Accelerator Launcher
# Supports --model full|turbo, --mode 1c|sp2|sp4|dp2|dp4|dp2sp2, --task t2i|edit, --res WxH
set -euo pipefail

MODEL="full"
MODE="sp2"
CARDS="auto"
TASK="t2i"
TAG="qi21-fast"
PROMPTS="moat,keyart,portrait"
SEEDS="0,1"
JOBS=""
WIDTH="1920"
HEIGHT="1088"
STEPS=""
REF_RES="1024"
EXTRA_CFG="turbo=1"
WARM_FLAG="--warm"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2;;
    --mode) MODE="$2"; shift 2;;
    --cards) CARDS="$2"; shift 2;;
    --task) TASK="$2"; shift 2;;
    --tag) TAG="$2"; shift 2;;
    --prompts) PROMPTS="$2"; shift 2;;
    --seeds) SEEDS="$2"; shift 2;;
    --jobs) JOBS="$2"; shift 2;;
    --width) WIDTH="$2"; shift 2;;
    --height) HEIGHT="$2"; shift 2;;
    --res) IFS='x' read -r WIDTH HEIGHT <<< "$2"; shift 2;;
    --steps) STEPS="$2"; shift 2;;
    --ref-res) REF_RES="$2"; shift 2;;
    --extra) EXTRA_CFG="$2"; shift 2;;
    --dense) EXTRA_CFG="$EXTRA_CFG fa_sparse=0"; shift;;
    --no-warm) WARM_FLAG=""; shift;;
    --dry-run) DRY_RUN=1; shift;;
    *) echo "Unknown arg: $1" >&2; exit 2;;
  esac
done

W="/mnt/nvme/qi21_work"
RUN="$W/run.sh"
STEPS_OPT=""
[[ -n "$STEPS" ]] && STEPS_OPT="--steps $STEPS"

# Pick free cards if --cards auto
if [[ "$CARDS" == "auto" ]]; then
  if [[ "$MODE" == "1c" ]]; then
    CARDS="1"
    for c in 0 1 2 3; do
      if [[ ! -d "/opt/ep0/card${c}.lock" ]]; then CARDS="$c"; break; fi
    done
  elif [[ "$MODE" == "sp2" || "$MODE" == "dp2" ]]; then
    if [[ ! -d /opt/ep0/card0.lock && ! -d /opt/ep0/card3.lock ]]; then
      CARDS="0,3"
    elif [[ ! -d /opt/ep0/card1.lock && ! -d /opt/ep0/card2.lock ]]; then
      CARDS="1,2"
    else
      CARDS="0,3"
    fi
  else
    CARDS="0,3,1,2"
  fi
fi

run_single_worker() {
  local w_cards="$1" w_name="$2" w_tag="$3" w_prompts="$4" w_seeds="$5" w_extra="$6"
  local extra_env=()
  if [[ "$w_cards" == "0,3" || "$w_cards" == "3,0" ]]; then
    extra_env+=(-e "TT_MESH_GRAPH_DESC_PATH=/opt/qwen4/mgd_1x2_2cable.textproto" -e "QI21_SP_LINKS=4" -e "QI21_SP_TOPOLOGY=linear")
  elif [[ "$w_cards" == "1,2" || "$w_cards" == "2,1" ]]; then
    extra_env+=(-e "TT_MESH_GRAPH_DESC_PATH=/opt/ep1/serve/p150_x2_1cable_mesh_graph_descriptor.textproto" -e "QI21_SP_LINKS=2" -e "QI21_SP_TOPOLOGY=linear")
  elif [[ "$w_cards" == "0,3,1,2" ]]; then
    extra_env+=(-e "TT_MESH_GRAPH_DESC_PATH=/opt/qwen4/mgd_1x4_ring_relaxed.textproto" -e "QI21_SP_LINKS=2" -e "QI21_SP_TOPOLOGY=linear")
  fi
  if [[ "$TASK" == "t2i" ]]; then
    "$RUN" -n "$w_name" -d "$w_cards" "${extra_env[@]}" -- \
      python3 -u gen.py "$w_tag" "$w_prompts" --model "$MODEL" --seeds "$w_seeds" --width "$WIDTH" --height "$HEIGHT" $STEPS_OPT --enc card $WARM_FLAG --queue $w_extra
  else
    "$RUN" -n "$w_name" -d "$w_cards" -e "QI21_PREFIX_FID=HiFi2" "${extra_env[@]}" -- \
      python3 -u gen_refs.py "$w_tag" "$JOBS" --model "$MODEL" --width "$WIDTH" --height "$HEIGHT" --ref-resolution "$REF_RES" $STEPS_OPT $w_extra
  fi
}

if [[ "$DRY_RUN" == "1" ]]; then
  echo "DRY_RUN model=$MODEL mode=$MODE cards=$CARDS task=$TASK res=${WIDTH}x${HEIGHT} steps=${STEPS:-default} tag=$TAG extra='$EXTRA_CFG'"
  exit 0
fi

if [[ "$MODE" == "1c" || "$MODE" == "sp2" || "$MODE" == "sp4" ]]; then
  run_single_worker "$CARDS" "qi21-${MODE}-${MODEL}-${TAG}" "$TAG" "$PROMPTS" "$SEEDS" "$EXTRA_CFG"
  exit $?
fi

# Data-parallel fan-out modes: dp2 (2x 1c), dp4 (4x 1c), dp2sp2 (2x SP=2)
if [[ "$MODE" == "dp2" ]]; then
  IFS=',' read -ra WORKER_GROUPS <<< "${CARDS// /,}"
  if [[ ${#WORKER_GROUPS[@]} -ne 2 ]]; then echo "FATAL: dp2 expects 2 cards like 0,3 or 1,2" >&2; exit 2; fi
elif [[ "$MODE" == "dp4" ]]; then
  WORKER_GROUPS=(0 1 2 3)
elif [[ "$MODE" == "dp2sp2" ]]; then
  WORKER_GROUPS=("0,3" "1,2")
else
  echo "FATAL: unknown mode '$MODE'" >&2; exit 2
fi

NW=${#WORKER_GROUPS[@]}
IFS=',' read -ra SEED_ARR <<< "$SEEDS"
IFS=',' read -ra P_ARR <<< "$PROMPTS"

# Build round-robin shards of (prompt, seed)
declare -a SHARD_P SHARD_S
for ((i=0; i<NW; i++)); do SHARD_P[$i]=""; SHARD_S[$i]=""; done

if [[ ${#SEED_ARR[@]} -ge $NW ]]; then
  for idx in "${!SEED_ARR[@]}"; do
    w=$((idx % NW))
    SHARD_S[$w]="${SHARD_S[$w]:+${SHARD_S[$w]},}${SEED_ARR[$idx]}"
    SHARD_P[$w]="$PROMPTS"
  done
elif [[ ${#P_ARR[@]} -ge $NW ]]; then
  for idx in "${!P_ARR[@]}"; do
    w=$((idx % NW))
    SHARD_P[$w]="${SHARD_P[$w]:+${SHARD_P[$w]},}${P_ARR[$idx]}"
    SHARD_S[$w]="$SEEDS"
  done
else
  # Distribute (prompt, seed) sequentially: run all on each group if fewer jobs than workers
  for ((i=0; i<NW; i++)); do
    SHARD_P[$i]="${P_ARR[$((i % ${#P_ARR[@]}))]}"
    SHARD_S[$i]="${SEED_ARR[$((i % ${#SEED_ARR[@]}))]}"
  done
fi

T_START=$(date +%s.%N)
PIDS=()
LOGS=()
for ((i=0; i<NW; i++)); do
  g="${WORKER_GROUPS[$i]}"
  [[ -z "${SHARD_P[$i]}" ]] && continue
  wlog="$W/logs/${MODE}_${TAG}_w${i}.log"
  LOGS+=("$wlog")
  echo "[$MODE] worker $i cards=$g prompts=${SHARD_P[$i]} seeds=${SHARD_S[$i]}"
  run_single_worker "$g" "qi21-${MODE}-${MODEL}-${TAG}-w${i}" "${TAG}_w${i}" "${SHARD_P[$i]}" "${SHARD_S[$i]}" "$EXTRA_CFG" > "$wlog" 2>&1 &
  PIDS+=($!)
done

RC=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || RC=$?
done
T_END=$(date +%s.%N)

for ((i=0; i<${#LOGS[@]}; i++)); do
  echo "=== Worker $i (${LOGS[$i]}) ==="
  grep -E "RESULT|s[0-9]+:|warm-up" "${LOGS[$i]}" || tail -n 10 "${LOGS[$i]}"
done

python3 - "$MODE" "$MODEL" "$T_START" "$T_END" "${LOGS[@]}" <<'PY'
import json, re, sys
mode, model, t0, t1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
wall = t1 - t0
total_jobs = 0
steps = []
totals = []
for lp in sys.argv[5:]:
    for line in open(lp):
        if line.startswith("RESULT "):
            d = json.loads(line[7:])
            total_jobs += int(d.get("jobs", 0))
            if "mean_s_per_step" in d:
                steps.append(d["mean_s_per_step"])
            if "mean_total_s" in d:
                totals.append(d["mean_total_s"])
iph = total_jobs * 3600.0 / wall if wall > 0 else 0.0
print(f"CLUSTER_RESULT mode={mode} model={model} jobs={total_jobs} wall_s={wall:.2f} images_per_hour={iph:.2f} mean_total_s={sum(totals)/max(1,len(totals)):.3f} mean_s_per_step={sum(steps)/max(1,len(steps)):.4f}")
PY
exit $RC
