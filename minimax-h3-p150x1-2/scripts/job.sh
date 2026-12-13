#!/bin/bash
# MiniMax H3 card-aware turbo job runner (backward-compatible with original ep6/h3 job.sh).
# Usage: job.sh <tag> <timeout_s> [ENV=val ...] -- <python args...>
#
# Automatic card-pair & turbo routing (100% overridable via env or H3_CARDS / H3_TURBO_DEFAULT=0 / H3_VAE_FAST=0):
#   - DiT (h3_run.py):     auto-picks free 2-card pair (0,3 4-link -> 1,2 2-link -> single free card 0,3,1,2)
#                          + SP=2 H3_FAST_NONSDPA=1 H3_CUSTOM_FA=1 H3_SP_ATTN=ag H3_SP_SHARD_J=auto
#                          + post-ethernet tt-smi -r before lock release!
#   - VAE (h3_vae_tt.py):  auto-picks free 2-card pair (0,3 -> 1,2 -> single free card)
#                          + --fast (bf8 LoFi B=4, /dev/shm zero-copy handoff)
#   - 1-card helpers (h3_vit_tt.py, h3_te_tt.py, h3_venc_tt.py, etc.):
#                          auto-picks best free single card (0 Gen3 x16 -> 3 -> 1 -> 2)
set -uo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <tag> <timeout_s> [ENV=val ...] -- <python args...>" >&2
  exit 2
fi

TAG="$1"
TO="$2"
shift 2

SCRIPT="${SCRIPT:-/mnt/nvme/h3/pylib/h3_run.py}"
declare -A USER_ENV_SET=()
USER_ENV_ARGS=()

while [[ $# -gt 0 && "$1" != "--" ]]; do
  kv="$1"
  key="${kv%%=*}"
  val="${kv#*=}"
  USER_ENV_SET["$key"]=1
  USER_ENV_ARGS+=(-e "$kv")
  case "$key" in
    H3_CARDS) H3_CARDS_VAL="$val";;
    H3_TURBO_DEFAULT) H3_TURBO_VAL="$val";;
    H3_VAE_FAST) H3_VAE_FAST_VAL="$val";;
    H3_SP) H3_SP_USER="$val";;
  esac
  shift
done
[[ "${1:-}" == "--" ]] && shift

H3_CARDS_VAL="${H3_CARDS_VAL:-${H3_CARDS:-}}"
H3_TURBO_VAL="${H3_TURBO_VAL:-${H3_TURBO_DEFAULT:-1}}"
H3_VAE_FAST_VAL="${H3_VAE_FAST_VAL:-${H3_VAE_FAST:-1}}"
SCRIPT_BASE="$(basename "$SCRIPT")"

if [[ "$SCRIPT_BASE" == "h3_run.py" ]]; then
  JOB_TYPE="dit"
elif [[ "$SCRIPT_BASE" == "h3_vae_tt.py" ]]; then
  JOB_TYPE="vae"
else
  JOB_TYPE="helper1"
fi

# Respect explicit H3_SP=1 or H3_TURBO_DEFAULT=0 as single-card request when H3_CARDS not given
if [[ "$JOB_TYPE" == "dit" && -z "$H3_CARDS_VAL" && ( "${H3_SP_USER:-${H3_SP:-}}" == "1" || "$H3_TURBO_VAL" == "0" ) ]]; then
  WANT_SINGLE=1
else
  WANT_SINGLE=0
fi

cd /mnt/nvme/h3/w

ACQUIRED=()
DID_ETH_RUN=0
FINAL_RC=1

cleanup() {
  trap - EXIT INT TERM
  podman rm -f "h3-${TAG}" >/dev/null 2>&1 || true
  if [[ "$DID_ETH_RUN" == "1" && "${#ACQUIRED[@]}" -gt 1 ]]; then
    echo "[h3 job] Post-ethernet teardown: resetting cards ${ACQUIRED[*]}..."
    local _rst_wait=0
    while ! mkdir /opt/ep0/tt_smi_reset.lock 2>/dev/null; do
      sleep 1
      _rst_wait=$((_rst_wait + 1))
      [[ $_rst_wait -gt 60 ]] && break
    done
    tt-smi -r "${ACQUIRED[@]}" || { sleep 2; tt-smi -r "${ACQUIRED[@]}" || true; }
    rm -rf /opt/ep0/tt_smi_reset.lock
    echo "$(date '+%F %T') h3: post-ethernet reset cards ${ACQUIRED[*]} ($TAG rc=$FINAL_RC)" >> /opt/ep0/port10/events.log
  fi
  if [[ "${#ACQUIRED[@]}" -gt 0 ]]; then
    for c in "${ACQUIRED[@]}"; do
      rm -rf "/opt/ep0/card${c}.lock"
    done
    echo "$(date '+%F %T') h3: locks ${ACQUIRED[*]} released ($TAG rc=$FINAL_RC)" >> /opt/ep0/port10/events.log
    ACQUIRED=()
  fi
}
trap cleanup EXIT INT TERM

try_acquire_cards() {
  local want=("$@")
  local got=()
  for c in "${want[@]}"; do
    if mkdir "/opt/ep0/card${c}.lock" 2>/dev/null; then
      got+=("$c")
    else
      for g in "${got[@]}"; do
        rm -rf "/opt/ep0/card${g}.lock"
      done
      return 1
    fi
  done
  local csv
  csv="$(IFS=','; echo "${got[*]}")"
  for c in "${got[@]}"; do
    echo "h3 (minimax-h3, cards ${csv}, ${JOB_TYPE}) $(date '+%F %T') ${TAG} pid=$$" > "/opt/ep0/card${c}.lock/owner"
  done
  ACQUIRED=("${got[@]}")
  echo "$(date '+%F %T') h3: locks ${ACQUIRED[*]} taken ($TAG, $JOB_TYPE, $SCRIPT_BASE)" >> /opt/ep0/port10/events.log
  return 0
}

# Wait for global pause flags & acquire card lock(s)
while true; do
  while [[ -e /opt/ep0/card.wanted || -e /opt/ep0/card.lock ]]; do
    sleep 10
  done

  if [[ -n "$H3_CARDS_VAL" ]]; then
    # Normalize 4-card order to closed ring 0,3,1,2 for DiT
    NORM_CARDS="$H3_CARDS_VAL"
    if [[ "$JOB_TYPE" == "dit" && ( "$H3_CARDS_VAL" == "0,1,2,3" || "$H3_CARDS_VAL" == "0,3,1,2" ) ]]; then
      NORM_CARDS="0,3,1,2"
    fi
    IFS=',' read -ra EXPLICIT_LIST <<< "$NORM_CARDS"
    if try_acquire_cards "${EXPLICIT_LIST[@]}"; then
      break
    fi
  elif [[ ( "$JOB_TYPE" == "dit" || "$JOB_TYPE" == "vae" ) && "$WANT_SINGLE" == "0" ]]; then
    # Preferred order: 2-cable 4-link pair (0,3) -> 1-cable 2-link pair (1,2) -> single free card (0,3,1,2)
    if try_acquire_cards 0 3; then
      break
    elif try_acquire_cards 1 2; then
      break
    elif try_acquire_cards 0; then
      break
    elif try_acquire_cards 3; then
      break
    elif try_acquire_cards 1; then
      break
    elif try_acquire_cards 2; then
      break
    fi
  else
    # Single-card helper (TE/ViT/VEnc/1-card DiT): Gen3 x16 Card 0 first -> 3 -> 1 -> 2
    if try_acquire_cards 0; then
      break
    elif try_acquire_cards 3; then
      break
    elif try_acquire_cards 1; then
      break
    elif try_acquire_cards 2; then
      break
    fi
  fi
  sleep 10
done

CARDS_CSV="$(IFS=','; echo "${ACQUIRED[*]}")"
NCARDS="${#ACQUIRED[@]}"
AUTO_ENV_ARGS=()

add_default_env() {
  local key="$1"
  local val="$2"
  if [[ -z "${USER_ENV_SET[$key]+x}" && -z "${!key+x}" ]]; then
    AUTO_ENV_ARGS+=(-e "${key}=${val}")
  fi
}

# Forward relevant caller shell H3_* env vars into container if not already passed before --
for k in $(compgen -e H3_ || true); do
  if [[ "$k" != "H3_CARDS" && "$k" != "H3_TURBO_DEFAULT" && "$k" != "H3_DRY_RUN" && -z "${USER_ENV_SET[$k]+x}" ]]; then
    AUTO_ENV_ARGS+=(-e "${k}=${!k}")
  fi
done

if [[ "$JOB_TYPE" == "dit" ]]; then
  if [[ "$H3_TURBO_VAL" != "0" ]]; then
    add_default_env H3_FAST_NONSDPA 1
    add_default_env H3_CUSTOM_FA 1
    add_default_env H3_FA_MCAST col5
    add_default_env H3_QKV_BF8 1
    add_default_env H3_MM_FID lofi
    add_default_env H3_SDPA_FID lofi
    add_default_env H3_QCHUNK 256
    add_default_env H3_KCHUNK 512
    add_default_env H3_SDPA_SPARSE 0.35
    add_default_env H3_SDPA_SPARSE_MODE "${H3_SDPA_SPARSE_MCAST:-col2}"
    add_default_env H3_SDPA_SPARSE_FIRST_BLK 1
    add_default_env H3_SDPA_SPARSE_LAST_BLK 49
  fi
  add_default_env H3_SP "$NCARDS"
  if [[ "$NCARDS" -gt 1 ]]; then
    if [[ "$CARDS_CSV" == "0,3" || "$CARDS_CSV" == "3,0" ]]; then
      MGD="/opt/qwen4/mgd_1x2_2cable.textproto"
      LINKS=4
      TOPO="linear"
    elif [[ "$NCARDS" -eq 2 ]]; then
      MGD="/opt/ep1/serve/p150_x2_1cable_mesh_graph_descriptor.textproto"
      LINKS=2
      TOPO="linear"
    elif [[ "$NCARDS" -eq 4 ]]; then
      MGD="/opt/qwen4/mgd_1x4_ring_relaxed.textproto"
      LINKS=2
      TOPO="ring"
    else
      echo "ERROR: unsupported multi-card count NCARDS=$NCARDS ($CARDS_CSV)" >&2
      FINAL_RC=2
      exit 2
    fi
    add_default_env H3_SP_ATTN ag
    add_default_env H3_SP_LINKS "$LINKS"
    add_default_env H3_SP_TOPOLOGY "$TOPO"
    add_default_env H3_SP_SHARD_J auto
    add_default_env TT_MESH_GRAPH_DESC_PATH "$MGD"
    DID_ETH_RUN=1
  fi
elif [[ "$JOB_TYPE" == "vae" ]]; then
  if [[ "$H3_VAE_FAST_VAL" != "0" ]]; then
    add_default_env H3_VAE_FAST 1
    add_default_env H3_VAE_FID lofi
  fi
  if [[ "$NCARDS" -gt 1 ]]; then
    add_default_env H3_VAE_CARDS "$CARDS_CSV"
  fi
fi

echo "[h3 job] tag=$TAG type=$JOB_TYPE cards=$CARDS_CSV script=$SCRIPT_BASE turbo_default=$H3_TURBO_VAL"

if [[ "${H3_DRY_RUN:-0}" == "1" ]]; then
  echo "[h3 job DRY_RUN] /mnt/nvme/h3/run.sh -n h3-$TAG -d $CARDS_CSV ${AUTO_ENV_ARGS[*]} ${USER_ENV_ARGS[*]} -- python $SCRIPT $*"
  DID_ETH_RUN=0
  FINAL_RC=0
  echo JOB_DONE
  exit 0
fi

timeout "$TO" /mnt/nvme/h3/run.sh -n "h3-${TAG}" -d "$CARDS_CSV" \
  "${AUTO_ENV_ARGS[@]}" "${USER_ENV_ARGS[@]}" \
  -- python "$SCRIPT" "$@"
FINAL_RC=$?

cleanup
if [[ "$FINAL_RC" -eq 0 ]]; then
  echo JOB_DONE
else
  echo "JOB_FAILED rc=$FINAL_RC"
fi
exit "$FINAL_RC"