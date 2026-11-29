#!/bin/bash
# Start, stop and smoke-test the Qwen3.8-27B DFlash2 server on four Tenstorrent p150a cards (TP=4, ring).
#
#   ./serve.sh start --models DIR --cache DIR [options]    the tuned 4-card configuration (Episode 5)
#   ./serve.sh stop [--name NAME]                          clean stop; checks the mesh close line in the log
#   ./serve.sh smoke [cards...]                            open each card, run one matmul (default: 0 1 2 3)
#
# Required for a start:
#   --models DIR   contains qwen38-bf16/ (the model) and qwen38-dflash2/ (the drafter), as for the 2-card package
#   --cache DIR    tensor cache (about 23 GB for this setup); written on the first start only
# Options:
#   --lib DIR      the rebuilt libtt_metal.so + its two headers (default ./work/ttlib, made by ./build-lib.sh)
#   --prefill      the configuration of the counted prefill rows instead: the image's own libtt_metal.so, without
#                  the decode-side prefetcher switches and the drafter matmul configs (no build-lib.sh needed)
#   --work DIR     logs, kernel caches and acceptance stats (default: ./work next to this script)
#   --port N       host port on 127.0.0.1 (default 8087)
#   --name NAME    container name (default qwen38-p150x4)
#   --cpuset LIST  pin the container to these host CPUs (we measured with 0-5,8-13 on an 8-core / 16-thread CPU)
#   --env KEY=VAL  extra container variable, overrides the switch of the same name (repeatable)
#   --wait-min N   minutes to wait for READY (default 60)
#
# Every switch of the measured start is spelled out below; nothing else on the host is touched.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EP2="$(cd "$HERE/../qwen38-27b-p150-dflash2" 2>/dev/null && pwd)"
IMAGE=ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af
TTM=/home/container_app_user/tt-metal
Q=$TTM/models/demos/blackhole/qwen36
MGD=/mesh/p150_x4_ring_2ch_mesh_graph_descriptor.textproto
NAME=qwen38-p150x4; WORK="$HERE/work"; PORT=8087; WAITMIN=60; CPUSET=""; EXTRA=(); MODELS=""; CACHE=""; LIB=""; PREFILL=0

die(){ echo "serve.sh: $*" >&2; exit 2; }
parse(){
  while [ $# -gt 0 ]; do
    case "$1" in
      --models) MODELS=$2; shift 2;;
      --cache) CACHE=$2; shift 2;;
      --lib) LIB=$2; shift 2;;
      --prefill) PREFILL=1; shift;;
      --work) WORK=$2; shift 2;;
      --port) PORT=$2; shift 2;;
      --name) NAME=$2; shift 2;;
      --cpuset) CPUSET="--cpuset-cpus $2"; shift 2;;
      --wait-min) WAITMIN=$2; shift 2;;
      --env) EXTRA+=(-e "$2"); shift 2;;
      *) die "unknown option $1";;
    esac
  done
}

smoke(){
  local cards=("$@"); [ ${#cards[@]} -eq 0 ] && cards=(0 1 2 3)
  [ -n "$EP2" ] || die "../qwen38-27b-p150-dflash2 not found (its check/smoke.py is used)"
  local rc=0
  for c in "${cards[@]}"; do
    local r
    r=$(podman run --rm --device /dev/tenstorrent --security-opt=label=disable -v /dev/hugepages-1G:/dev/hugepages-1G --ipc=host \
        -v "$EP2/check/smoke.py":/smoke.py:ro -e TT_VISIBLE_DEVICES="$c" -e ARCH_NAME=blackhole -w "$TTM" --entrypoint /bin/bash "$IMAGE" \
        -c 'source "$PYTHON_ENV_DIR/bin/activate" && python -u /smoke.py' 2>&1 | grep -E "SMOKE|Timed out" | tail -1)
    echo "card $c: ${r:-no output}"
    echo "$r" | grep -q SMOKE_OK || rc=1
  done
  return $rc
}

stop(){
  local c=$NAME log
  podman ps --format '{{.Names}}' | grep -qx "$c" || { echo "$c is not running"; return 0; }
  log=$(podman inspect -f '{{range .Mounts}}{{if eq .Destination "/stats"}}{{.Source}}{{end}}{{end}}' "$c")/server.log
  local t; t=$(date +%s)
  podman stop -t 120 "$c" >/dev/null 2>&1
  echo "stopped $c in $(( $(date +%s) - t )) s"
  podman rm -f "$c" >/dev/null 2>&1
  if grep -qE "ep2-teardown: mesh closed|clean close done" "$log" 2>/dev/null; then
    echo "CLEAN_STOP $c"
  else
    echo "NO CLOSE LINE in $log: reset all four cards (tt-smi -r 0 1 2 3), then ./serve.sh smoke. If a card stays wedged, soft-reboot the host."
    return 1
  fi
}

case "${1:-}" in
  stop) shift; parse "$@"; stop; exit $?;;
  smoke) shift; smoke "$@"; exit $?;;
  start) shift;;
  ""|-h|--help) sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
  *) die "first argument: start, stop or smoke";;
esac

parse "$@"
[ -n "$EP2" ] || die "../qwen38-27b-p150-dflash2 not found: this package uses that package's patches/model_config.py and check/"
[ -n "$MODELS" ] && [ -d "$MODELS/qwen38-bf16" ] && [ -d "$MODELS/qwen38-dflash2" ] || die "--models must contain qwen38-bf16/ and qwen38-dflash2/ (see README.md)"
[ -n "$CACHE" ] || die "--cache DIR is required"
[ -e /dev/tenstorrent ] || die "/dev/tenstorrent not found: install tt-kmd"
[ -d /dev/hugepages-1G ] || die "/dev/hugepages-1G not found: enable 1 GB hugepages (4 per card)"
mkdir -p "$CACHE/tt_cache" "$WORK/stats"
MODELS=$(readlink -f "$MODELS"); CACHE=$(readlink -f "$CACHE"); WORK=$(readlink -f "$WORK")

# Fixed part of every 4-card start: TP=4 on a (1,4) mesh over the 4-cycle descriptor, ring fabric, 2 links per hop,
# the drafter at TP=4, 262,144 tokens per request and a KV pool of 8 x 262,144.
SW=(-e QWEN38_BEST=2card -e DF_DRAFT_TP=1 -e DF_DRAFT_TPN=4 -e DF_DRAFT_LM_HALF=0
    -e DF_LEN=262144 -e DF_POOL=2097152 -e DF_MAX_SEQ=262144
    -e QWEN36_CCL_AR_LINKS=2 -e QWEN36_PF_RS4_LINKS=2 -e QWEN36_PF_LMHEAD=1 -e QWEN36_PF_LMHEAD_SPLIT=14,14,14,7
    -e QWEN36_AGMM_GU_TAB=256:1,32/2560:4,28 -e DF_FABRIC=FABRIC_1D_RING
# one verify pass of 64 rows for up to 8 streams, row-tile aware chain programs, logits on card 0
    -e QWEN36_PF_TILE_ROWS=2 -e DF_SPEC_ROWS=64 -e DF_SPEC_PLAN=1:8,2:8,3:8,4:8,6:8,8:8 -e DF_PLAIN_LIVE=9
    -e QWEN36_GDN_GROUP_MAX=4 -e QWEN36_PF_LOGITS_DEV0=2 -e DF_TROW=1 -e DF_TROW_G=8
# drafter: shared KV ring + ring-write kernel, inputs staged on the card, fused conv, one verify read, candidates from
# the whole vocabulary; block-form (WY) GDN verify with shared q/k
    -e DF_BD_RING=1 -e DF_RINGK=1 -e DF_BD_CSTAGE=1 -e DF_CSTAGE1=1 -e DF_Q_DEFER=1 -e DF_DCONV=1 -e DF_VREAD1=1
    -e DF_CHAIN_ND=1 -e DF_GDN_WY=1 -e DF_WY_QKSHARE=1
# prefill: LoFi attention (judged), LoFi projections (BF4 weights: output unchanged), full 2,048-token chunks on their
# own unmasked trace
    -e QWEN36_SDPA_PF_FID=lofi -e DF_CHUNK_FULL=1 -e QWEN36_PF_PROJ_FID=gin,ain,gout,aout)
LIBMOUNT=()
if [ "$PREFILL" = 1 ]; then
  CFG=prefill; JIT="$WORK/jit"; SW+=(-e QWEN36_PF_GCB_KB=400)
else
  CFG=final; JIT="$WORK/jit-lib"; LIB=${LIB:-$WORK/ttlib}
  for f in libtt_metal.so tensor_prefetcher_request.hpp tensor_prefetcher_manager.hpp; do
    [ -f "$LIB/$f" ] || die "$LIB/$f missing: run ./build-lib.sh $LIB first (or start with --prefill)"
  done
  LIB=$(readlink -f "$LIB")
  # the decode side: prefetcher fed in 1,024-byte request pages (the rebuilt library), a fixed K-block width per K,
  # 10 request pages per batch, the LM head split 8/8/8/1, a 450 KB global buffer; explicit 1D matmul configs for
  # the drafter. The headers go in too: the JIT kernel cache does not key on them, so it gets its own folder.
  SW+=(-e QWEN36_PF_GCB_KB=450 -e QWEN36_PF_IBW=free -e QWEN36_PF_IBW_TAB=5120:80,1536:16 -e QWEN36_PF_RPB=10
       -e QWEN36_PF_LMHEAD_SPLIT=8,8,8,1 -e DF_DRAFT_1D=32,lm=0 -e DF_DRAFT_1D64=64,down=32,conv=110,lm=0)
  LIBMOUNT=(-v "$LIB/libtt_metal.so":$TTM/build_Release/lib/libtt_metal.so:ro
            -v "$LIB/libtt_metal.so":$TTM/build_Release/tt_metal/libtt_metal.so:ro
            -v "$LIB/tensor_prefetcher_request.hpp":$TTM/tt_metal/impl/buffers/tensor_prefetcher_request.hpp:ro
            -v "$LIB/tensor_prefetcher_manager.hpp":$TTM/tt_metal/impl/buffers/tensor_prefetcher_manager.hpp:ro)
fi
mkdir -p "$JIT"
# The image runs as its own unprivileged user, which must be able to write these folders.
chmod a+rwx "$CACHE" "$CACHE/tt_cache" "$JIT" "$WORK/stats"

CBASE=/home/container_app_user/cache_root
podman rm -f "$NAME" >/dev/null 2>&1
# shellcheck disable=SC2086
podman run -d --name "$NAME" $CPUSET --device /dev/tenstorrent --security-opt=label=disable \
  -v /dev/hugepages-1G:/dev/hugepages-1G --ipc=host -p 127.0.0.1:"$PORT":8080 \
  -v "$MODELS/qwen38-bf16":/models/qwen38-bf16:ro -v "$MODELS/qwen38-dflash2":/models/qwen38-dflash2:ro \
  -v "$CACHE":$CBASE -v "$JIT":/jit -v "$WORK/stats":/stats \
  -v "$HERE/qwen36":$Q:ro -v "$EP2/patches/model_config.py":$TTM/models/tt_transformers/tt/model_config.py:ro \
  -v "$HERE/patches/p150_x4_ring_2ch_mesh_graph_descriptor.textproto":$MGD:ro ${LIBMOUNT[@]+"${LIBMOUNT[@]}"} \
  -e QWEN36_LAZY_LOAD=1 -e TT_METAL_CACHE=/jit -e ARCH_NAME=blackhole -e HF_MODEL=/models/qwen38-bf16 \
  -e TT_CACHE_PATH=$CBASE/tt_cache/qwen38-p150x4-naivebf4 -e TORCHDYNAMO_DISABLE=1 \
  -e TT_VISIBLE_DEVICES=0,1,2,3 -e MESH_DEVICE="(1,4)" -e TT_MESH_GRAPH_DESC_PATH=$MGD -e DF_STATS=/stats/stats.jsonl \
  "${SW[@]}" ${EXTRA[@]+"${EXTRA[@]}"} \
  -w $TTM --entrypoint /bin/bash "$IMAGE" -c \
  'source "$PYTHON_ENV_DIR/bin/activate" && mkdir -p "$TT_CACHE_PATH" && export PYTHONPATH=/home/container_app_user/tt-metal:$PYTHONPATH && exec python -u '"$Q"'/ep2_dflash/df_server.py' >/dev/null \
  || die "podman run failed"
LOG="$WORK/stats/server.log"
nohup podman logs -f "$NAME" > "$LOG" 2>&1 &
echo "started $NAME: configuration $CFG, port 127.0.0.1:$PORT, log $LOG"
for _ in $(seq 1 $(( WAITMIN * 3 ))); do
  s=$(curl -s -m 5 "http://127.0.0.1:$PORT/health" 2>/dev/null)
  case "$s" in
    *'"ready"'*) echo "READY"; exit 0;;
    *FAILED*) echo "NOT READY (bring-up failed)"; tail -40 "$LOG"; exit 1;;
  esac
  podman ps --format '{{.Names}}' | grep -qx "$NAME" || { echo "NOT READY (container died)"; tail -40 "$LOG"; exit 1; }
  sleep 20
done
echo "NOT READY (timeout after $WAITMIN min): see $LOG"
exit 1
