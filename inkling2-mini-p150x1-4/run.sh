#!/bin/bash
# Run one Inkling-2-Mini command on 1, 2 or 4 Tenstorrent p150a cards, inside the TT image's toolchain.
#
#   ./run.sh [--setup one|ep2|ep4] [--cards LIST] [--name NAME] <command...>
#
#   --setup one   1 card (default; card 0 unless --cards N)
#   --setup ep2   2 cards, expert parallel (default cards 0,1; we used the pair with two cables between them)
#   --setup ep4   4 cards, expert parallel on the 1x4 ring (default cards 0,1,2,3)
#
# Required environment:
#   TT_METAL_DIR  a built tt-metal 70222e90 + the Episode 0 patch (../fish-drama3-p150/setup/build.sh builds it);
#                 mounted read-only at the same path inside the container
#   MODEL_DIR     your download of thinkingmachines/Inkling-2-Mini (mounted read-only as /models/inkling-2-mini)
#   OUT_DIR       a fast disk for weight caches, kernel cache, inputs and outputs (mounted as /out; 60-80 GB)
#
# The command runs in /w (= port/ of this folder), e.g.
#   ./run.sh python /inputs/make_inputs.py
#   ./run.sh --setup ep4 env INK_L=10240 DR_N=1024 DR_G=64 python dec_rate.py
# The setup's own variables (INK_SCHEME, INK_TP, ...) are exported first; put your own in front of the command with
# `env KEY=VAL ...` to add or override them.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE=ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af
SETUP=one; CARDS=""; NAME=inkling-job
while [ $# -gt 0 ]; do
  case "$1" in
    --setup) SETUP=$2; shift 2;;
    --cards) CARDS=$2; shift 2;;
    --name) NAME=$2; shift 2;;
    -h|--help) sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) break;;
  esac
done
[ $# -gt 0 ] || { echo "run.sh: no command (see --help)" >&2; exit 2; }
: "${TT_METAL_DIR:?set TT_METAL_DIR to the built tt-metal of ../fish-drama3-p150}"
: "${MODEL_DIR:?set MODEL_DIR to your thinkingmachines/Inkling-2-Mini download}"
: "${OUT_DIR:?set OUT_DIR to a directory on a fast disk}"
# Every setup: the grouped prefill expert kernel and 2,048-token prefill chunks (the counted prefill path).
SETENV="INK_PF_PFG=1 INK_PF_CHUNK=2048"
case $SETUP in
  one) CARDS=${CARDS:-0};;
  ep2) CARDS=${CARDS:-0,1}; SETENV="INK_SCHEME=ep INK_TP=2 $SETENV";;
  ep4) CARDS=${CARDS:-0,1,2,3}
       SETENV="INK_SCHEME=ep INK_TP=4 INK_CACHE_TP=/out/cache_tp4 TT_MESH_GRAPH_DESC_PATH=/w/mgd_1x4_ring.textproto $SETENV";;
  *) echo "run.sh: --setup must be one, ep2 or ep4" >&2; exit 2;;
esac
mkdir -p "$OUT_DIR"
exec podman run --rm --name "$NAME" --ulimit memlock=-1:-1 --device /dev/tenstorrent --security-opt=label=disable --ipc=host \
  -v /dev/hugepages-1G:/dev/hugepages-1G -v "$TT_METAL_DIR":"$TT_METAL_DIR":ro \
  -v "$HERE/port":/w -v "$HERE/inputs":/inputs:ro -v "$OUT_DIR":/out -v "$MODEL_DIR":/models/inkling-2-mini:ro \
  -w /w --user root --entrypoint bash "$IMAGE" -c \
  "unset LD_LIBRARY_PATH; export INK_MODEL=/models/inkling-2-mini TT_METAL_HOME=$TT_METAL_DIR TT_METAL_CACHE=/out/ttjit \
   PYTHONPATH=$TT_METAL_DIR:$TT_METAL_DIR/ttnn:/w PYTHONDONTWRITEBYTECODE=1 ARCH_NAME=blackhole TT_VISIBLE_DEVICES=$CARDS \
   OMP_NUM_THREADS=\${OMP:-4} OMP_WAIT_POLICY=PASSIVE TT_METAL_INSPECTOR=0 INK_KDIR=/w/kernels $SETENV; \
   source /home/container_app_user/tt-metal/python_env/bin/activate; $*"
