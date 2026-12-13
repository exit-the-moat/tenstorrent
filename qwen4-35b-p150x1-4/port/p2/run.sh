#!/bin/bash
# qwen4 launcher (P2-prep): flash1 launcher with /opt/qwen4 as /w, NVMe cache/logs, inspector off.
# usage: CARDS="1" /opt/qwen4/run.sh <command...>     (CARDS = TT_VISIBLE_DEVICES; caller holds the card locks)
IMG=ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af
NAME=${NAME:-qwen4-job}
mkdir -p /mnt/nvme/qwen4-cache/ttjit /mnt/nvme/qwen4-cache/ttlogs
exec podman run --rm --name $NAME --ulimit memlock=-1:-1 --device /dev/tenstorrent --security-opt=label=disable --ipc=host \
  -v /dev/hugepages-1G:/dev/hugepages-1G \
  -v /opt/ep0/tt-metal:/opt/ep0/tt-metal:ro \
  -v /opt/qwen4:/w -v /mnt/nvme/qwen4-cache:/out -v ${MODEL:-/opt/llm/hf/qwen4-35b-a3b-fp8}:/models/${MODEL_NAME:-qwen4}:ro \
  -w /w --user root --entrypoint bash "$IMG" -c \
  "unset LD_LIBRARY_PATH; export FLASH_MODEL=/models/${MODEL_NAME:-qwen4} TT_METAL_HOME=/opt/ep0/tt-metal TT_METAL_CACHE=/out/ttjit TT_METAL_LOGS_PATH=/out/ttlogs TT_METAL_INSPECTOR=0 PYTHONPATH=/opt/ep0/tt-metal:/opt/ep0/tt-metal/ttnn:/w/model:/w PYTHONDONTWRITEBYTECODE=1 ARCH_NAME=blackhole TT_VISIBLE_DEVICES=${CARDS:-1} OMP_NUM_THREADS=${OMP:-8} OMP_WAIT_POLICY=${OMPWAIT:-PASSIVE}; source /home/container_app_user/tt-metal/python_env/bin/activate; $*"
