#!/bin/bash
# flash1 launcher: runs a command against the ep0 tt-metal build (read-only mount) inside the TT image.
# usage: CARDS="0" /opt/flash1/run.sh <command...>     (CARDS = TT_VISIBLE_DEVICES; caller holds the card locks)
IMG=ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af
NAME=${NAME:-flash1-job}
exec podman run --rm --name $NAME --device /dev/tenstorrent --security-opt=label=disable --ipc=host \
  -v /dev/hugepages-1G:/dev/hugepages-1G \
  -v /opt/ep0/tt-metal:/opt/ep0/tt-metal:ro \
  -v /opt/flash1:/w -v /mnt/nvme/flash1:/out -v /opt/llm/hf/qwen38-flash-next:/models/qwen38-flash-next:ro \
  -w /w --user root --entrypoint bash "$IMG" -c \
  "unset LD_LIBRARY_PATH; export TT_METAL_HOME=/opt/ep0/tt-metal TT_METAL_CACHE=/w/ttjit PYTHONPATH=/opt/ep0/tt-metal:/opt/ep0/tt-metal/ttnn:/w/model:/w PYTHONDONTWRITEBYTECODE=1 ARCH_NAME=blackhole TT_VISIBLE_DEVICES=${CARDS:-0} OMP_NUM_THREADS=${OMP:-8} OMP_WAIT_POLICY=${OMPWAIT:-PASSIVE}; source /home/container_app_user/tt-metal/python_env/bin/activate; $*"
