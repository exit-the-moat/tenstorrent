#!/bin/bash
# DFlash2 AL/spec job launcher: target model (/models/qwen4, head + embed) AND draft checkpoint
# (/models/df2) mounted read-only. Copies /opt/qwen4/run.sh with the extra mount; nothing in the
# shared launcher changes. Caller holds the card lock and wraps this in timeout.
# Knobs (defaults in brackets): N, PROMPTS, LONG, TAG, TAPSEL, MAXSTEPS, NPZ.
IMG=ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af
NAME=${NAME:-df2-al}
mkdir -p /mnt/nvme/qwen4-cache/ttjit /mnt/nvme/qwen4-cache/ttlogs
exec podman run --rm --name $NAME --ulimit memlock=-1:-1 --device /dev/tenstorrent --security-opt=label=disable --ipc=host \
  -v /dev/hugepages-1G:/dev/hugepages-1G \
  -v /opt/ep0/tt-metal:/opt/ep0/tt-metal:ro \
  -v /opt/qwen4:/w -v /mnt/nvme/qwen4-cache:/out \
  -v /opt/llm/hf/qwen4-35b-a3b-fp8:/models/qwen4:ro \
  -v /opt/llm/hf/qwen4-35b-a3b-dflash2:/models/df2:ro \
  -e "N=${N:-48}" -e "PROMPTS=${PROMPTS:-0,1,2,3,4,5,6,7,8,9}" -e "LONG=${LONG:-0}" -e "TAG=${TAG:-run}" \
  -e "TAPSEL=${TAPSEL:-a,b2}" -e "MAXSTEPS=${MAXSTEPS:-8}" -e "NPZ=${NPZ:-/w/df2/df2_al_target_p*.npz}" \
  -w /w --user root --entrypoint bash "$IMG" -c \
  "unset LD_LIBRARY_PATH; export FLASH_MODEL=/models/qwen4 TT_METAL_HOME=/opt/ep0/tt-metal TT_METAL_CACHE=/out/ttjit TT_METAL_LOGS_PATH=/out/ttlogs TT_METAL_INSPECTOR=0 PYTHONPATH=/opt/ep0/tt-metal:/opt/ep0/tt-metal/ttnn:/w/model:/w PYTHONDONTWRITEBYTECODE=1 ARCH_NAME=blackhole TT_VISIBLE_DEVICES=${CARDS:-2} OMP_NUM_THREADS=${OMP:-8} OMP_WAIT_POLICY=${OMPWAIT:-PASSIVE}; source /home/container_app_user/tt-metal/python_env/bin/activate; $*"
