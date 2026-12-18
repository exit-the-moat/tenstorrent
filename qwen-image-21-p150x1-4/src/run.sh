#!/bin/bash
# loa-qi21: run a command in the TT serving image 0.20.0-de59f8a (the img21 base) for the film runner (device 1 only).
# Usage: /opt/ep3/qi21/edit/run.sh [-n name] [-c] [-e K=V] -- <cmd...>   (-c = with the card; TT_VISIBLE_DEVICES=1 always)
# Every write path is a mount (code /opt/ep3/qi21/edit, data/caches/outputs on the NVMe), so the container upperdir stays small.
IMG=ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af
NAME=qi21e; DEV=""; EXTRA=""
while [ "$1" != "--" ]; do case "$1" in -n) NAME=$2; shift 2;; -c) DEV="--device /dev/tenstorrent"; shift;; -e) EXTRA="$EXTRA -e $2"; shift 2;; *) echo bad arg $1; exit 2;; esac; done
shift
H=/home/container_app_user/tt-metal
N=/mnt/nvme/qi21/edit
mkdir -p $N/jit $N/logs $N/tmp $N/hf_home $N/refcache /mnt/nvme/qi21/cache
exec podman run --rm --name $NAME $DEV $EXTRA --security-opt=label=disable --ipc=host --device-write-bps /dev/sda:80mb \
  --memory=44g --memory-swap=48g \
  -v /dev/hugepages-1G:/dev/hugepages-1G -v /opt/ep3/qi21/edit:/opt/ep3/qi21/edit -v /mnt/nvme/qi21/edit:/mnt/nvme/qi21/edit -v /mnt/nvme/qi21/cache:/mnt/nvme/qi21/cache \
  -v $N/tmp:/tmp -v $N/hf_home:/root/.cache \
  -v /opt/llm/hf/qwen-image-2.1:/models/qwen-image-2.1:ro \
  -e TT_METAL_HOME=$H -e ARCH_NAME=blackhole -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e TT_VISIBLE_DEVICES=1 -e HF_HOME=/root/.cache/hf \
  -e TT_METAL_INSPECTOR=0 -e TT_METAL_LOGS_PATH=$N/logs -e TT_METAL_CACHE=$N/jit -e QI21_CACHE=/mnt/nvme/qi21/cache -e PYTHONDONTWRITEBYTECODE=1 \
  -w /opt/ep3/qi21/edit --user root --entrypoint /bin/bash $IMG -c "source \$PYTHON_ENV_DIR/bin/activate; export PYTHONPATH=$H:$H/ttnn:/opt/ep3/qi21/edit; $*"
