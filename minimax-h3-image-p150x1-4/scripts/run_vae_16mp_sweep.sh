#!/bin/bash
set -euo pipefail
# Move vae_bf8 cache to NVMe & free old sda hf copy
mkdir -p /mnt/nvme/h3img/cache
if [[ -d /opt/h3img/cache/vae_bf8 ]]; then
  cp -a /opt/h3img/cache/vae_bf8 /mnt/nvme/h3img/cache/
fi
rm -rf /opt/h3img/hf /opt/h3img/cache/vae_bf8
ln -sfn /mnt/nvme/h3img/hf /opt/h3img/hf

df -h / /mnt/nvme
tail -n 10 /opt/h3img/logs/dl_nvme.log || true

# Acquire locks on all 4 cards for clean 1c -> 4c VAE sweep
ACQ=()
cleanup() { for c in "${ACQ[@]}"; do rm -rf "/opt/ep0/card${c}.lock"; done; }
trap cleanup EXIT INT TERM
for c in 0 1 2 3; do
  mkdir "/opt/ep0/card${c}.lock"
  echo "h3img-vaebench $(date +%H:%M:%S) pid=$$" > "/opt/ep0/card${c}.lock/owner"
  ACQ+=("$c")
done

IMG="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af"
H="/home/container_app_user/tt-metal"
run_c() {
  local vis="$1"; shift
  podman run --rm --name "h3img-vaeb-$$-$(date +%s)" --device /dev/tenstorrent \
    -e "TT_VISIBLE_DEVICES=${vis}" -e "TT_LOGGER_LEVEL=Error" -e "TT_METAL_INSPECTOR=0" \
    -e "TT_METAL_HOME=${H}" -e "ARCH_NAME=blackhole" -e "TT_METAL_CACHE=/work/jit" \
    -e "PYTHONDONTWRITEBYTECODE=1" -e "H3IMG_DIR=/mnt/nvme/h3img/hf/minimax-h3-image" \
    --security-opt=label=disable --ipc=host --memory=40g --memory-swap=40g \
    -v /dev/hugepages-1G:/dev/hugepages-1G -v /dev/shm:/dev/shm \
    -v "/opt/h3img/tt-metal-overlay/models/tt_dit:${H}/models/tt_dit:ro" \
    -v "/opt/h3img/pylib:/work/pylib:ro" -v "/opt/h3img/jit:/work/jit" \
    -v "/opt/h3img/logs:/home/container_app_user/logs" -v "/opt/h3img/tmp:/tmp" \
    -v "/opt/h3img:/opt/h3img" -v "/mnt/nvme/h3img:/mnt/nvme/h3img" \
    -w /opt/h3img --user root --entrypoint /bin/bash "$IMG" \
    -c "source \$PYTHON_ENV_DIR/bin/activate; export PYTHONPATH=${H}:${H}/ttnn:/work/pylib; $*"
}

echo "=== 1-card 16 MP (441 tiles) VAE batch sweep ==="
run_c 0 "python3 -u /work/pylib/bench_vae_16mp.py --cards 0 --tiles 441 --batches 1,4,8,16,32"

echo "=== 2-card (0,3) 16 MP VAE ==="
run_c 0,3 "python3 -u /work/pylib/bench_vae_16mp.py --cards 0,3 --tiles 441 --batches 16,32"

echo "=== 4-card (0,3,1,2) 16 MP VAE ==="
run_c 0,3,1,2 "python3 -u /work/pylib/bench_vae_16mp.py --cards 0,3,1,2 --tiles 441 --batches 16,32"
