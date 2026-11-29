#!/bin/bash
# Rebuild the image's libtt_metal.so with the prefetcher fed in 1,024-byte request pages (two constants, see
# patches/tt-metal-de59f8a-prefetcher-request-page.patch). Card-free; nothing in the image changes.
#
#   ./build-lib.sh [OUT]      OUT defaults to ./work/ttlib; needs about 2.5 GB there during the build
#
# Writes OUT/libtt_metal.so, OUT/tensor_prefetcher_request.hpp and OUT/tensor_prefetcher_manager.hpp, which
# ./serve.sh start mounts over the image's files. Log markers: STEP ..., BUILD_DONE, BUILD_FAILED.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE=ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af
TTM=/home/container_app_user/tt-metal
OUT=$(readlink -f "${1:-$HERE/work/ttlib}"); B="$OUT/build"
mkdir -p "$B/src/tt_metal/impl/buffers"; chmod a+rwx "$OUT" "$B"
echo "STEP copy the image's build tree $(date +%T)"
if [ ! -d "$B/build_Release" ]; then
  podman run --rm --user 0 -v "$B":/out --security-opt=label=disable --entrypoint /bin/bash "$IMAGE" -c \
    "cp -a $TTM/build_Release /out/ && cp $TTM/tt_metal/impl/buffers/tensor_prefetcher_request.hpp $TTM/tt_metal/impl/buffers/tensor_prefetcher_manager.hpp /out/src/tt_metal/impl/buffers/ && chown -R 1000:1000 /out" \
    || { echo "BUILD_FAILED copy"; exit 1; }
fi
echo "STEP patch $(date +%T)"
cd "$B/src" && patch -p1 --forward < "$HERE/patches/tt-metal-de59f8a-prefetcher-request-page.patch" >/dev/null
grep -q "kRequestPageBytes = 1024" tt_metal/impl/buffers/tensor_prefetcher_request.hpp \
  && grep -q "kSocketFifoPages = 16" tt_metal/impl/buffers/tensor_prefetcher_manager.hpp || { echo "BUILD_FAILED patch"; exit 1; }
echo "STEP build $(date +%T)"
podman run --rm -v "$B/build_Release":$TTM/build_Release --security-opt=label=disable \
  -v "$B/src/tt_metal/impl/buffers/tensor_prefetcher_request.hpp":$TTM/tt_metal/impl/buffers/tensor_prefetcher_request.hpp:ro \
  -v "$B/src/tt_metal/impl/buffers/tensor_prefetcher_manager.hpp":$TTM/tt_metal/impl/buffers/tensor_prefetcher_manager.hpp:ro \
  --entrypoint /bin/bash "$IMAGE" -c "cd $TTM && nice -n 15 ninja -C build_Release -j${JOBS:-4} tt_metal 2>&1 | tail -15" \
  || { echo "BUILD_FAILED ninja"; exit 1; }
cp "$B/build_Release/tt_metal/libtt_metal.so" "$B/src/tt_metal/impl/buffers/tensor_prefetcher_request.hpp" \
   "$B/src/tt_metal/impl/buffers/tensor_prefetcher_manager.hpp" "$OUT/" || { echo "BUILD_FAILED copy out"; exit 1; }
(cd "$OUT" && sha256sum libtt_metal.so tensor_prefetcher_request.hpp tensor_prefetcher_manager.hpp)
echo "BUILD_DONE $(date +%T): $OUT (the build tree in $B can be deleted)"
