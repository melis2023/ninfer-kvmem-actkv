#!/usr/bin/env bash
# Keep release and CI compilation inputs identical; CI additionally enables test targets.
set -euo pipefail
: "${ARCHS:?}"
# The packages link cuBLAS and the CUDA runtime statically, which changes no compile command; the
# test programs, of which each would hold its own copy, share the Toolkit's libraries.
case "${1:-OFF}" in
  ON) testing=ON static=OFF ;;
  objects) testing=OFF static=OFF ;; # Only the final link needs the pruned static cuBLAS archives.
  OFF) testing=OFF static=ON ;;
  *) exit 2 ;;
esac
# Linux packages and the Docker images serve llama.cpp's WebUI at the release fetch-webui.sh pins.
webui="$(scripts/fetch-webui.sh | sed -n 's/^configure with -DNINFER_WEBUI_DIR=//p')"
test -n "$webui"
# FFmpeg, dav1d and Mbed TLS are compiled from their pinned release archives (cmake/MediaSources.cmake).
media=()
if [[ -n "${NINFER_CI_MEDIA:-}" ]]; then
  media=(-DNINFER_CI_MEDIA="$NINFER_CI_MEDIA" -DNINFER_MEDIA_SOURCES_DIR=/opt/ninfer-sources)
else
  scripts/fetch-media-sources.sh
fi
cmake "${media[@]}" -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCHS" -DNINFER_CUDA_PTX=OFF -DNINFER_SHARED_RUNTIME=ON -DNINFER_STATIC_CUDA_LIBS="$static" \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
  -DBUILD_TESTING="$testing" -DNINFER_BUILD_BENCHMARKS=ON -DNINFER_WEBUI_DIR="$webui"
