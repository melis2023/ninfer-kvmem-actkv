#!/usr/bin/env bash
# Resolve a pair of immutable build environments. A branch with new inputs uses
# the ordinary installer until master publishes its images. Forks inspect public images anonymously.
set -euo pipefail
inputs=(.github/linux-toolchain .github/scripts/{install-linux-release-tools.sh,install-compiler-cache.py,patch-cuda12-glibc.py}
        cmake/{MediaSources,FetchMediaSources,NinferFFmpeg,NinferMbedTLS}.cmake cmake/mbedtls)
key=$(git ls-files -s -- "${inputs[@]}" | sha256sum | cut -c1-20)
repo="ghcr.io/$(tr '[:upper:]' '[:lower:]' <<< "$GITHUB_REPOSITORY")-linux-build"
case "$1" in
  cache-key)
    # Cache only one copy for changes that do not touch the toolchain, CUDA or headers.
    sources=$(git ls-files -s -- '*.cu' '*.cuh' '*.cu.in' '*.h' '*.hpp' '*.inc' '*.cmake' '*CMakeLists.txt' | sha256sum | cut -c1-20)
    echo "key=ninfer-linux-v1-$CUDA_VERSION-$key-$sources"
    ;;
  publish)
    image="$repo:cuda$2-$key"
    if ! docker buildx imagetools inspect "$image" >/dev/null 2>&1; then
      docker build --build-arg "CUDA_VERSION=$2" -t "$image" \
        --label "org.opencontainers.image.source=$GITHUB_SERVER_URL/$GITHUB_REPOSITORY" \
        -f .github/linux-toolchain/Dockerfile .
      docker push "$image"
    fi
    ;;
  resolve)
    images='{}'
    if [[ "${FORK:-false}" == true ]] ||
       docker login ghcr.io -u "$GITHUB_ACTOR" --password-stdin <<< "$GH_TOKEN" >&2; then
      for cuda in 12.9.2 13.4.3; do
        image="$repo:cuda$cuda-$key"
        if docker buildx imagetools inspect "$image" >/dev/null 2>&1; then
          images=$(jq -c --arg cuda "$cuda" --arg image "$image" '.[$cuda]=$image' <<< "$images")
        else
          echo "CUDA $cuda build image unavailable. Using the Debian installer." >&2
        fi
      done
    fi
    echo "images=$images"
    ;;
  *) exit 2 ;;
esac
