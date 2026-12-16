FROM debian:13-slim
ARG CUDA_VERSION
ENV DEBIAN_FRONTEND=noninteractive UV_PYTHON_INSTALL_DIR=/opt/ninfer-python
WORKDIR /opt/ninfer-build
COPY .github/scripts/install-linux-release-tools.sh .github/scripts/patch-cuda12-glibc.py .github/scripts/
# Use the release installer and patch. Keep the compiler, headers and libraries used by
# native and CI targets. The installer, profilers and unrelated libraries stay out of the layer.
RUN set -eu; \
    apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git; \
    GITHUB_PATH=/dev/null GITHUB_ENV=/dev/null .github/scripts/install-linux-release-tools.sh; \
    cuda="/usr/local/cuda-${CUDA_VERSION%.*}"; \
    ln -s "$cuda" /opt/ninfer-cuda; \
    find "$cuda/targets/x86_64-linux/lib" -maxdepth 1 -type f \
      ! -name 'libcuda*' ! -name 'libcublas*' ! -name 'libculibos*' ! -name 'libnv*' -delete; \
    rm -rf "$cuda"/nsight* "$cuda"/compute-sanitizer "$cuda"/extras/demo_suite \
      /opt/nvidia/nsight* /var/lib/apt/lists/* /root/.cache; \
    test -f "$cuda/EULA.txt"; test -f "$cuda/lib64/stubs/libcuda.so"; \
    "$cuda/bin/nvcc" --version
ENV PATH="/opt/ninfer-build-tools/bin:${PATH}"
COPY .github/scripts/install-compiler-cache.py .github/scripts/
RUN GITHUB_PATH=/tmp/cache-path python3.11 .github/scripts/install-compiler-cache.py && \
    ln -s "$(cat /tmp/cache-path)/ccache" /opt/ninfer-build-tools/bin/ccache && \
    rm .cache/ccache-tool/*.tar.gz /tmp/cache-path
COPY cmake/MediaSources.cmake cmake/FetchMediaSources.cmake cmake/NinferFFmpeg.cmake cmake/NinferMbedTLS.cmake cmake/
COPY cmake/mbedtls/ cmake/mbedtls/
COPY .github/linux-toolchain/CMakeLists.txt .github/linux-toolchain/
RUN cmake -DNINFER_MEDIA_SOURCES_DIR=/opt/ninfer-sources -P cmake/FetchMediaSources.cmake && \
    cmake -G Ninja -S .github/linux-toolchain -B /opt/ninfer-media -DCMAKE_BUILD_TYPE=Release \
      -DNINFER_MEDIA_SOURCES_DIR=/opt/ninfer-sources && \
    cmake --build /opt/ninfer-media -j --target media && \
    rm -rf /opt/ninfer-media/third_party/media/ffmpeg /opt/ninfer-media/third_party/media/dav1d && \
    python3.11 -m pip install --no-cache-dir huggingface_hub==1.17.0 jinja2
ENV NINFER_CI_MEDIA=/opt/ninfer-media
WORKDIR /
