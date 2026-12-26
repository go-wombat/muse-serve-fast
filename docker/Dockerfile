# Multi-stage Docker build for muse-serve-fast (pure Rust + CUDA, ZERO Python, ZERO llama.cpp).
# Serves native Blackwell W4A4 NVFP4 GGUF, INT4 .mgx, and GSQ-RCO IQ3_S GGUF for Muse-Glimmer-1.5-30B + DFlash-2.
#
#   Standalone build (RTX 50-series / Blackwell sm_120a):
#     DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile -t muse-serve-fast:latest .
#
#   Override CUDA SM target (e.g. 86 for RTX 3090, 89 for RTX 4090, 120a for Blackwell):
#     DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile --build-arg CUDA_ARCHS=120a -t muse-serve-fast:latest .
#
#   Fast rebuild using a pre-baked dev image (with CUDA 13.5 + Rust 1.101):
#     DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile --build-arg BUILD_IMAGE=muse-dev:latest -t muse-serve-fast:latest .
ARG BUILD_IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04

FROM ${BUILD_IMAGE} AS build
ARG CUDA_ARCHS=120a
ARG RUST_CPU=native
ARG RUST_TOOLCHAIN=1.101.0
ENV CUDA_ARCHS=${CUDA_ARCHS}
ENV RUSTFLAGS="-C target-cpu=${RUST_CPU}"
ENV CARGO_HOME=/usr/local/cargo
ENV RUSTUP_HOME=/usr/local/rustup
ENV PATH="/usr/local/cargo/bin:${PATH}"

RUN if ! command -v cargo >/dev/null 2>&1; then \
        apt-get update && apt-get install -y --no-install-recommends curl ca-certificates build-essential pkg-config \
        && curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "${RUST_TOOLCHAIN}" \
        && rm -rf /var/lib/apt/lists/*; \
    fi

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    cargo build --release --locked -p mgx-server --features cuda \
    && cp target/release/mgx /usr/local/bin/mgx

FROM ubuntu:24.04 AS runtime
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    NVIDIA_DISABLE_REQUIRE=1 \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local/cuda/lib64/libcudart.so.13* /usr/local/cuda/lib64/
COPY --from=build /usr/local/cuda/lib64/libcublas.so.13* /usr/local/cuda/lib64/
COPY --from=build /usr/local/cuda/lib64/libcublasLt.so.13* /usr/local/cuda/lib64/
RUN ln -sf libcudart.so.13 /usr/local/cuda/lib64/libcudart.so \
    && ln -sf libcublas.so.13 /usr/local/cuda/lib64/libcublas.so \
    && ln -sf libcublasLt.so.13 /usr/local/cuda/lib64/libcublasLt.so \
    && ldconfig /usr/local/cuda/lib64
COPY --from=build /usr/local/bin/mgx /usr/local/bin/mgx
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/mgx"]
CMD ["serve"]
