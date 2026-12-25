# Multi-stage Docker build for muse-serve-fast (pure Rust + CUDA, ZERO Python, ZERO llama.cpp).
# Serves both native Blackwell W4A4 NVFP4 GGUF and INT4 MGX Muse-Glimmer-1.5-30B + DFlash-2.
#
#   Fast build using local dev toolchain image:
#     docker build -f docker/Dockerfile -t muse-serve-fast:latest .
#
#   Override CUDA SM target (default: 120a for RTX 5060 Ti / Blackwell):
#     docker build -f docker/Dockerfile --build-arg CUDA_ARCHS=120a -t muse-serve-fast:latest .
ARG DEV_IMAGE=muse-dev:latest

FROM ${DEV_IMAGE} AS build
ARG CUDA_ARCHS=120a
ARG RUST_CPU=native
ENV CUDA_ARCHS=${CUDA_ARCHS}
ENV RUSTFLAGS="-C target-cpu=${RUST_CPU}"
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
