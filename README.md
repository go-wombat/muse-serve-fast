![muse-serve-fast · Rust + CUDA · Up to 764 tokens/s · 30B + vision in 17.7 GB](docs/banner.png)

A fast Rust and CUDA inference server for [Meta Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and its DFlash-2 speculative drafter on NVIDIA GPUs (with Apple Silicon Metal preserved in `crates/mgx-metal`).

Up to 128K context, native 50-layer ViT-G/14 image understanding, thinking, strict JSON Schema output, tool calls, embedded WebUI, and continuous batching for up to 4 concurrent requests. One `2.27 GB` Docker image containing a single `16 MB` stripped Rust binary. No Python or `llama.cpp`.

**Up to 764 tokens/s across 4 concurrent streams. [30B + DFlash-2 + vision in 17.7 GB of VRAM.](#gpu-memory)**

## Speed

Measured on **2× RTX 5060 Ti 16 GB** over PCIe (no NVLink) with native Blackwell `sm_120a` NVFP4 weights, thinking always on (`effort=medium`), `--burst-edit`, and strict multilingual JSON validation across English, Spanish, Ukrainian, and Russian.

| Workload | Aggregate | Per stream | Wall / notes |
| --- | :---: | :---: | :---: |
| Single stream (`B=1`, `MZE`) | **356–364 tok/s**<br><sub>peaked at 543 tok/s</sub> | **356–364 tok/s** | 12/12 PASS<br><sub>AL 10.3–10.4</sub> |
| Single stream exact (`B=1`, `ZE` + `Wide64`) | **347 tok/s**<br><sub>peaked at 628 tok/s</sub> | **347 tok/s** | 12/12 PASS<br><sub>100% distribution-exact</sub> |
| 2 concurrent (`B=2`, batched `M=32` DF2) | **493 tok/s** | **252–270 tok/s** | 7.12 s<br><sub>4/4 exact JSON</sub> |
| 3 concurrent (`B=3`, batched `M=48` DF2) | **520 tok/s** | **210–226 tok/s** | 4.83 s<br><sub>3/3 exact JSON</sub> |
| 4 concurrent (`B=4`, batched `M=64` DF2) | **764 tok/s**<br><sub>2.47× faster than serial</sub> | **189–208 tok/s** | **4.89 s**<br><sub>4/4 exact JSON</sub> |
| 8 simultaneous (`B=4` sustained, 2 waves) | **736 tok/s** | **185–218 tok/s** | **9.94 s**<br><sub>8/8 exact JSON</sub> |

Cold prompt prefill runs at **3,980–4,150 tok/s** with dual-resident PP=2 enabled (`3,191 tok/s` in low-VRAM mode). Repeated system prompts or JSON schemas hit the host-RAM prefix cache in **30–35 ms** (0 VRAM), even after 1,000+ reasoning tokens.

Image understanding streams the 50-layer ViT-G/14 projector from host RAM in **420–480 ms per image** (`0 ms` on 16-entry cache hit) with **0% slowdown** on text decoding.

## GPU memory

By default, `compose.yaml` sets `MGX_PP2_PREFILL=0` and `MGX_VISION_HOST=1`. That frees **7.2 GiB of VRAM** from the target model and runs the `1.6 GB` GGUF vision encoder in just **124 MB of permanent GPU memory** while keeping **100% of decode speed**.

| Format & mode | Total VRAM | Decode (`B=1` / `B=4`) | Cold prefill | Pass / JSON |
| --- | :---: | :---: | :---: | :---: |
| **NVFP4 TP2 (`PP2=0`, default compose)** | **17.7 GB**<br><sub>~8.9 GB/GPU · 64K KV + DF2 + vision</sub> | **356 / 764 tok/s** | 3,191 tok/s | 12/12 |
| **NVFP4 TP2 (`PP2=1`, max prefill)** | 25.0 GB<br><sub>64K KV + DF2 + vision</sub> | **356–364 / 764 tok/s** | **3,980–4,150 tok/s** | 12/12 |
| **INT4 `.mgx` TP2** | 22.5 GB<br><sub>32K KV + DF2</sub> | **359 tok/s** | 3,166 tok/s | 12/12 |
| **GSQ-RCO `IQ3_S` TP2 (`PP2=0`)** | **12.4 GB**<br><sub>6.2 GB/GPU · 32K KV + DF2</sub> | 92 tok/s | 994 tok/s | 12/12 |
| **GSQ-RCO `IQ3_S` single GPU** | **12.9 GB**<br><sub>fits on one 16 GB card</sub> | 54 tok/s | 676 tok/s | 12/12 |

Streaming vision layers from RAM (`MGX_VISION_HOST=1`) and pinning DFlash-2 selector tables in host RAM (`MGX_DF_SELECTOR_HOST=1`) keeps every calculation exact while saving ~1.7 GB on GPU 0.

## Supported hardware

| Hardware | Support |
| --- | :---: |
| NVIDIA GeForce RTX 50 series (Blackwell, `sm_120a`) | ✅ |
| NVIDIA GeForce RTX 30 / 40 series (Ampere / Ada) | ✅ |
| NVIDIA workstation and data center GPUs (L4, A100, H100, RTX PRO) | ✅ |
| Apple Silicon (Metal 4.1 NAX) | ✅ |

Linux with Docker and NVIDIA GPU support (CUDA 13 in the runtime image) for CUDA, or macOS via `--features metal`. Native W4A4 NVFP4 Tensor Core kernels require Blackwell (`sm_120a`); Ampere and Ada cards run INT4 `.mgx` or GGML GGUF.

## Quick start

Download the weights with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and build the slim Docker image once.

```sh
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-NVFP4.gguf \
  dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --local-dir models/muse-glimmer-1.5-30b

DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile -t muse-serve-fast:latest .
```

For Ampere or Ada GPUs, pass `--build-arg CUDA_ARCHS=86` (RTX 30-series) or `--build-arg CUDA_ARCHS=89` (RTX 40-series).

Start the server (low-VRAM `17.7 GB` mode with DFlash-2 + vision + `B=4` batching on by default):

```sh
MODELS_DIR="$PWD/models" docker compose up -d
```

To maximize cold prefill throughput (`3,980–4,150 tok/s`, `~25.0 GB` VRAM):

```sh
MODELS_DIR="$PWD/models" MGX_PP2_PREFILL=1 docker compose up -d
```

In another terminal:

```sh
curl -s http://127.0.0.1:8891/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model": "muse-glimmer-1.5-30b",
    "messages": [{"role": "user", "content": "What is the capital of Portugal?"}]
  }'
```

### Structured JSON (thinking enabled)

Pass `response_format` with `json_schema` or `json_object`. Grammar enforcement stays dormant during internal reasoning (`reasoning_content`) and activates strictly for the final user answer (`content`).

```sh
curl -s http://127.0.0.1:8891/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model": "muse-glimmer-1.5-30b",
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "person",
        "schema": {
          "type": "object",
          "properties": {
            "name": {"type": "string"},
            "city": {"type": "string"}
          },
          "required": ["name", "city"]
        }
      }
    },
    "messages": [{"role": "user", "content": "Extract name and city: Oksana lives in Lviv."}]
  }'
```

### Vision

With `--vision /models/nvfp4/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (enabled by default in `compose.yaml`), send images as OpenAI `image_url` data URLs or Anthropic `image` blocks:

```sh
IMG_B64=$(base64 -w0 receipt.png)
curl -s http://127.0.0.1:8891/v1/chat/completions \
  -H 'Content-Type: application/json' -d "{
    \"model\": \"muse-glimmer-1.5-30b\",
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"text\", \"text\": \"Extract the total and date as JSON.\"},
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,$IMG_B64\"}}
      ]
    }]
  }"
```

### Single 16 GB GPU (`IQ3_S`)

To fit the entire 30B model + 32K context + DFlash-2 into **12.9 GB** on one 16 GB GPU, download the [GSQ-RCO `IQ3_S` GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) and run with `--topology single`:

```sh
hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF \
  Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --local-dir models/muse-gsq-rco

docker run --rm --gpus all -p 127.0.0.1:8891:8080 -e MGX_PP2_PREFILL=0 \
  -v "$PWD/models/muse-gsq-rco:/models/iq3:ro" \
  -v "$PWD/models/muse-glimmer-1.5-30b:/models/nvfp4:ro" \
  muse-serve-fast:latest serve \
    --model /models/iq3/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
    --draft /models/nvfp4/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
    --topology single --ctx 32768 --spec-mode mze --burst-edit
```

### Built-in multilingual benchmark (`eval-multi`)

```sh
docker run --rm --gpus all \
  -v "$PWD/models/muse-glimmer-1.5-30b:/models/nvfp4:ro" \
  -e MGX_PP2_PREFILL=0 \
  muse-serve-fast:latest eval-multi \
    --model /models/nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
    --draft /models/nvfp4/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
    --topology tp2 --ctx 32768 --effort medium \
    --spec-mode mze --burst-edit --gaad --temperature 1.0 --seed 42
```

## API

Point an OpenAI or Anthropic client at `http://127.0.0.1:8891`. Up to 4 requests run concurrently in batched CUDA Graphs with zero cross-stream bleed.

| Endpoint | Description |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI chat, SSE streaming, `response_format`, tool calls, and images |
| `POST /v1/messages` | Anthropic Messages API (`thinking`, `text`, `tool_use`, and `image` blocks) |
| `GET /v1/models` | Loaded model ID and context window |
| `GET /slots` | Live throughput, `batch2/3/4_steps`, and `prefix_cache_hits` |
| `GET /props` | Server settings and active modalities (`vision`, `speculative`) |
| `GET /health` | Health check (`{"status":"ok"}`) |
| `GET /` | Embedded WebUI |

### Chat

- **Streaming.** Set `stream: true` for Server-Sent Events.
- **Thinking.** Read `reasoning_content` separately from `content`. Control depth with `reasoning_effort` (`low`, `medium`, `high`), or toggle with `enable_thinking` / `chat_template_kwargs.enable_thinking`.
- **Tools.** Pass OpenAI `tools` definitions; structured tool arguments are extracted automatically.
- **Structured JSON.** Pass `response_format: {"type": "json_object"}` or `{"type": "json_schema", "json_schema": ...}` for RFC-8259 grammar-constrained final output.
- **Vision.** Attach PNG, JPEG, or WebP images as `image_url` (`data:image/...;base64,...`) in OpenAI messages or base64 `image` blocks in Anthropic messages.

## Options

### CLI flags (`mgx serve`)

| Flag | Default | What it does |
| --- | --- | --- |
| `--model PATH` | required | Target model weights (NVFP4 GGUF, INT4 `.mgx`, or GGML GGUF). |
| `--draft PATH` | none | DFlash-2 speculative drafter (`.gguf` or `.mgx`). |
| `--vision PATH` | none | ViT-G/14 vision projector (`mmproj-*.gguf` or `.mgx`). |
| `--topology MODE` | `tp2` | `tp2` (2-GPU tensor parallel), `single` (1 GPU), or `metal` (macOS). |
| `--ctx N` | `131072` | Total KV context budget (`65536` in `compose.yaml`, shared across batch slots). |
| `--effort LEVEL` | `low` | Default reasoning effort (`low`, `medium`, `high`; `medium` in `compose.yaml`). |
| `--spec-mode MODE` | `ze` | `ze` (100% exact tree + Wide64), `mze` (monotone ZE, fastest), or `linear`. |
| `--burst-edit` | off | Enable pure-Rust suffix-automaton burst drafting for repetitive/structured edits. |

### Environment variables

All CUDA runtime flags are parsed once on startup in [`RuntimeConfig`](crates/mgx-cuda/src/config.rs).

| Variable | Default | Effect |
| --- | --- | --- |
| `MGX_PP2_PREFILL` | `0` *(compose)* / `1` *(bin)* | `0` frees 7.2 GiB VRAM with 0% decode loss; `1` enables dual-resident PP=2 prefill. |
| `MGX_VISION_HOST` | `1` | Streams 50L ViT-G/14 layers from host RAM (`124 MB` permanent VRAM); `0` keeps weights on GPU. |
| `MGX_VISION_GPU` | auto | GPU ordinal for the vision tower (`0` default when RAM-streaming; `1` when GPU-resident). |
| `MGX_BATCH_SLOTS` | `4` | Max concurrent continuous-batching slots (`1..=4`; `MGX_BATCH2=0` forces `1`). |
| `MGX_PREFIX_CACHE` | `1` | Host-RAM multi-prefix LRU KV cache (up to 6 prefixes / 512 MB RAM, 0 VRAM). |
| `MGX_Q2_HEAD` | `1` | 2-bit `Q2` proxy screen + exact NVFP4 top-128 `lm_head` rescore (`0` saves `420 MB` VRAM). |
| `MGX_DF_SELECTOR_HOST` | `1` | Pins DFlash-2 selector tables in zero-copy host RAM (`-207 MB` GPU 0 VRAM). |
| `MGX_WIDE64` | auto | Auto-on for exact `ZE` (2-step chained DFlash-2 + Verify-32/64), auto-off for `MZE`. |
| `RAYON_NUM_THREADS` | host CPUs | CPU threads for pure-Rust BPE tokenization, suffix automaton, and JSON grammar. |

## How it works

- **Rust + CUDA, zero Python.** One `16 MB` stripped binary handles HTTP/SSE, pure-Rust BPE tokenization, grammar masking, vision encoding, and dual-GPU CUDA Graph execution.
- **Native Blackwell NVFP4.** Kernels issue `mma.sync.m16n8k64.e2m1.e2m1.ue4m3` directly with coalesced scale layouts, 4-token shared-KV tree attention, and a 2-bit `Q2` screen + exact top-128 `lm_head` rescore.
- **NCCL-free TP=2 over PCIe.** Two consumer GPUs exchange activations through write-combined mapped host memory with fused `Q6_0` AllReduce/RMSNorm and overlapped side-stream DMA.
- **Single-pass batched DFlash-2.** Up to 4 concurrent requests draft in one `M=32/48/64` weight read and verify together in dynamic-slot Target CUDA Graphs, hiding context KV commits behind the final target layers.
- **Zero-VRAM prefix caching.** Matching prompt prefixes (including image tokens) snapshot into host RAM across both GPUs and DFlash-2, restoring in 30–35 ms even across alternating schemas.
- **Thinking-safe JSON grammar.** A pure-Rust RFC-8259 JSON Schema automaton stays inactive during reasoning and constrains only the final user response.
- **RAM-streamed vision.** The 50-layer ViT-G/14 encoder double-buffers layer weights over PCIe from host RAM, runs BF16 Tensor Core FlashAttention-2 (`head_dim=96`), and frees transient scratch immediately after each image.

## License

MIT License — see [LICENSE](LICENSE). Built on top of [`lxe/mgx`](https://github.com/lxe/mgx).
