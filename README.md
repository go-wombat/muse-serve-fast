# muse-serve-fast

A pure **Rust + CUDA (`sm_120a` Blackwell & `sm_86`) / Metal 4.1 NAX** inference server for **[Meta Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** + **DFlash-2** speculative decoding.

**Zero Python. Zero `llama.cpp`. Single `16 MB` stripped Rust binary inside a `2.27 GB` slim Docker image.**

- **`356–364 tok/s`** single-stream (`B=1`, thinking ON, strict multilingual JSON, peaking at **`542–628 tok/s`**) on **2× RTX 5060 Ti 16 GB** over PCIe without NVLink
- **`347.2 tok/s`** 100% distributionally exact **`ZE`** (`Wide64` + 2-step chained DFlash-2)
- **`736–764 tok/s`** continuous batching (`B=4`, **`185–209 tok/s` per user**, **2.47×** serial wall-clock) via single-pass batched `M=32/48/64` DFlash-2 + dynamic-slot Target CUDA Graphs
- **`3,980–4,150 tok/s`** prefill (`PP2=1`) · **`3,191 tok/s`** prefill in **`16.7–17.7 GB` low-VRAM mode (`PP2=0`, `-7.24 GB`)** · **`30–35 ms`** warm `PrefixCache` TTFT (`0` VRAM)
- **Tri-format native engine:** Blackwell `sm_120a` W4A4 **NVFP4 GGUF**, **INT4 `.mgx`**, and **GSQ-RCO `IQ3_S` GGUF** (fits in **`12.4 GB` TP2** or **`12.9 GB` on 1× 16 GB GPU**)
- **RAM-streamed CUDA ViT-G/14 Vision (`--vision`):** Native 50-layer multimodal image understanding & OCR directly from GGUF `mmproj` (`Q4_K_M` `1.6 GB` or `BF16` `3.8 GB`) or `.mgx` — double-buffered PCIe streaming uses only **`124 MB` permanent VRAM** (`0.42–0.48 s`/image, 0% text decode loss, 16-entry image LRU cache)
- **Thinking-safe RFC-8259 JSON-Schema GaaD** (`12/12 PASS` across English, Spanish, Ukrainian, and Russian extraction/categorization tasks with reasoning always enabled)

---

## Benchmarks (2× RTX 5060 Ti 16 GB Blackwell `sm_120a`, PCIe PHB, Thinking Always ON)

All measurements use exact NVFP4 weights, thinking enabled (`effort=medium`, never `--no-think`), `--burst-edit`, and strict multilingual JSON validation (`EN / ES / UK / RU`).

### Continuous Batching & Throughput (`NVFP4`, `ctx=65536`, `MZE med`)

| Concurrency / Mode | Valid JSON | Aggregate (`tok/s`) | Per-Stream (`tok/s`) | Wall (`s`) | Muse VRAM |
|---|---:|---:|---:|---:|---:|
| **`B=1` `eval-multi` (`MZE med`, 12 tasks)** | **12/12 PASS** | **`356.4–363.7`** *(peak `542.7`)* | `356.4–363.7` | `24.37–25.33` | `23.97 GB` *(32K)* |
| **`B=1` `eval-multi` (`ZE med` exact + `Wide64`)** | **12/12 PASS** | **`347.2`** *(peak `627.9`)* | `347.2` | `26.41` | `23.97 GB` *(32K)* |
| **`B=1` Live Ukrainian SSE (`stream: true`)** | **exact** | **`352.4`** (`AL=10.30`) | `352.4` | — | `~25.0 GB` *(64K×4)* |
| **`B=1` Serial (4 EN/ES/UK/RU rich docs)** | **4/4 exact** | `309.2–315.2` | `288–360` | `11.66–11.83` | `~25.0 GB` |
| **`B=2` Concurrent (Batched `M=32` DFlash-2)** | **4/4 exact** | **`493.3`** | **`252–270`** | `7.12` | `~24.4 GB` |
| **`B=3` Concurrent (`M=48` Graph, 3 docs)** | **3/3 exact** | **`520.2`** | **`210–226`** | `4.83` | `~25.0 GB` |
| **`B=4` Concurrent (`M=64` Graph, 4 docs)** | **4/4 exact** | **`764.3`** *(**2.47×** serial)* | **`189–208`** | **`4.89`** | `~25.0 GB` |
| **`B=4` Sustained (8 simultaneous = 2 waves)** | **8/8 exact** | **`736.2`** | **`185–218`** | **`9.94`** | `~25.0 GB` |

### Format & VRAM Modes (`eval-multi`, 12 EN/ES/UK/RU Tasks, `T=1.0`, Thinking ON)

| Format & Mode | VRAM (32K KV + DF2) | Pass / JSON | Prefill (`tok/s`) | Decode (`tok/s`) | Avg `AL` |
|---|---:|---:|---:|---:|---:|
| **NVFP4 GGUF TP2 (`PP2=1`, default)** | `23.97 GB` | **12/12** | **`3,808–4,164`** | **`356.4–363.7`** | `10.25–10.43` |
| **NVFP4 GGUF TP2 (`PP2=0`, Low-VRAM)** | **`16.72 GB`** (`-7.25 GB`) | **12/12** | **`3,046–3,191`** | **`335.4`** *(identical step ms!)* | `9.62` |
| **INT4 `.mgx` TP2** | `22.50 GB` | **12/12** | `3,166.0` | `358.7` | `9.79` |
| **GSQ-RCO `IQ3_S` TP2 (`PP2=0`)** | **`12.37 GB`** | **12/12** | `993.5` | `91.7` | `8.60` |
| **GSQ-RCO `IQ3_S` 1-GPU (`--topology single`)** | **`12.86 GB` (1 GPU)** | **12/12** | `676.1` | `54.0` | `9.48` |

> **Low-VRAM tip:** Setting `MGX_PP2_PREFILL=0` drops VRAM by **`-7.24 GB`** (`~25.0 → ~17.7 GB` with `B=4` 64K KV, `~8.9 GB/GPU`) with **`0.0%` decode loss** across `B=1..4` and identical `30–35 ms` warm `PrefixCache` TTFT (only cold prefill shifts from `3,980 → 3,191 tok/s`, i.e. `+32 ms` once on a 512-token prompt).

---

## Key Architecture & Kernel Optimizations

- **Native Blackwell `sm_120a` W4A4 NVFP4 MMA (`nvfp4.cuh`):** Direct `mma.sync.m16n8k64.e2m1.e2m1.ue4m3` (`BK=256`, K-tile-major coalesced `w_sf_tm`, zero duplicate row-major scale copies `-1.68 GB` VRAM), Basalt Layer-51 prefill skip, and 4-token-per-CTA shared-KV tree attention (`attn_gqa16_tc_tree4`).
- **NCCL-Free Asymmetric TP=2 over PCIe (`tp2.cuh`):** Zero-copy mapped host RAM + `Q6_0` fused AllReduce/RMSNorm with adaptive side-stream H2D DMA (`M=16`: `23.69 ms`, `M=32`: `27.01 ms`, `M=64`: `34.62 ms`).
- **Hybrid `Q2` Proxy Screen + 0-ULP Exact NVFP4 Top-128 `lm_head` Rescore (`q2_head.cuh`):** Cuts `M <= 16` `lm_head` to `0.70 ms` with 100% bit-exact top-64 logits; single-read `bm32`/`bm64` W4A4 MMA for `M=32/48/64`.
- **Single-Pass Batched `M=32/48/64` DFlash-2 + `B=4` Continuous Batching (`dflash2.cuh`, `dflash2.rs`, `server.rs`):**
  - 1-CTA shared-memory host-pinned `dflash.selector.{pred,succ}` (`-207 MB` GPU0 VRAM, `3.05 ms` `B=1` draft).
  - Sequence-isolated batched DFlash-2 (`M=32/48/64` in one weight read) with CUDA Graphs for `B=1,2,3,4` and dynamic overlapped multi-slot context commits hidden behind Target Layers 49–51 + `lm_head`.
  - Dynamic `kv_slot` Target CUDA Graphs (`0` overhead on `B=1`) and cache-affinity slot scheduling.
- **Zero-VRAM Multi-Prefix Host-RAM LRU KV Cache (`PrefixCache`):** Snapshots matching prefixes (`<= 2048` tokens, up to 6 entries / 512 MB RAM) across both Target GPUs + DFlash-2, cutting TTFT **`163–217 ms → 30–35 ms`** even after 1,000+ reasoning tokens and alternating JSON schemas.
- **Speculative Decoding & Grammar (`sampling.rs`, `suffix.rs`, `gaad.rs`):**
  - Exact `ZE` (`arXiv:2612.25280`) with `Wide64` + confidence-gated 2-step chained DFlash-2, plus Monotone `MZE` + `DICE` (`arXiv:2611.27891`).
  - `SuffixDrafterV5` (`raw_sam` + `gen_sam` + `DFlow` bounded rejected-branch `rej_sam` + `shadow_sam`).
  - Pure-Rust thinking-safe RFC-8259 JSON-Schema **GaaD** (`response_format: { type: "json_schema", ... }`) dormant during `to=self` reasoning and enforced strictly after `to=user<|message|>`.
- **Native Mixed-Precision GGML Engine (`ggml.cuh`):** 17 GGML formats (`IQ3_S`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `Q2_0`, ...) with L2-chunked dequant + cuBLAS BF16 TC prefill.
- **Modern Pure Rust (`1.101.0`, Edition `2024`):** `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `strip = "symbols"`, `-C target-cpu=native`, `mimalloc 3.7.3`, `foldhash 0.2.0`, `smallvec 1.16.7`, `tokenizers 1.0.1`, `tokio 1.55.0`, `axum 0.8.9`, `cudarc 0.19.10` — zero C `onig`, zero Python, zero compiler warnings.
- **Native CUDA 50-Layer ViT-G/14 Vision Tower (`vision.cuh`, `vision.rs`):** Direct GGUF `mmproj` (`Q4_1`/`Q8_0`/`BF16`/`F16`/`F32`/GGML) and `.mgx` loader with NORM interleaved & NEOX 2D axial RoPE, Muse-Glimmer-1.5 row-major `use_ij_pos_encoding`, native BF16 `m16n8k16` Tensor Core Bidirectional FlashAttention-2 (`head_dim = 96`, 0 SMEM for `P`), chunked MLP, and double-buffered Host-RAM layer streaming (`MGX_VISION_HOST=1`, **`124 MB` permanent GPU0 VRAM**, `420–480 ms`/image, transient scratch freed immediately after encode).
- **Apple Silicon Metal 4.1 NAX Backend (`crates/mgx-metal`):** Preserved from upstream `mgx` (M5 Ultra NAX + BF16 ViT-G/14 vision tower).

---

## Quick Start (Docker)

### 1. Build the Slim Zero-Python Image (`2.27 GB`)

```bash
# Blackwell RTX 50-series (default CUDA_ARCHS=120a)
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile -t muse-serve-fast:latest .

# Ampere / Ada (e.g. RTX 3090 -> 86, RTX 4090 -> 89)
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile --build-arg CUDA_ARCHS=86 -t muse-serve-fast:latest .
```

### 2. Run with Docker Compose

Place your GGUF / `.mgx` weights under `./models` (or set `MODELS_DIR=/path/to/models`):

```bash
# Full-speed default (PP2=1, B=4 continuous batching, ~25.0 GB VRAM)
MODELS_DIR=/path/to/models docker compose up -d

# Low-VRAM mode (~17.7 GB VRAM, -7.24 GB, identical decode & B=4 speed)
MODELS_DIR=/path/to/models MGX_PP2_PREFILL=0 docker compose up -d
```

### 3. Query OpenAI / Anthropic Endpoints

- `POST /v1/chat/completions` (OpenAI SSE streaming, `response_format` `json_schema` / `json_object`, tool calls, `reasoning_content`)
- `POST /v1/messages` (Anthropic Messages API)
- `GET /v1/models`, `GET /slots` (live `batch2_steps`, `batch3_steps`, `batch4_steps`, `prefix_cache_hits`), `GET /health`, `GET /` (embedded WebUI)

```bash
curl -s http://127.0.0.1:8891/health
curl -s http://127.0.0.1:8891/slots
```

### 4. Run the Built-In Multilingual JSON Benchmark (`eval-multi`)

```bash
docker run --rm --gpus all \
  -v /path/to/models/muse-glimmer-1.5-30b:/models/nvfp4:ro \
  -e MGX_PP2_PREFILL=1 \
  muse-serve-fast:latest eval-multi \
    --model /models/nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
    --draft /models/nvfp4/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
    --topology tp2 --ctx 32768 --effort medium \
    --spec-mode mze --burst-edit --gaad --temperature 1.0 --seed 42
```

---

## Key Environment Variables

| Variable | Default | Effect |
|---|---|---|
| `MGX_PP2_PREFILL` | `0` *(compose)* / `1` *(bin)* | `0`: frees **`-7.22 GiB`** VRAM (`~17.6 GiB` total, `~8.8 GiB/GPU`) with `0.0%` decode loss (`3,191 tok/s` prefill). `1`: dual-resident PP=2 prefill (`3,980–4,150 tok/s`). |
| `MGX_VISION_HOST` | `1` | `1`: double-buffered Host-RAM streaming of 50L ViT-G/14 (`124 MB` VRAM, `0.42–0.48 s`/img). `0`: keeps `mmproj` resident in GPU VRAM. |
| `MGX_VISION_GPU` | auto | GPU ordinal for vision tower (`0` default for RAM streaming over faster PCIe x8; `1` default for GPU-resident TP2). |
| `MGX_BATCH_SLOTS` | `4` | Max concurrent continuous-batching slots (`1..=4`; `MGX_BATCH2=0` forces `1`). |
| `MGX_PREFIX_CACHE` | `1` | Zero-VRAM host-RAM multi-prefix LRU KV cache (`30–35 ms` warm TTFT). |
| `MGX_Q2_HEAD` | `1` | Hybrid 2-bit `Q2` proxy screen + 0-ULP exact NVFP4 top-128 `lm_head` rescore (`0` saves `420 MB` VRAM). |
| `MGX_DF_SELECTOR_HOST` | `1` | Zero-copy host-pinned `dflash.selector.{pred,succ}` (`-207 MB` GPU0 VRAM). |
| `MGX_WIDE64` | auto | Auto-ON for exact `ZE` (`+47.3 tok/s` w/ `Chain2 Tree32`), auto-OFF for `MZE`. |
| `RAYON_NUM_THREADS` | host CPUs | CPU threads for pure-Rust BPE, SAM suffix drafter, and GaaD. |

---

## License & Attribution

MIT License — see [LICENSE](LICENSE).
Built on top of [`lxe/mgx`](https://github.com/lxe/mgx) for [Meta Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and Blackwell `sm_120a` GPUs.
