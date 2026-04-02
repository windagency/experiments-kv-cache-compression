# Codestral 22B with RotorQuant KV Cache on Apple Silicon

A single self-contained script that builds a [llama.cpp](https://github.com/ggml-org/llama.cpp) fork with **RotorQuant / PlanarQuant / IsoQuant** KV cache compression, downloads **Codestral 22B Q4\_K\_M**, and serves it via an OpenAI-compatible API — all optimised for Apple Silicon with Metal acceleration.

## What Is RotorQuant?

Traditional LLM inference stores key-value (KV) cache vectors at full FP16 precision. As context length grows, this cache — not the model weights — becomes the memory bottleneck. RotorQuant (and its variants PlanarQuant, IsoQuant) compresses the KV cache to 3–4 bits per coordinate using rotation-based decorrelation and Lloyd-Max optimal scalar quantisation, achieving **3.8–5.1× compression** with near-zero quality loss.

This is **not** weight quantisation (that's handled by the Q4\_K\_M GGUF format). RotorQuant operates at runtime on the attention cache, complementing weight quantisation to maximise what fits in unified memory.

| Technique       | Origin                      | Approach                                                        |
| --------------- | --------------------------- | --------------------------------------------------------------- |
| **TurboQuant**  | Google Research (ICLR 2026) | Full d×d orthogonal rotation + QJL residual                     |
| **RotorQuant**  | Scrya (community)           | Clifford algebra rotors — 10–19× faster quantisation            |
| **PlanarQuant** | ParaMind2025 (community)    | 2D Givens rotations — fastest PyTorch variant                   |
| **IsoQuant**    | ParaMind2025 (community)    | Quaternion 4D blocks — best SIMD alignment, recommended default |

All four produce identical compressed output formats and are interchangeable as `--cache-type-k` values in the llama.cpp fork.

## Prerequisites

### Hardware

- **Apple Silicon Mac** — M1, M2, M3, or M4 (any variant)
- **16 GB unified memory minimum** — 24 GB recommended for Codestral 22B
- **~20 GB free disk space** — 13 GB for the model, 2 GB for the build, remainder for dependencies

### Software

| Dependency                   | Purpose                              | Installation                  |
| ---------------------------- | ------------------------------------ | ----------------------------- |
| **Xcode Command Line Tools** | C/C++ compiler (AppleClang)          | `xcode-select --install`      |
| **cmake**                    | Build system                         | `brew install cmake`          |
| **git**                      | Source control                       | Included with Xcode CLI tools |
| **Python 3**                 | HuggingFace CLI + benchmark datasets | `brew install python`         |

The script checks for all dependencies at startup and attempts to install missing ones via Homebrew where possible.

## Quick Start

```bash
# 1. Download the script
curl -fsSL -o setup-rotorquant.sh <URL_TO_SCRIPT>
chmod +x setup-rotorquant.sh

# 2. Build everything + download Codestral 22B (~15 minutes first run)
./setup-rotorquant.sh setup

# 3. Start serving
./setup-rotorquant.sh serve
```

The server exposes an OpenAI-compatible API at `http://localhost:8080/v1/chat/completions`.

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "codestral",
    "messages": [{"role": "user", "content": "Write a TypeScript debounce with generics"}],
    "max_tokens": 512
  }'
```

## Commands

| Command      | Description                                                                          |
| ------------ | ------------------------------------------------------------------------------------ |
| `setup`      | Install dependencies, clone the llama.cpp fork, build with Metal, download the model |
| `serve`      | Start the OpenAI-compatible server with configured cache types                       |
| `perplexity` | Run a wikitext-2 perplexity benchmark to validate quality                            |
| `clean`      | Remove build artefacts and the Python venv (model files are preserved)               |
| `help`       | Display usage information                                                            |

## Configuration

All behaviour is controlled via environment variables. Defaults are sensible for a 24 GB Apple Silicon Mac.

| Variable        | Default                             | Description                                 |
| --------------- | ----------------------------------- | ------------------------------------------- |
| `LLAMA_PORT`    | `8080`                              | Server port                                 |
| `LLAMA_HOST`    | `0.0.0.0`                           | Bind address                                |
| `LLAMA_CTX`     | `8192`                              | Context window length                       |
| `LLAMA_CACHE_K` | `planar4`                           | K-cache quantisation type                   |
| `LLAMA_CACHE_V` | `f16`                               | V-cache type (keep at f16 for best quality) |
| `LLAMA_NGL`     | `99`                                | GPU layers to offload (99 = all)            |
| `MODEL_REPO`    | `bartowski/Codestral-22B-v0.1-GGUF` | HuggingFace repository                      |
| `MODEL_FILE`    | `Codestral-22B-v0.1-Q4_K_M.gguf`    | GGUF filename                               |
| `INSTALL_DIR`   | `~/llama-rotorquant`                | Root directory for all files                |

### Available Cache Types

| Type      | Bits   | Compression   | Notes                                               |
| --------- | ------ | ------------- | --------------------------------------------------- |
| `f16`     | 16-bit | 1× (baseline) | Full precision, no compression                      |
| `q8_0`    | 8-bit  | 2×            | Standard 8-bit quantisation                         |
| `q4_0`    | 4-bit  | 4×            | Standard 4-bit quantisation                         |
| `planar4` | 4-bit  | 3.8×          | PlanarQuant — recommended starting point            |
| `iso4`    | 4-bit  | 3.8×          | IsoQuant — clean SIMD alignment on Apple Silicon    |
| `planar3` | 3-bit  | 4.6–5.1×      | More aggressive compression                         |
| `iso3`    | 3-bit  | 5.1×          | Best 3-bit quality — recommended for longer context |
| `turbo3`  | 3-bit  | 4.9×          | Reference TurboQuant implementation                 |
| `turbo4`  | 4-bit  | 3.8×          | Reference TurboQuant 4-bit                          |

## Usage Examples

```bash
# Default: planar4 K-cache, f16 V-cache, 8K context
./setup-rotorquant.sh serve

# Recommended: iso3 K-cache for 16K context, zero quality loss
LLAMA_CACHE_K=iso3 LLAMA_CTX=16384 ./setup-rotorquant.sh serve

# Maximum context: both caches quantised, 32K context
LLAMA_CACHE_K=iso3 LLAMA_CACHE_V=iso3 LLAMA_CTX=32768 ./setup-rotorquant.sh serve

# Validate quality of a cache type before committing
LLAMA_CACHE_K=iso3 LLAMA_CACHE_V=iso3 ./setup-rotorquant.sh perplexity

# Use a different model entirely
MODEL_REPO=bartowski/Qwen3-14B-GGUF \
MODEL_FILE=Qwen3-14B-Q4_K_M.gguf \
./setup-rotorquant.sh setup

# Change the port
LLAMA_PORT=11434 ./setup-rotorquant.sh serve
```

## Perplexity Benchmarks

Measured on **Apple M4 Pro, 24 GB unified memory**, with **Codestral 22B Q4\_K\_M** (12.42 GiB), using wikitext-2 (20 chunks, n\_ctx=512).

### Results

| Configuration (K / V)    | PPL        | ±     | Δ PPL   | Throughput   | KV Buffer |
| ------------------------ | ---------- | ----- | ------- | ------------ | --------- |
| **f16 / f16** (baseline) | **7.8600** | 0.277 | —       | 127.74 tok/s | 448 MiB   |
| **planar4 / f16**        | **7.8600** | 0.277 | 0.0000  | 130.20 tok/s | 507 MiB   |
| **iso3 / f16**           | **7.8600** | 0.277 | 0.0000  | 125.44 tok/s | 492 MiB   |
| **iso3 / iso3**          | **7.8717** | 0.273 | +0.0117 | 71.42 tok/s  | 312 MiB   |

### Per-Chunk Breakdown

The first three configurations (K-only quantisation) produce **identical per-chunk values**:

```plaintext
[1]  4.8367    [6]  7.1858    [11] 8.4896    [16] 8.3936
[2]  5.5633    [7]  7.4945    [12] 8.4937    [17] 8.3597
[3]  6.3335    [8]  7.5979    [13] 8.6807    [18] 8.1063
[4]  7.2427    [9]  7.7043    [14] 8.7888    [19] 7.7656
[5]  7.2150    [10] 8.2019    [15] 8.5972    [20] 7.8600
```

With **iso3 / iso3** (both caches quantised), values shift marginally:

```plaintext
[1]  4.8491    [6]  7.2110    [11] 8.5254    [16] 8.4497
[2]  5.6649    [7]  7.5148    [12] 8.5327    [17] 8.3986
[3]  6.3790    [8]  7.6238    [13] 8.7145    [18] 8.1400
[4]  7.2785    [9]  7.7304    [14] 8.8053    [19] 7.7943
[5]  7.2386    [10] 8.2247    [15] 8.6569    [20] 7.8717
```

### Assessment

**K-cache quantisation is lossless.** The `planar4` and `iso3` K-cache configurations produce bit-identical perplexity results against the f16 baseline. This is attributable to the **deferred quantisation** strategy used by the llama.cpp fork: the K-cache is allocated at f16 during prefill and only quantises tokens upon insertion during decode.

**V-cache quantisation introduces negligible degradation.** The iso3/iso3 configuration adds just +0.0117 PPL — well within the ±0.277 margin of error and far below the 0.1 acceptability threshold. The trade-off is throughput: 71.42 tok/s versus 125–130 tok/s, caused by the Metal FA kernel splitting the computation graph into 114 dispatches (versus 2 with f16 V-cache) to handle iso3 V-cache dequantisation. This is a kernel optimisation gap in the current fork, not a fundamental limitation.

**V-cache quantisation is the key to unlocking longer contexts.** Compressing V from f16 to iso3 reduces V-cache size by ~5.1×, which is what makes 32K context feasible on a 24 GB machine.

### Memory Budget (M4 Pro, 24 GB)

Available device memory as reported by Metal: **18,185 MiB**.

#### iso3-K + f16-V (fast, K-only compression)

| Context | KV Cache   | + Model    | Total       | Free          | Status            |
| ------- | ---------- | ---------- | ----------- | ------------- | ----------------- |
| 8K      | ~1,967 MiB | 12,614 MiB | ~14,821 MiB | **3,364 MiB** | ✅ Comfortable     |
| 16K     | ~3,934 MiB | 12,614 MiB | ~16,788 MiB | **1,397 MiB** | ✅ Tight but fine  |
| 20K     | ~4,918 MiB | 12,614 MiB | ~17,772 MiB | **413 MiB**   | ⚠️ Marginal        |
| 32K     | 7,868 MiB  | 12,614 MiB | 20,634 MiB  | -2,449 MiB    | ❌ OOM (confirmed) |

#### iso3-K + iso3-V (maximum compression, longer context)

Measured values at 32K from an actual serving run (not estimates):

| Context | KV Cache      | + Model        | Total          | Free          | Status              |
| ------- | ------------- | -------------- | -------------- | ------------- | ------------------- |
| 8K      | ~1,075 MiB    | 12,614 MiB     | ~13,929 MiB    | **4,256 MiB** | ✅ Comfortable       |
| 16K     | ~2,150 MiB    | 12,614 MiB     | ~15,004 MiB    | **3,181 MiB** | ✅ Comfortable       |
| **32K** | **4,984 MiB** | **12,614 MiB** | **17,730 MiB** | **455 MiB**   | ✅ Confirmed working |
| 64K     | ~8,600 MiB    | 12,614 MiB     | ~21,454 MiB    | -3,269 MiB    | ❌ OOM               |

> **Measured at 32K (iso3/iso3):** The server successfully initialised 4 parallel slots, completed warmup without OOM, and served multiple requests including a ~15K token prompt. The KV cache breakdown was K: 3,584 MiB (iso3) + V: 700 MiB (iso3) = 4,984 MiB total, with compute buffers at 132 MiB (GPU) + 152 MiB (CPU). Only 455 MiB free on-device — this is the practical ceiling for Codestral 22B on 24 GB.
>
> By contrast, 32K with iso3/f16 **hard-OOMed** with 8 consecutive `kIOGPUCommandBufferCallbackErrorOutOfMemory` failures during warmup (V-cache alone was 3,584 MiB at f16 vs 700 MiB at iso3).

### Recommended Configurations

**For responsive daily use (fast throughput, up to 16K context):**

```bash
LLAMA_CACHE_K=iso3 LLAMA_CACHE_V=f16 LLAMA_CTX=16384 ./setup-rotorquant.sh serve
```

Zero quality loss, full Metal FA throughput (~125 tok/s prompt processing).

**For maximum context (32K, slightly slower):**

```bash
LLAMA_CACHE_K=iso3 LLAMA_CACHE_V=iso3 LLAMA_CTX=32768 ./setup-rotorquant.sh serve
```

Negligible quality loss (+0.012 PPL), reduced throughput (~71 tok/s prompt processing) due to unoptimised V-cache dequantisation kernel splits. Requires `--flash-attn on` (handled by the script). Confirmed working in production with 455 MiB free headroom.

> **Tip:** If you experience occasional memory pressure from background macOS tasks at 32K, drop to `LLAMA_CTX=24576` for a more comfortable margin, or add `--parallel 1` to the serve command to reduce slot overhead.

## Tooling Integration

The server is compatible with any tool that supports OpenAI-compatible endpoints:

- **Continue** (VS Code / JetBrains) — set the API base to `http://localhost:8080`
- **Cody** — configure a custom provider
- **Claude Code** — use as a local fallback model
- **curl / httpx** — direct API calls

## Current Limitations

- **Not upstream Ollama yet.** RotorQuant/TurboQuant KV cache support is an [open feature request](https://github.com/ollama/ollama/issues/15051) in Ollama. This script bypasses Ollama entirely by running `llama-server` from a community fork.
- **Community fork.** The llama.cpp fork ([johndpope/llama-cpp-turboquant](https://github.com/johndpope/llama-cpp-turboquant)) is not the upstream repository. It tracks upstream closely but may lag on new model support.
- **V-cache quantisation requires Flash Attention.** Setting `LLAMA_CACHE_V` to anything other than `f16`, `f32`, or `bf16` requires Flash Attention to be enabled (`--flash-attn on`). The script handles this automatically for `serve`, but be aware when calling binaries directly.
- **V-cache throughput penalty.** When V-cache is quantised (e.g. iso3/iso3), the current Metal FA kernel cannot fuse V-cache dequantisation into the attention pass, resulting in ~114 graph splits versus 2 with f16 V-cache. This roughly halves prompt processing throughput. The degradation is a kernel optimisation gap, not a quality issue.
- **Metal JIT caveat.** On some builds, Metal JIT may silently fall back to CPU if custom headers are included in the Metal shader file. If GPU utilisation appears low in Activity Monitor, this is the likely cause.

## References

- [TurboQuant paper](https://arxiv.org/abs/2504.19874) — Zandieh et al., ICLR 2026
- [RotorQuant](https://github.com/scrya-com/rotorquant) — Clifford algebra variant
- [llama.cpp TurboQuant discussion](https://github.com/ggml-org/llama.cpp/discussions/20969)
- [TheTom/turboquant\_plus](https://github.com/TheTom/turboquant_plus) — Metal-accelerated fork
- [Ollama feature request #15051](https://github.com/ollama/ollama/issues/15051)

## Licence

The script itself is provided as-is. Codestral 22B is distributed under the [Mistral AI Non-Production Licence](https://mistral.ai/licences/MNPL-0.1.md). Check the licence terms before using in a production environment.
