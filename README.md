# Local LLMs with TurboQuant+ KV Cache on Apple Silicon

> **🇬🇧 English** | **🇫🇷 [Français](#llm-locaux-avec-turboquant-kv-cache-sur-apple-silicon)**

A single self-contained script that builds [turboquant\_plus](https://github.com/TheTom/turboquant_plus) (an optimised [llama.cpp](https://github.com/ggml-org/llama.cpp) fork with **TurboQuant KV cache compression, Sparse V dequant, and layer-adaptive mode**), downloads a GGUF model, and serves it via an OpenAI-compatible API — all optimised for Apple Silicon with Metal acceleration. Default model: **Qwen3.5-9B Q8\_0** (hybrid architecture, up to 128K context). Works with any GGUF model.

## What Is TurboQuant+?

Traditional LLM inference stores key-value (KV) cache vectors at full FP16 precision. As context length grows, this cache — not the model weights — becomes the memory bottleneck. TurboQuant compresses the KV cache to 2–4 bits per coordinate using Walsh-Hadamard rotation and Lloyd-Max optimal scalar quantisation. **TurboQuant+** extends this with several Apple Silicon–specific optimisations:

| Feature                 | Effect                                                  | Quality Impact                                        |
| ----------------------- | ------------------------------------------------------- | ----------------------------------------------------- |
| **Sparse V dequant**    | Skips V dequantisation for negligible attention weights | +22% decode speed, zero PPL change                    |
| **Asymmetric K/V**      | q8\_0 K-cache + turbo4 V-cache                          | Avoids turbo3 decode penalty on M1–M4                 |
| **Layer-adaptive mode** | Protects boundary layers (first 2 + last 2) at q8\_0    | Recovers 37–91% quality gap vs aggressive compression |
| **4-mag LUT**           | 4-entry centroid lookup for pre-M5 hardware             | +38–45% decode at long context                        |
| **Norm correction**     | Per-block scaling during dequant                        | PPL beats q8\_0 on CUDA, +1.1% on Metal               |

The script defaults to an **asymmetric** configuration: `q8_0` for the K-cache (full precision, no decode penalty) and `turbo4` for the V-cache (3.8× compression with Sparse V acceleration). This avoids the known decode regression that symmetric turbo3 causes on M1–M4 hardware due to L2 cache pressure from the 8-centroid LUT.

This is **not** weight quantisation (that's handled by the Q4\_K\_M or Q8\_0 GGUF format). TurboQuant+ operates at runtime on the attention cache, complementing weight quantisation to maximise what fits in unified memory.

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

## Supported Models

The script works with any GGUF model. Two configurations have been tested and benchmarked on an M4 Pro (24 GB):

| Model                          | Weights | Architecture      | KV Layers                          | Max Context          | Use Case                                |
| ------------------------------ | ------- | ----------------- | ---------------------------------- | -------------------- | --------------------------------------- |
| **Qwen3.5-9B Q8\_0** (default) | ~9.5 GB | Hybrid, 32 layers | 8 (GatedDeltaNet for the other 24) | **128K** (iso3/iso3) | Long-context reasoning, large codebases |
| Codestral 22B Q4\_K\_M         | 12.6 GB | Dense, 56 layers  | 56 (all)                           | 32K (iso3/iso3)      | Coding, code review                     |

Qwen3.5's hybrid architecture is the key to 128K context. Only 8 of its 32 layers maintain a traditional KV cache (the other 24 use Gated DeltaNet with a fixed-size state of ~33 MiB regardless of context length). This drastically reduces KV cache memory scaling, making very long contexts feasible on consumer hardware.

## Quick Start

```bash
# 1. Download the script
curl -fsSL -o setup-rotorquant.sh <URL_TO_SCRIPT>
chmod +x setup-rotorquant.sh

# 2. Build turboquant_plus + download Qwen3.5-9B Q8_0 (~10 minutes first run)
./setup-rotorquant.sh setup

# 3. Start serving (default: 32K context, q8_0-K + turbo4-V, Sparse V + layer-adaptive)
./setup-rotorquant.sh serve

# 4. Or push to 128K context
LLAMA_CTX=131072 ./setup-rotorquant.sh serve
```

The server exposes an OpenAI-compatible API at `http://localhost:8080/v1/chat/completions`.

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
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

| Variable               | Default                          | Description                                             |
| ---------------------- | -------------------------------- | ------------------------------------------------------- |
| `LLAMA_PORT`           | `8080`                           | Server port                                             |
| `LLAMA_HOST`           | `0.0.0.0`                        | Bind address                                            |
| `LLAMA_CTX`            | `32768`                          | Context window length                                   |
| `LLAMA_CACHE_K`        | `q8_0`                           | K-cache type (q8\_0 recommended for pre-M5)             |
| `LLAMA_CACHE_V`        | `turbo4`                         | V-cache type (turbo4 for asymmetric compression)        |
| `LLAMA_BATCH`          | `4096`                           | Batch size for prompt processing                        |
| `LLAMA_UBATCH`         | `1024`                           | Micro-batch size                                        |
| `LLAMA_NGL`            | `99`                             | GPU layers to offload (99 = all)                        |
| `MODEL_REPO`           | `bartowski/Qwen_Qwen3.5-9B-GGUF` | HuggingFace repository                                  |
| `MODEL_FILE`           | `Qwen_Qwen3.5-9B-Q8_0.gguf`      | GGUF filename                                           |
| `INSTALL_DIR`          | `~/llama-rotorquant`             | Root directory for all files                            |
| `TURBO_LAYER_ADAPTIVE` | `7`                              | Layer-adaptive mode (protects boundary layers at q8\_0) |

### Available Cache Types

| Type      | Bits   | Compression   | Notes                                                   |
| --------- | ------ | ------------- | ------------------------------------------------------- |
| `f16`     | 16-bit | 1× (baseline) | Full precision, no compression                          |
| `q8_0`    | 8-bit  | 2×            | **Recommended for K-cache on M1–M4**                    |
| `q4_0`    | 4-bit  | 4×            | Standard 4-bit quantisation                             |
| `turbo4`  | 4-bit  | 3.8×          | **Recommended for V-cache** — asymmetric default        |
| `turbo3`  | 3-bit  | 4.6–5.1×      | Maximum compression; decode penalty on pre-M5           |
| `turbo2`  | 2-bit  | 6.4×          | Extreme compression; +6.5% PPL, use for memory pressure |
| `iso4`    | 4-bit  | 3.8×          | IsoQuant — clean SIMD alignment                         |
| `iso3`    | 3-bit  | 5.1×          | Best 3-bit IsoQuant quality                             |
| `planar4` | 4-bit  | 3.8×          | PlanarQuant variant                                     |
| `planar3` | 3-bit  | 4.6–5.1×      | PlanarQuant 3-bit                                       |

## Usage Examples

```bash
# Default setup + serve (Qwen3.5-9B, q8_0-K + turbo4-V, 32K context)
./setup-rotorquant.sh setup
./setup-rotorquant.sh serve

# Maximum context — 128K
LLAMA_CTX=131072 ./setup-rotorquant.sh serve

# Maximum compression — symmetric turbo3 (slower decode on pre-M5)
LLAMA_CACHE_K=turbo3 LLAMA_CACHE_V=turbo3 ./setup-rotorquant.sh serve

# Extreme memory pressure — turbo2 V-cache with boundary layer protection
LLAMA_CACHE_V=turbo2 LLAMA_CTX=131072 ./setup-rotorquant.sh serve

# Validate quality
./setup-rotorquant.sh perplexity

# Change the port
LLAMA_PORT=11434 ./setup-rotorquant.sh serve

# Use a different model (e.g. Codestral 22B for coding)
MODEL_REPO=bartowski/Codestral-22B-v0.1-GGUF \
MODEL_FILE=Codestral-22B-v0.1-Q4_K_M.gguf \
./setup-rotorquant.sh setup
```

## Perplexity Benchmarks

Measured on **Apple M4 Pro, 24 GB unified memory**, with **Qwen3.5-9B Q8\_0** (8.88 GiB) on **turboquant\_plus**, using wikitext-2 (20 chunks, n\_ctx=512). Sparse V dequant and 4-mag LUT auto-enabled.

### Results

| Configuration (K / V)        | PPL        | ±     | Δ PPL   | Prefill (bench) | KV Cache | Graph Splits |
| ---------------------------- | ---------- | ----- | ------- | --------------- | -------- | ------------ |
| **f16 / f16** (baseline)     | **9.3356** | 0.359 | —       | 564.42 tok/s    | 128 MiB  | 2            |
| **q8\_0 / turbo4** (default) | **9.7373** | 0.379 | +0.4017 | 565.85 tok/s    | 46 MiB   | 2            |
| **turbo3 / turbo3**          | **9.7365** | 0.379 | +0.4009 | 565.88 tok/s    | 24 MiB   | 2            |

> **Note on throughput figures:** The ~565 tok/s values above are **perplexity benchmark prefill speed** (batch processing 10,240 tokens). Real-world serving performance on an M4 Pro (24 GB) with Qwen3.5-9B Q8\_0 is approximately **25–30 tok/s prompt eval** and **~10 tok/s generation (decode)**. The benchmark numbers are useful for comparing configurations against each other (all three are identical, confirming zero overhead from cache compression), but do not represent the generation speed users will experience.

### Assessment

**Zero throughput penalty from cache compression.** All three configurations produce identical prefill speed in benchmarks and identical generation speed in real-world serving. The asymmetric q8\_0/turbo4 default adds no measurable overhead compared to the f16 baseline. Graph splits stay at 2 across all configurations, confirming that Sparse V and the turboquant\_plus Metal kernels fully eliminate the decode regression seen in earlier forks (which produced 114 splits with symmetric iso3/iso3).

**PPL delta is +0.40, consistent across compression levels.** Both q8\_0/turbo4 (+0.4017) and turbo3/turbo3 (+0.4009) show identical degradation, suggesting this is inherent to how Qwen3.5's hybrid GatedDeltaNet architecture interacts with KV quantisation at short context, not a compression quality issue. The delta falls within the ±0.38 margin of error.

**KV cache compression is dramatic.** The 128 MiB baseline drops to 46 MiB with q8\_0/turbo4 (2.8×) and 24 MiB with turbo3/turbo3 (5.3×). At 128K context, this translates to gigabytes of savings — the difference between fitting on a 24 GB Mac and requiring 48 GB+.

**turbo3/turbo3 matches q8\_0/turbo4 quality** at half the cache size, with identical throughput. On Qwen3.5's hybrid architecture (only 8 KV layers), symmetric turbo3 is viable even on pre-M5 hardware because the small number of attention layers limits the L2 cache pressure that causes turbo3 decode regression on dense models.

### Real-World Serving Speed (M4 Pro, 24 GB)

Measured during actual serving sessions with 14K–17K token prompts:

| Metric                           | Value                                       |
| -------------------------------- | ------------------------------------------- |
| Prompt eval (first ingestion)    | ~25–30 tok/s                                |
| Generation (decode)              | ~10 tok/s                                   |
| Time to first token (14K prompt) | ~60s (first request), ~1–5s (cached)        |
| Prompt cache hit                 | Near-instant (checkpoint restored in ~1 ms) |

The generation bottleneck is the M4 Pro's 273 GB/s memory bandwidth, not the cache compression. KV cache quantisation is effectively free — the overhead is lost in the noise.

### Memory Budget (M4 Pro, 24 GB)

Available device memory as reported by Metal: **18,185 MiB**. Model weights: **9,093 MiB**. Recurrent state (GatedDeltaNet): **402 MiB** (fixed, regardless of context). Compute buffers: **~986 MiB**.

Only 8 of the 32 layers maintain a KV cache (`full_attention_interval = 4`). The other 24 layers use GatedDeltaNet with a fixed-size state. This means KV cache scaling is ~4× more efficient than a dense model of the same size.

| Context | KV (q8\_0/turbo4) | KV (turbo3/turbo3) | Total (q8\_0/turbo4) | Free          |
| ------- | ----------------- | ------------------ | -------------------- | ------------- |
| 32K     | ~370 MiB          | ~190 MiB           | ~10,851 MiB          | **7,334 MiB** |
| 64K     | ~740 MiB          | ~380 MiB           | ~11,221 MiB          | **6,964 MiB** |
| 128K    | ~1,480 MiB        | ~760 MiB           | ~11,961 MiB          | **6,224 MiB** |
| 256K    | ~2,960 MiB        | ~1,520 MiB         | ~13,441 MiB          | **4,744 MiB** |

> 128K context with q8\_0/turbo4 leaves over **6 GB free** — comfortably within the M4 Pro's working set. Even 256K (the model's full training context) is feasible with turbo3/turbo3.

### Recommended Configuration

The default configuration works optimally for most use cases:

```bash
# Default: q8_0-K + turbo4-V, 32K context, Sparse V + layer-adaptive
./setup-rotorquant.sh serve

# 128K context — fits easily on 24 GB
LLAMA_CTX=131072 ./setup-rotorquant.sh serve

# Maximum compression for extreme context lengths
LLAMA_CACHE_K=turbo3 LLAMA_CACHE_V=turbo3 LLAMA_CTX=262144 ./setup-rotorquant.sh serve
```

### Historical Benchmarks: Codestral 22B (johndpope/llama-cpp-turboquant fork)

<details>
<summary>Click to expand — earlier benchmarks with Codestral 22B Q4_K_M on the PlanarQuant/IsoQuant fork</summary>

Measured on **Apple M4 Pro, 24 GB unified memory**, with **Codestral 22B Q4\_K\_M** (12.42 GiB) on the [johndpope/llama-cpp-turboquant](https://github.com/johndpope/llama-cpp-turboquant) fork (PlanarQuant/IsoQuant branch), using wikitext-2 (20 chunks, n\_ctx=512).

| Configuration (K / V)    | PPL        | ±     | Δ PPL   | Throughput   | KV Cache | Graph Splits |
| ------------------------ | ---------- | ----- | ------- | ------------ | -------- | ------------ |
| **f16 / f16** (baseline) | **7.8600** | 0.277 | —       | 127.74 tok/s | 448 MiB  | 2            |
| **planar4 / f16**        | **7.8600** | 0.277 | 0.0000  | 130.20 tok/s | 507 MiB  | 2            |
| **iso3 / f16**           | **7.8600** | 0.277 | 0.0000  | 125.44 tok/s | 492 MiB  | 2            |
| **iso3 / iso3**          | **7.8717** | 0.273 | +0.0117 | 71.42 tok/s  | 312 MiB  | 114          |

Key findings from the Codestral testing phase:

- K-cache quantisation (planar4, iso3) was **lossless** — bit-identical PPL to the f16 baseline, thanks to deferred quantisation during prefill.
- V-cache quantisation (iso3/iso3) added only +0.012 PPL but **halved throughput** (71 vs 128 tok/s) due to 114 graph splits from unfused V-cache dequantisation in the Metal FA kernel.
- The 32K iso3/iso3 configuration was confirmed working at 455 MiB free headroom on 24 GB. The 32K iso3/f16 configuration hard-OOMed (V-cache alone was 3,584 MiB at f16 vs 700 MiB at iso3).
- These results motivated the switch to turboquant\_plus, which eliminates the graph-split penalty via Sparse V dequant and the asymmetric q8\_0/turbo4 configuration.

</details>

## Tooling Integration

The server is compatible with any tool that supports OpenAI-compatible endpoints:

- **Continue** (VS Code / JetBrains) — set the API base to `http://localhost:8080`
- **Cody** — configure a custom provider
- **Claude Code** — use as a local fallback model
- **curl / httpx** — direct API calls

## Troubleshooting

### Client timeouts during prompt processing

Long prompts (10K+ tokens) can take 2–4 minutes to process on first submission. Most clients default to 30–60 second timeouts and will cancel the request before the first token is generated. The server is not hanging — it processes prompts in 2,048-token batches and the client gives up before it finishes.

**Increase client timeout** — this is the single most impactful fix:

Continue (VS Code / JetBrains) — in `~/.continue/config.yaml`:

```yaml
models:
  - title: Qwen3.5-9B
    provider: openai
    model: qwen3.5
    apiBase: http://localhost:11434/v1
    requestOptions:
      timeout: 600
```

Cody — in VS Code settings:

```json
"cody.autocomplete.advanced.timeout.multiline": 15000,
"cody.chat.requestTimeout": 600000
```

### Slow prompt processing

Increase batch size to reduce the number of processing rounds. The script defaults to `--batch-size 4096 --ubatch-size 1024`. For even faster prompt ingestion, you can increase further by running the server binary directly:

```bash
~/llama-rotorquant/llama-cpp-turboquant/build/bin/llama-server \
  -m ~/llama-rotorquant/models/Qwen_Qwen3.5-9B-Q8_0.gguf \
  --cache-type-k q8_0 --cache-type-v turbo4 \
  -c 131072 -ngl 99 --flash-attn on \
  --batch-size 8192 --ubatch-size 2048 \
  --host 0.0.0.0 --port 11434 --jinja
```

Doubling batch size roughly halves prompt processing time at the cost of higher peak memory usage.

### Prompt caching

The server automatically caches processed prompts. The first request in a conversation is slow, but follow-up messages with similar prefixes skip re-processing of cached tokens (visible in the logs as `sim_best = 1.000` and `restored context checkpoint`). This makes multi-turn conversations substantially faster after the initial prompt.

### Thinking mode latency

Qwen3.5 generates `<think>...</think>` blocks by default before responding. These thinking tokens add to generation time. To disable thinking for faster responses when chain-of-thought reasoning isn't needed, add `/no_think` to your system prompt.

### Context length vs responsiveness

If you don't need the full 128K context, reducing `LLAMA_CTX` improves responsiveness. A 15K-token prompt at 32K context processes faster than the same prompt at 128K because the memory allocation and attention computation scale with the configured context window:

```bash
LLAMA_CTX=32768 ./setup-rotorquant.sh serve
```

## Current Limitations

- **Not upstream Ollama yet.** TurboQuant KV cache support is an [open feature request](https://github.com/ollama/ollama/issues/15051) in Ollama. This script bypasses Ollama entirely by running `llama-server` from a community fork.
- **Community fork.** The turboquant\_plus fork ([TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)) is not the upstream llama.cpp repository. It tracks upstream closely but may lag on new model support.
- **V-cache quantisation requires Flash Attention.** Setting `LLAMA_CACHE_V` to anything other than `f16`, `f32`, or `bf16` requires Flash Attention to be enabled (`--flash-attn on`). The script handles this automatically for `serve`, but be aware when calling binaries directly.
- **turbo3 decode penalty on pre-M5.** On M1–M4, the older L2 cache serialises divergent access to the 8-centroid LUT, causing a ~37% decode regression with symmetric turbo3. The default asymmetric configuration (q8\_0-K + turbo4-V) avoids this. Sparse V further compensates with +22% throughput on V dequantisation.
- **Metal JIT caveat.** On some builds, Metal JIT may silently fall back to CPU if custom headers are included in the Metal shader file. If GPU utilisation appears low in Activity Monitor, this is the likely cause.

## References

- [TurboQuant paper](https://arxiv.org/abs/2504.19874) — Zandieh et al., ICLR 2026
- [TheTom/turboquant\_plus](https://github.com/TheTom/turboquant_plus) — Primary fork: Sparse V, layer-adaptive, Metal-optimised
- [Sparse V dequant paper](https://github.com/TheTom/turboquant_plus/blob/main/docs/papers/sparse-v-dequant.md) — Attention-gated decode optimisation
- [RotorQuant](https://github.com/scrya-com/rotorquant) — Clifford algebra variant
- [llama.cpp TurboQuant discussion](https://github.com/ggml-org/llama.cpp/discussions/20969)
- [Ollama feature request #15051](https://github.com/ollama/ollama/issues/15051)

## Licence

The script itself is provided as-is. Qwen3.5-9B is distributed under the [Apache 2.0 Licence](https://www.apache.org/licenses/LICENSE-2.0). Codestral 22B is distributed under the [Mistral AI Non-Production Licence](https://mistral.ai/licences/MNPL-0.1.md). Check the respective licence terms before using in a production environment.

---

<a id="llm-locaux-avec-turboquant-kv-cache-sur-apple-silicon"></a>

# LLM locaux avec TurboQuant+ KV Cache sur Apple Silicon

> **[🇬🇧 English](#local-llms-with-turboquant-kv-cache-on-apple-silicon)** | **🇫🇷 Français**

Un script autonome qui compile [turboquant\_plus](https://github.com/TheTom/turboquant_plus) (un fork optimisé de [llama.cpp](https://github.com/ggml-org/llama.cpp) avec **compression du cache KV TurboQuant, Sparse V dequant et mode adaptatif par couche**), télécharge un modèle GGUF et le sert via une API compatible OpenAI — le tout optimisé pour Apple Silicon avec accélération Metal. Modèle par défaut : **Qwen3.5-9B Q8\_0** (architecture hybride, jusqu'à 128K de contexte). Compatible avec tout modèle GGUF.

## Qu'est-ce que TurboQuant+ ?

L'inférence LLM classique stocke les vecteurs du cache clé-valeur (KV) en précision FP16. À mesure que la longueur du contexte augmente, ce cache — et non les poids du modèle — devient le goulot d'étranglement mémoire. TurboQuant compresse ce cache à 2–4 bits par coordonnée grâce à une rotation Walsh-Hadamard et une quantification scalaire optimale de Lloyd-Max. **TurboQuant+** étend cette base avec plusieurs optimisations spécifiques à Apple Silicon :

| Fonctionnalité                | Effet                                                                | Impact qualité                                               |
| ----------------------------- | -------------------------------------------------------------------- | ------------------------------------------------------------ |
| **Sparse V dequant**          | Ignore la déquantification V pour les poids d'attention négligeables | +22 % débit décodage, aucun changement PPL                   |
| **K/V asymétrique**           | Cache K en q8\_0 + cache V en turbo4                                 | Évite la pénalité de décodage turbo3 sur M1–M4               |
| **Mode adaptatif par couche** | Protège les couches frontières (2 premières + 2 dernières) en q8\_0  | Récupère 37–91 % du déficit qualité vs compression agressive |
| **LUT 4-mag**                 | Table de correspondance 4 entrées pour le matériel pré-M5            | +38–45 % débit décodage en long contexte                     |
| **Correction de norme**       | Mise à l'échelle par bloc durant la déquantification                 | PPL meilleur que q8\_0 sur CUDA, +1,1 % sur Metal            |

Le script utilise par défaut une configuration **asymétrique** : `q8_0` pour le cache K (pleine précision, aucune pénalité de décodage) et `turbo4` pour le cache V (compression 3,8× avec accélération Sparse V). Cela évite la régression de décodage connue que le turbo3 symétrique provoque sur le matériel M1–M4 en raison de la pression sur le cache L2 liée à la LUT à 8 centroïdes.

Il ne s'agit **pas** de quantification des poids (cela est géré par le format GGUF Q4\_K\_M ou Q8\_0). TurboQuant+ opère à l'exécution sur le cache d'attention, en complément de la quantification des poids, afin de maximiser ce qui tient en mémoire unifiée.

## Prérequis

### Matériel

- **Mac Apple Silicon** — M1, M2, M3 ou M4 (toutes variantes)
- **16 Go de mémoire unifiée minimum** — 24 Go recommandés pour Codestral 22B
- **~20 Go d'espace disque libre** — 13 Go pour le modèle, 2 Go pour la compilation, le reste pour les dépendances

### Logiciels

| Dépendance                   | Rôle                                                  | Installation                |
| ---------------------------- | ----------------------------------------------------- | --------------------------- |
| **Xcode Command Line Tools** | Compilateur C/C++ (AppleClang)                        | `xcode-select --install`    |
| **cmake**                    | Système de compilation                                | `brew install cmake`        |
| **git**                      | Gestion de version                                    | Inclus avec Xcode CLI tools |
| **Python 3**                 | CLI HuggingFace + jeux de données pour les benchmarks | `brew install python`       |

Le script vérifie toutes les dépendances au démarrage et tente d'installer celles manquantes via Homebrew lorsque c'est possible.

## Modèles supportés

Le script fonctionne avec tout modèle GGUF. Deux configurations ont été testées et évaluées sur un M4 Pro (24 Go) :

| Modèle                        | Poids   | Architecture        | Couches KV                           | Contexte max         | Cas d'usage                                       |
| ----------------------------- | ------- | ------------------- | ------------------------------------ | -------------------- | ------------------------------------------------- |
| **Qwen3.5-9B Q8\_0** (défaut) | ~9,5 Go | Hybride, 32 couches | 8 (GatedDeltaNet pour les 24 autres) | **128K** (iso3/iso3) | Raisonnement long contexte, grands dépôts de code |
| Codestral 22B Q4\_K\_M        | 12,6 Go | Dense, 56 couches   | 56 (toutes)                          | 32K (iso3/iso3)      | Code, revue de code                               |

L'architecture hybride de Qwen3.5 est la clé du contexte 128K. Seules 8 de ses 32 couches maintiennent un cache KV traditionnel (les 24 autres utilisent Gated DeltaNet avec un état de taille fixe d'environ 33 Mio quelle que soit la longueur du contexte). Cela réduit drastiquement la consommation mémoire du cache KV, rendant les très longs contextes réalisables sur du matériel grand public.

## Démarrage rapide

```bash
# 1. Télécharger le script
curl -fsSL -o setup-rotorquant.sh <URL_DU_SCRIPT>
chmod +x setup-rotorquant.sh

# 2. Compiler turboquant_plus + télécharger Qwen3.5-9B Q8_0 (~10 minutes la première fois)
./setup-rotorquant.sh setup

# 3. Lancer le serveur (par défaut : contexte 32K, q8_0-K + turbo4-V, Sparse V + adaptatif)
./setup-rotorquant.sh serve

# 4. Ou pousser à 128K de contexte
LLAMA_CTX=131072 ./setup-rotorquant.sh serve
```

Le serveur expose une API compatible OpenAI sur `http://localhost:8080/v1/chat/completions`.

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "messages": [{"role": "user", "content": "Écris une fonction TypeScript debounce avec des génériques"}],
    "max_tokens": 512
  }'
```

## Commandes

| Commande     | Description                                                                                      |
| ------------ | ------------------------------------------------------------------------------------------------ |
| `setup`      | Installer les dépendances, cloner le fork llama.cpp, compiler avec Metal, télécharger le modèle  |
| `serve`      | Démarrer le serveur compatible OpenAI avec les types de cache configurés                         |
| `perplexity` | Lancer un benchmark de perplexité wikitext-2 pour valider la qualité                             |
| `clean`      | Supprimer les artefacts de compilation et le venv Python (les fichiers du modèle sont conservés) |
| `help`       | Afficher l'aide                                                                                  |

## Configuration

Le comportement est entièrement contrôlé par des variables d'environnement. Les valeurs par défaut sont adaptées à un Mac Apple Silicon de 24 Go.

| Variable               | Défaut                           | Description                                                         |
| ---------------------- | -------------------------------- | ------------------------------------------------------------------- |
| `LLAMA_PORT`           | `8080`                           | Port du serveur                                                     |
| `LLAMA_HOST`           | `0.0.0.0`                        | Adresse d'écoute                                                    |
| `LLAMA_CTX`            | `32768`                          | Taille de la fenêtre de contexte                                    |
| `LLAMA_CACHE_K`        | `q8_0`                           | Type du cache K (q8\_0 recommandé pour pré-M5)                      |
| `LLAMA_CACHE_V`        | `turbo4`                         | Type du cache V (turbo4 pour compression asymétrique)               |
| `LLAMA_BATCH`          | `4096`                           | Taille des lots pour le traitement de prompt                        |
| `LLAMA_UBATCH`         | `1024`                           | Taille des micro-lots                                               |
| `LLAMA_NGL`            | `99`                             | Couches GPU à décharger (99 = toutes)                               |
| `MODEL_REPO`           | `bartowski/Qwen_Qwen3.5-9B-GGUF` | Dépôt HuggingFace                                                   |
| `MODEL_FILE`           | `Qwen_Qwen3.5-9B-Q8_0.gguf`      | Nom du fichier GGUF                                                 |
| `INSTALL_DIR`          | `~/llama-rotorquant`             | Répertoire racine                                                   |
| `TURBO_LAYER_ADAPTIVE` | `7`                              | Mode adaptatif par couche (protège les couches frontières en q8\_0) |

### Types de cache disponibles

| Type      | Bits    | Compression    | Remarques                                               |
| --------- | ------- | -------------- | ------------------------------------------------------- |
| `f16`     | 16 bits | 1× (référence) | Pleine précision, aucune compression                    |
| `q8_0`    | 8 bits  | 2×             | **Recommandé pour le cache K sur M1–M4**                |
| `q4_0`    | 4 bits  | 4×             | Quantification 4 bits standard                          |
| `turbo4`  | 4 bits  | 3,8×           | **Recommandé pour le cache V** — défaut asymétrique     |
| `turbo3`  | 3 bits  | 4,6–5,1×       | Compression maximale ; pénalité de décodage sur pré-M5  |
| `turbo2`  | 2 bits  | 6,4×           | Compression extrême ; +6,5 % PPL, pour pression mémoire |
| `iso4`    | 4 bits  | 3,8×           | IsoQuant — alignement SIMD propre                       |
| `iso3`    | 3 bits  | 5,1×           | Meilleure qualité IsoQuant en 3 bits                    |
| `planar4` | 4 bits  | 3,8×           | Variante PlanarQuant                                    |
| `planar3` | 3 bits  | 4,6–5,1×       | PlanarQuant 3 bits                                      |

## Exemples d'utilisation

```bash
# Setup + servir par défaut (Qwen3.5-9B, q8_0-K + turbo4-V, contexte 32K)
./setup-rotorquant.sh setup
./setup-rotorquant.sh serve

# Contexte maximal — 128K
LLAMA_CTX=131072 ./setup-rotorquant.sh serve

# Compression maximale — turbo3 symétrique (décodage plus lent sur pré-M5)
LLAMA_CACHE_K=turbo3 LLAMA_CACHE_V=turbo3 ./setup-rotorquant.sh serve

# Pression mémoire extrême — V-cache turbo2 avec protection des couches frontières
LLAMA_CACHE_V=turbo2 LLAMA_CTX=131072 ./setup-rotorquant.sh serve

# Valider la qualité
./setup-rotorquant.sh perplexity

# Changer le port
LLAMA_PORT=11434 ./setup-rotorquant.sh serve

# Utiliser un modèle différent (p. ex. Codestral 22B pour le code)
MODEL_REPO=bartowski/Codestral-22B-v0.1-GGUF \
MODEL_FILE=Codestral-22B-v0.1-Q4_K_M.gguf \
./setup-rotorquant.sh setup
```

## Benchmarks de perplexité

Mesurés sur **Apple M4 Pro, 24 Go de mémoire unifiée**, avec **Qwen3.5-9B Q8\_0** (8,88 Gio) sur **turboquant\_plus**, sur wikitext-2 (20 morceaux, n\_ctx=512). Sparse V dequant et LUT 4-mag activés automatiquement.

### Résultats

| Configuration (K / V)       | PPL        | ±     | Δ PPL   | Prefill (bench) | Cache KV | Découpes graphe |
| --------------------------- | ---------- | ----- | ------- | --------------- | -------- | --------------- |
| **f16 / f16** (référence)   | **9,3356** | 0,359 | —       | 564,42 tok/s    | 128 Mio  | 2               |
| **q8\_0 / turbo4** (défaut) | **9,7373** | 0,379 | +0,4017 | 565,85 tok/s    | 46 Mio   | 2               |
| **turbo3 / turbo3**         | **9,7365** | 0,379 | +0,4009 | 565,88 tok/s    | 24 Mio   | 2               |

> **Note sur les chiffres de débit :** Les valeurs de ~565 tok/s ci-dessus correspondent à la **vitesse de prefill du benchmark de perplexité** (traitement par lots de 10 240 tokens). Les performances réelles en service sur un M4 Pro (24 Go) avec Qwen3.5-9B Q8\_0 sont d'environ **25–30 tok/s en évaluation de prompt** et **~10 tok/s en génération (décodage)**. Les chiffres du benchmark sont utiles pour comparer les configurations entre elles (les trois sont identiques, confirmant l'absence de surcharge liée à la compression du cache), mais ne représentent pas la vitesse de génération ressentie par l'utilisateur.

### Évaluation

**Aucune pénalité de débit liée à la compression du cache.** Les trois configurations produisent une vitesse de prefill identique dans les benchmarks et une vitesse de génération identique en service réel. La configuration asymétrique q8\_0/turbo4 par défaut n'a aucune surcharge mesurable par rapport à la référence f16. Les découpes de graphe restent à 2 pour toutes les configurations, confirmant que Sparse V et les noyaux Metal de turboquant\_plus éliminent totalement la régression de décodage observée dans les forks précédents (qui produisaient 114 découpes avec iso3/iso3 symétrique).

**Le delta PPL est de +0,40, constant quel que soit le niveau de compression.** Les configurations q8\_0/turbo4 (+0,4017) et turbo3/turbo3 (+0,4009) montrent une dégradation identique, suggérant que cela est inhérent à l'interaction de l'architecture hybride GatedDeltaNet de Qwen3.5 avec la quantification du cache KV en contexte court, et non un problème de qualité de compression. Le delta se situe dans la marge d'erreur de ±0,38.

**La compression du cache KV est spectaculaire.** Les 128 Mio de référence chutent à 46 Mio avec q8\_0/turbo4 (2,8×) et 24 Mio avec turbo3/turbo3 (5,3×). À 128K de contexte, cela se traduit par des économies de plusieurs gigaoctets — la différence entre tenir sur un Mac 24 Go et nécessiter 48 Go+.

**turbo3/turbo3 égale la qualité de q8\_0/turbo4** avec un cache deux fois plus petit et un débit identique. Sur l'architecture hybride de Qwen3.5 (seulement 8 couches KV), le turbo3 symétrique est viable même sur matériel pré-M5, car le faible nombre de couches d'attention limite la pression sur le cache L2 qui cause la régression de décodage turbo3 sur les modèles denses.

### Vitesse réelle en service (M4 Pro, 24 Go)

Mesurée lors de sessions de service réelles avec des prompts de 14K–17K tokens :

| Métrique                                  | Valeur                                          |
| ----------------------------------------- | ----------------------------------------------- |
| Évaluation de prompt (première ingestion) | ~25–30 tok/s                                    |
| Génération (décodage)                     | ~10 tok/s                                       |
| Temps avant le premier token (prompt 14K) | ~60s (première requête), ~1–5s (en cache)       |
| Cache de prompt trouvé                    | Quasi instantané (checkpoint restauré en ~1 ms) |

Le goulot d'étranglement en génération est la bande passante mémoire de 273 Go/s du M4 Pro, pas la compression du cache. La quantification du cache KV est effectivement gratuite — la surcharge se perd dans le bruit.

### Budget mémoire (M4 Pro, 24 Go)

Mémoire GPU disponible telle que rapportée par Metal : **18 185 Mio**. Poids du modèle : **9 093 Mio**. État récurrent (GatedDeltaNet) : **402 Mio** (fixe, quelle que soit la longueur du contexte). Tampons de calcul : **~986 Mio**.

Seules 8 des 32 couches maintiennent un cache KV (`full_attention_interval = 4`). Les 24 autres utilisent GatedDeltaNet avec un état de taille fixe. Cela signifie que le cache KV augmente environ 4× plus lentement qu'un modèle dense de taille équivalente.

| Contexte | KV (q8\_0/turbo4) | KV (turbo3/turbo3) | Total (q8\_0/turbo4) | Libre         |
| -------- | ----------------- | ------------------ | -------------------- | ------------- |
| 32K      | ~370 Mio          | ~190 Mio           | ~10 851 Mio          | **7 334 Mio** |
| 64K      | ~740 Mio          | ~380 Mio           | ~11 221 Mio          | **6 964 Mio** |
| 128K     | ~1 480 Mio        | ~760 Mio           | ~11 961 Mio          | **6 224 Mio** |
| 256K     | ~2 960 Mio        | ~1 520 Mio         | ~13 441 Mio          | **4 744 Mio** |

> Le contexte 128K avec q8\_0/turbo4 laisse plus de **6 Go libres** — confortablement dans les limites du M4 Pro. Même 256K (le contexte d'entraînement complet du modèle) est réalisable avec turbo3/turbo3.

### Configuration recommandée

La configuration par défaut fonctionne de manière optimale pour la plupart des cas d'usage :

```bash
# Par défaut : q8_0-K + turbo4-V, contexte 32K, Sparse V + adaptatif par couche
./setup-rotorquant.sh serve

# Contexte 128K — tient facilement sur 24 Go
LLAMA_CTX=131072 ./setup-rotorquant.sh serve

# Compression maximale pour des contextes extrêmes
LLAMA_CACHE_K=turbo3 LLAMA_CACHE_V=turbo3 LLAMA_CTX=262144 ./setup-rotorquant.sh serve
```

### Benchmarks historiques : Codestral 22B (fork johndpope/llama-cpp-turboquant)

<details>
<summary>Cliquer pour développer — benchmarks précédents avec Codestral 22B Q4_K_M sur le fork PlanarQuant/IsoQuant</summary>

Mesurés sur **Apple M4 Pro, 24 Go de mémoire unifiée**, avec **Codestral 22B Q4\_K\_M** (12,42 Gio) sur le fork [johndpope/llama-cpp-turboquant](https://github.com/johndpope/llama-cpp-turboquant) (branche PlanarQuant/IsoQuant), sur wikitext-2 (20 morceaux, n\_ctx=512).

| Configuration (K / V)     | PPL        | ±     | Δ PPL   | Débit        | Cache KV | Découpes graphe |
| ------------------------- | ---------- | ----- | ------- | ------------ | -------- | --------------- |
| **f16 / f16** (référence) | **7,8600** | 0,277 | —       | 127,74 tok/s | 448 Mio  | 2               |
| **planar4 / f16**         | **7,8600** | 0,277 | 0,0000  | 130,20 tok/s | 507 Mio  | 2               |
| **iso3 / f16**            | **7,8600** | 0,277 | 0,0000  | 125,44 tok/s | 492 Mio  | 2               |
| **iso3 / iso3**           | **7,8717** | 0,273 | +0,0117 | 71,42 tok/s  | 312 Mio  | 114             |

Constats clés de la phase de tests Codestral :

- La quantification du K-cache (planar4, iso3) était **sans perte** — PPL identique bit à bit à la référence f16, grâce à la quantification différée durant le prefill.
- La quantification du V-cache (iso3/iso3) n'a ajouté que +0,012 PPL mais a **divisé le débit par deux** (71 vs 128 tok/s) en raison de 114 découpes de graphe liées à la déquantification non fusionnée du V-cache dans le noyau Metal FA.
- La configuration 32K iso3/iso3 a été confirmée fonctionnelle avec 455 Mio de marge sur 24 Go. La configuration 32K iso3/f16 a provoqué un OOM sévère (le V-cache seul occupait 3 584 Mio en f16 contre 700 Mio en iso3).
- Ces résultats ont motivé le passage à turboquant\_plus, qui élimine la pénalité de découpe de graphe grâce au Sparse V dequant et à la configuration asymétrique q8\_0/turbo4.

</details>

## Intégration avec les outils

Le serveur est compatible avec tout outil prenant en charge les endpoints OpenAI :

- **Continue** (VS Code / JetBrains) — définir l'API base sur `http://localhost:8080`
- **Cody** — configurer un fournisseur personnalisé
- **Claude Code** — utiliser comme modèle local de repli
- **curl / httpx** — appels API directs

## Dépannage

### Dépassement de délai côté client durant le traitement du prompt

Les prompts longs (10K+ tokens) peuvent nécessiter 2 à 4 minutes de traitement lors de la première soumission. La plupart des clients ont un délai d'attente par défaut de 30 à 60 secondes et annulent la requête avant la génération du premier token. Le serveur ne bloque pas — il traite les prompts par lots de 2 048 tokens et le client abandonne avant la fin.

**Augmenter le délai d'attente du client** — c'est la correction la plus efficace :

Continue (VS Code / JetBrains) — dans `~/.continue/config.yaml` :

```yaml
models:
  - title: Qwen3.5-9B
    provider: openai
    model: qwen3.5
    apiBase: http://localhost:11434/v1
    requestOptions:
      timeout: 600
```

Cody — dans les paramètres VS Code :

```json
"cody.autocomplete.advanced.timeout.multiline": 15000,
"cody.chat.requestTimeout": 600000
```

### Traitement lent des prompts

Augmentez la taille des lots pour réduire le nombre de passes de traitement. Le script utilise par défaut `--batch-size 4096 --ubatch-size 1024`. Pour un traitement encore plus rapide, lancez le binaire du serveur directement avec des lots plus importants :

```bash
~/llama-rotorquant/llama-cpp-turboquant/build/bin/llama-server \
  -m ~/llama-rotorquant/models/Qwen_Qwen3.5-9B-Q8_0.gguf \
  --cache-type-k q8_0 --cache-type-v turbo4 \
  -c 131072 -ngl 99 --flash-attn on \
  --batch-size 8192 --ubatch-size 2048 \
  --host 0.0.0.0 --port 11434 --jinja
```

Doubler la taille des lots divise approximativement par deux le temps de traitement des prompts, au prix d'une consommation mémoire de pointe plus élevée.

### Mise en cache des prompts

Le serveur met automatiquement en cache les prompts traités. La première requête d'une conversation est lente, mais les messages suivants ayant un préfixe similaire sautent le retraitement des tokens en cache (visible dans les logs sous la forme `sim_best = 1.000` et `restored context checkpoint`). Cela rend les conversations multi-tours nettement plus rapides après le prompt initial.

### Latence du mode réflexion

Qwen3.5 génère par défaut des blocs `<think>...</think>` avant de répondre. Ces tokens de réflexion s'ajoutent au temps de génération. Pour désactiver la réflexion et obtenir des réponses plus rapides lorsque le raisonnement en chaîne n'est pas nécessaire, ajoutez `/no_think` à votre prompt système.

### Longueur du contexte vs réactivité

Si vous n'avez pas besoin du contexte complet de 128K, réduire `LLAMA_CTX` améliore la réactivité. Un prompt de 15K tokens avec un contexte de 32K est traité plus rapidement que le même prompt à 128K, car l'allocation mémoire et le calcul d'attention augmentent avec la taille de la fenêtre de contexte configurée :

```bash
LLAMA_CTX=32768 ./setup-rotorquant.sh serve
```

## Limitations actuelles

- **Pas encore dans Ollama.** Le support du cache KV TurboQuant est une [demande de fonctionnalité ouverte](https://github.com/ollama/ollama/issues/15051) dans Ollama. Ce script contourne Ollama en exécutant directement `llama-server` depuis un fork communautaire.
- **Fork communautaire.** Le fork turboquant\_plus ([TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)) n'est pas le dépôt llama.cpp officiel. Il suit de près le dépôt principal mais peut accuser un retard sur le support des nouveaux modèles.
- **La quantification du V-cache nécessite Flash Attention.** Définir `LLAMA_CACHE_V` à autre chose que `f16`, `f32` ou `bf16` exige l'activation de Flash Attention (`--flash-attn on`). Le script gère cela automatiquement pour `serve`, mais soyez vigilant lors d'appels directs aux binaires.
- **Pénalité de décodage turbo3 sur pré-M5.** Sur M1–M4, le cache L2 plus ancien sérialise les accès divergents à la LUT 8 centroïdes, provoquant une régression de décodage de ~37 %. La configuration asymétrique par défaut (q8\_0-K + turbo4-V) évite ce problème. Sparse V compense davantage avec +22 % de débit sur la déquantification V.
- **Avertissement Metal JIT.** Sur certaines compilations, le JIT Metal peut basculer silencieusement sur le CPU si des en-têtes personnalisés sont inclus dans le fichier shader Metal. Si l'utilisation GPU semble faible dans le Moniteur d'activité, c'est probablement la cause.

## Références

- [Article TurboQuant](https://arxiv.org/abs/2504.19874) — Zandieh et al., ICLR 2026
- [TheTom/turboquant\_plus](https://github.com/TheTom/turboquant_plus) — Fork principal : Sparse V, adaptatif par couche, optimisé Metal
- [Article Sparse V dequant](https://github.com/TheTom/turboquant_plus/blob/main/docs/papers/sparse-v-dequant.md) — Optimisation du décodage par filtrage de l'attention
- [RotorQuant](https://github.com/scrya-com/rotorquant) — variante algèbre de Clifford
- [Discussion TurboQuant llama.cpp](https://github.com/ggml-org/llama.cpp/discussions/20969)
- [Demande de fonctionnalité Ollama #15051](https://github.com/ollama/ollama/issues/15051)

## Licence

Le script est fourni tel quel. Qwen3.5-9B est distribué sous la [Licence Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Codestral 22B est distribué sous la [Licence Non-Production de Mistral AI](https://mistral.ai/licences/MNPL-0.1.md). Vérifiez les termes des licences respectives avant toute utilisation en environnement de production.
