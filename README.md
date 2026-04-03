# Local LLMs with RotorQuant KV Cache on Apple Silicon

> **🇬🇧 English** | **🇫🇷 [Français](#fr---llm-locaux-avec-rotorquant-kv-cache-sur-apple-silicon)**

A single self-contained script that builds a [llama.cpp](https://github.com/ggml-org/llama.cpp) fork with **RotorQuant / PlanarQuant / IsoQuant** KV cache compression, downloads a GGUF model, and serves it via an OpenAI-compatible API — all optimised for Apple Silicon with Metal acceleration. Default model: **Qwen3.5-9B Q8\_0** (hybrid architecture, up to 128K context). Works with any GGUF model.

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

# 2. Build everything + download Qwen3.5-9B Q8_0 (~10 minutes first run)
./setup-rotorquant.sh setup

# 3. Start serving (default: 32K context, iso3/iso3 cache)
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

| Variable        | Default                          | Description                      |
| --------------- | -------------------------------- | -------------------------------- |
| `LLAMA_PORT`    | `8080`                           | Server port                      |
| `LLAMA_HOST`    | `0.0.0.0`                        | Bind address                     |
| `LLAMA_CTX`     | `32768`                          | Context window length            |
| `LLAMA_CACHE_K` | `iso3`                           | K-cache quantisation type        |
| `LLAMA_CACHE_V` | `iso3`                           | V-cache quantisation type        |
| `LLAMA_NGL`     | `99`                             | GPU layers to offload (99 = all) |
| `MODEL_REPO`    | `bartowski/Qwen_Qwen3.5-9B-GGUF` | HuggingFace repository           |
| `MODEL_FILE`    | `Qwen_Qwen3.5-9B-Q8_0.gguf`      | GGUF filename                    |
| `INSTALL_DIR`   | `~/llama-rotorquant`             | Root directory for all files     |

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
# Default setup + serve (Qwen3.5-9B Q8_0, 32K context, iso3/iso3)
./setup-rotorquant.sh setup
./setup-rotorquant.sh serve

# Maximum context — 128K
LLAMA_CTX=131072 ./setup-rotorquant.sh serve

# Fast throughput — f16 V-cache, 16K context
LLAMA_CACHE_V=f16 LLAMA_CTX=16384 ./setup-rotorquant.sh serve

# Validate quality before committing to a cache type
./setup-rotorquant.sh perplexity

# Change the port
LLAMA_PORT=11434 ./setup-rotorquant.sh serve

# Use a different model (e.g. Codestral 22B for coding)
MODEL_REPO=bartowski/Codestral-22B-v0.1-GGUF \
MODEL_FILE=Codestral-22B-v0.1-Q4_K_M.gguf \
./setup-rotorquant.sh setup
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

Increase batch size to reduce the number of processing rounds. The script defaults to `--batch-size 2048 --ubatch-size 512`. For faster prompt ingestion, run the server binary directly with larger batches:

```bash
~/llama-rotorquant/llama-cpp-turboquant/build/bin/llama-server \
  -m ~/llama-rotorquant/models/Qwen_Qwen3.5-9B-Q8_0.gguf \
  --cache-type-k iso3 --cache-type-v iso3 \
  -c 131072 -ngl 99 --flash-attn on \
  --batch-size 4096 --ubatch-size 1024 \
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

The script itself is provided as-is. Qwen3.5-9B is distributed under the [Apache 2.0 Licence](https://www.apache.org/licenses/LICENSE-2.0). Codestral 22B is distributed under the [Mistral AI Non-Production Licence](https://mistral.ai/licences/MNPL-0.1.md). Check the respective licence terms before using in a production environment.

---

<a id="fr---llm-locaux-avec-rotorquant-kv-cache-sur-apple-silicon"></a>

# LLM locaux avec RotorQuant KV Cache sur Apple Silicon

> **[🇬🇧 English](#local-llms-with-rotorquant-kv-cache-on-apple-silicon)** | **🇫🇷 Français**

Un script autonome qui compile un fork de [llama.cpp](https://github.com/ggml-org/llama.cpp) avec la compression du cache KV par **RotorQuant / PlanarQuant / IsoQuant**, télécharge un modèle GGUF et le sert via une API compatible OpenAI — le tout optimisé pour Apple Silicon avec accélération Metal. Modèle par défaut : **Qwen3.5-9B Q8\_0** (architecture hybride, jusqu'à 128K de contexte). Compatible avec tout modèle GGUF.

## Qu'est-ce que RotorQuant ?

L'inférence LLM classique stocke les vecteurs du cache clé-valeur (KV) en précision FP16. À mesure que la longueur du contexte augmente, ce cache — et non les poids du modèle — devient le goulot d'étranglement mémoire. RotorQuant (ainsi que ses variantes PlanarQuant et IsoQuant) compresse ce cache à 3–4 bits par coordonnée grâce à une décorrélation par rotation et une quantification scalaire optimale de Lloyd-Max, atteignant une **compression de 3,8 à 5,1×** avec une perte de qualité quasi nulle.

Il ne s'agit **pas** de quantification des poids (cela est géré par le format GGUF Q4\_K\_M). RotorQuant opère à l'exécution sur le cache d'attention, en complément de la quantification des poids, afin de maximiser ce qui tient en mémoire unifiée.

| Technique       | Origine                     | Approche                                                                   |
| --------------- | --------------------------- | -------------------------------------------------------------------------- |
| **TurboQuant**  | Google Research (ICLR 2026) | Rotation orthogonale d×d complète + résidu QJL                             |
| **RotorQuant**  | Scrya (communauté)          | Roteurs de Clifford — quantification 10–19× plus rapide                    |
| **PlanarQuant** | ParaMind2025 (communauté)   | Rotations de Givens 2D — variante PyTorch la plus rapide                   |
| **IsoQuant**    | ParaMind2025 (communauté)   | Blocs quaternioniques 4D — meilleur alignement SIMD, recommandé par défaut |

Les quatre produisent des formats de sortie compressés identiques et sont interchangeables en tant que valeurs de `--cache-type-k` dans le fork llama.cpp.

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

# 2. Tout compiler + télécharger Qwen3.5-9B Q8_0 (~10 minutes la première fois)
./setup-rotorquant.sh setup

# 3. Lancer le serveur (par défaut : contexte 32K, cache iso3/iso3)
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

| Variable        | Défaut                           | Description                           |
| --------------- | -------------------------------- | ------------------------------------- |
| `LLAMA_PORT`    | `8080`                           | Port du serveur                       |
| `LLAMA_HOST`    | `0.0.0.0`                        | Adresse d'écoute                      |
| `LLAMA_CTX`     | `32768`                          | Taille de la fenêtre de contexte      |
| `LLAMA_CACHE_K` | `iso3`                           | Type de quantification du cache K     |
| `LLAMA_CACHE_V` | `iso3`                           | Type de quantification du cache V     |
| `LLAMA_NGL`     | `99`                             | Couches GPU à décharger (99 = toutes) |
| `MODEL_REPO`    | `bartowski/Qwen_Qwen3.5-9B-GGUF` | Dépôt HuggingFace                     |
| `MODEL_FILE`    | `Qwen_Qwen3.5-9B-Q8_0.gguf`      | Nom du fichier GGUF                   |
| `INSTALL_DIR`   | `~/llama-rotorquant`             | Répertoire racine                     |

### Types de cache disponibles

| Type      | Bits    | Compression    | Remarques                                                         |
| --------- | ------- | -------------- | ----------------------------------------------------------------- |
| `f16`     | 16 bits | 1× (référence) | Pleine précision, aucune compression                              |
| `q8_0`    | 8 bits  | 2×             | Quantification 8 bits standard                                    |
| `q4_0`    | 4 bits  | 4×             | Quantification 4 bits standard                                    |
| `planar4` | 4 bits  | 3,8×           | PlanarQuant — point de départ recommandé                          |
| `iso4`    | 4 bits  | 3,8×           | IsoQuant — alignement SIMD optimal sur Apple Silicon              |
| `planar3` | 3 bits  | 4,6–5,1×       | Compression plus agressive                                        |
| `iso3`    | 3 bits  | 5,1×           | Meilleure qualité en 3 bits — recommandé pour les longs contextes |
| `turbo3`  | 3 bits  | 4,9×           | Implémentation de référence TurboQuant                            |
| `turbo4`  | 4 bits  | 3,8×           | TurboQuant 4 bits de référence                                    |

## Exemples d'utilisation

```bash
# Setup + servir par défaut (Qwen3.5-9B Q8_0, contexte 32K, iso3/iso3)
./setup-rotorquant.sh setup
./setup-rotorquant.sh serve

# Contexte maximal — 128K
LLAMA_CTX=131072 ./setup-rotorquant.sh serve

# Débit rapide — V-cache en f16, contexte 16K
LLAMA_CACHE_V=f16 LLAMA_CTX=16384 ./setup-rotorquant.sh serve

# Valider la qualité d'un type de cache
./setup-rotorquant.sh perplexity

# Changer le port
LLAMA_PORT=11434 ./setup-rotorquant.sh serve

# Utiliser un modèle différent (p. ex. Codestral 22B pour le code)
MODEL_REPO=bartowski/Codestral-22B-v0.1-GGUF \
MODEL_FILE=Codestral-22B-v0.1-Q4_K_M.gguf \
./setup-rotorquant.sh setup
```

## Benchmarks de perplexité

Mesurés sur **Apple M4 Pro, 24 Go de mémoire unifiée**, avec **Codestral 22B Q4\_K\_M** (12,42 Gio), sur wikitext-2 (20 morceaux, n\_ctx=512).

### Résultats

| Configuration (K / V)     | PPL        | ±     | Δ PPL   | Débit        | Tampon KV |
| ------------------------- | ---------- | ----- | ------- | ------------ | --------- |
| **f16 / f16** (référence) | **7,8600** | 0,277 | —       | 127,74 tok/s | 448 Mio   |
| **planar4 / f16**         | **7,8600** | 0,277 | 0,0000  | 130,20 tok/s | 507 Mio   |
| **iso3 / f16**            | **7,8600** | 0,277 | 0,0000  | 125,44 tok/s | 492 Mio   |
| **iso3 / iso3**           | **7,8717** | 0,273 | +0,0117 | 71,42 tok/s  | 312 Mio   |

### Détail par morceau

Les trois premières configurations (quantification du K-cache uniquement) produisent des **valeurs par morceau identiques** :

```plaintext
[1]  4,8367    [6]  7,1858    [11] 8,4896    [16] 8,3936
[2]  5,5633    [7]  7,4945    [12] 8,4937    [17] 8,3597
[3]  6,3335    [8]  7,5979    [13] 8,6807    [18] 8,1063
[4]  7,2427    [9]  7,7043    [14] 8,7888    [19] 7,7656
[5]  7,2150    [10] 8,2019    [15] 8,5972    [20] 7,8600
```

Avec **iso3 / iso3** (les deux caches quantifiés), les valeurs varient de manière marginale :

```plaintext
[1]  4,8491    [6]  7,2110    [11] 8,5254    [16] 8,4497
[2]  5,6649    [7]  7,5148    [12] 8,5327    [17] 8,3986
[3]  6,3790    [8]  7,6238    [13] 8,7145    [18] 8,1400
[4]  7,2785    [9]  7,7304    [14] 8,8053    [19] 7,7943
[5]  7,2386    [10] 8,2247    [15] 8,6569    [20] 7,8717
```

### Évaluation

**La quantification du K-cache est sans perte.** Les configurations `planar4` et `iso3` pour le K-cache produisent des résultats de perplexité strictement identiques à la référence f16. Cela est dû à la stratégie de **quantification différée** utilisée par le fork llama.cpp : le cache K est alloué en f16 durant le prétraitement (prefill) et ne quantifie les tokens qu'au moment de leur insertion durant le décodage.

**La quantification du V-cache introduit une dégradation négligeable.** La configuration iso3/iso3 n'ajoute que +0,0117 de PPL — bien en deçà de la marge d'erreur de ±0,277 et très inférieure au seuil d'acceptabilité de 0,1. Le compromis se situe au niveau du débit : 71,42 tok/s contre 125–130 tok/s, en raison du noyau Metal FA qui découpe le graphe de calcul en 114 dispatches (contre 2 avec un V-cache en f16) pour gérer la déquantification du V-cache iso3. Il s'agit d'un manque d'optimisation du noyau dans le fork actuel, pas d'une limitation fondamentale.

**La quantification du V-cache est la clé pour débloquer les longs contextes.** Compresser le V-cache de f16 à iso3 réduit sa taille d'environ 5,1×, ce qui rend le contexte de 32K réalisable sur une machine de 24 Go.

### Budget mémoire (M4 Pro, 24 Go)

Mémoire GPU disponible telle que rapportée par Metal : **18 185 Mio**.

#### iso3-K + f16-V (rapide, compression du K uniquement)

| Contexte | Cache KV   | + Modèle   | Total       | Libre         | Statut               |
| -------- | ---------- | ---------- | ----------- | ------------- | -------------------- |
| 8K       | ~1 967 Mio | 12 614 Mio | ~14 821 Mio | **3 364 Mio** | ✅ Confortable        |
| 16K      | ~3 934 Mio | 12 614 Mio | ~16 788 Mio | **1 397 Mio** | ✅ Serré mais correct |
| 20K      | ~4 918 Mio | 12 614 Mio | ~17 772 Mio | **413 Mio**   | ⚠️ Marginal           |
| 32K      | 7 868 Mio  | 12 614 Mio | 20 634 Mio  | -2 449 Mio    | ❌ OOM (confirmé)     |

#### iso3-K + iso3-V (compression maximale, contexte long)

Valeurs mesurées à 32K lors d'une session de service réelle (pas des estimations) :

| Contexte | Cache KV      | + Modèle       | Total          | Libre         | Statut                 |
| -------- | ------------- | -------------- | -------------- | ------------- | ---------------------- |
| 8K       | ~1 075 Mio    | 12 614 Mio     | ~13 929 Mio    | **4 256 Mio** | ✅ Confortable          |
| 16K      | ~2 150 Mio    | 12 614 Mio     | ~15 004 Mio    | **3 181 Mio** | ✅ Confortable          |
| **32K**  | **4 984 Mio** | **12 614 Mio** | **17 730 Mio** | **455 Mio**   | ✅ Confirmé fonctionnel |
| 64K      | ~8 600 Mio    | 12 614 Mio     | ~21 454 Mio    | -3 269 Mio    | ❌ OOM                  |

> **Mesuré à 32K (iso3/iso3) :** Le serveur a initialisé avec succès 4 slots parallèles, complété le préchauffage sans OOM, et traité plusieurs requêtes dont un prompt de ~15K tokens. Le détail du cache KV était K : 3 584 Mio (iso3) + V : 700 Mio (iso3) = 4 984 Mio au total, avec des tampons de calcul de 132 Mio (GPU) + 152 Mio (CPU). Seulement 455 Mio libres sur le GPU — c'est le plafond pratique pour Codestral 22B sur 24 Go.
>
> En comparaison, 32K avec iso3/f16 a provoqué un **OOM sévère** avec 8 erreurs consécutives `kIOGPUCommandBufferCallbackErrorOutOfMemory` durant le préchauffage (le V-cache seul occupait 3 584 Mio en f16 contre 700 Mio en iso3).

### Configurations recommandées

**Pour un usage quotidien réactif (débit élevé, jusqu'à 16K de contexte) :**

```bash
LLAMA_CACHE_K=iso3 LLAMA_CACHE_V=f16 LLAMA_CTX=16384 ./setup-rotorquant.sh serve
```

Aucune perte de qualité, plein débit Metal FA (~125 tok/s en traitement de prompt).

**Pour un contexte maximal (32K, légèrement plus lent) :**

```bash
LLAMA_CACHE_K=iso3 LLAMA_CACHE_V=iso3 LLAMA_CTX=32768 ./setup-rotorquant.sh serve
```

Perte de qualité négligeable (+0,012 PPL), débit réduit (~71 tok/s en traitement de prompt) dû au découpage non optimisé du noyau de déquantification du V-cache. Nécessite `--flash-attn on` (géré par le script). Confirmé fonctionnel en production avec 455 Mio de marge.

> **Astuce :** En cas de pression mémoire occasionnelle due aux tâches macOS en arrière-plan à 32K, réduisez à `LLAMA_CTX=24576` pour plus de confort, ou ajoutez `--parallel 1` à la commande serve pour diminuer la surcharge des slots.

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

Augmentez la taille des lots pour réduire le nombre de passes de traitement. Le script utilise par défaut `--batch-size 2048 --ubatch-size 512`. Pour un traitement plus rapide, lancez le binaire du serveur directement avec des lots plus importants :

```bash
~/llama-rotorquant/llama-cpp-turboquant/build/bin/llama-server \
  -m ~/llama-rotorquant/models/Qwen_Qwen3.5-9B-Q8_0.gguf \
  --cache-type-k iso3 --cache-type-v iso3 \
  -c 131072 -ngl 99 --flash-attn on \
  --batch-size 4096 --ubatch-size 1024 \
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

- **Pas encore dans Ollama.** Le support du cache KV RotorQuant/TurboQuant est une [demande de fonctionnalité ouverte](https://github.com/ollama/ollama/issues/15051) dans Ollama. Ce script contourne Ollama en exécutant directement `llama-server` depuis un fork communautaire.
- **Fork communautaire.** Le fork llama.cpp ([johndpope/llama-cpp-turboquant](https://github.com/johndpope/llama-cpp-turboquant)) n'est pas le dépôt officiel. Il suit de près le dépôt principal mais peut accuser un retard sur le support des nouveaux modèles.
- **La quantification du V-cache nécessite Flash Attention.** Définir `LLAMA_CACHE_V` à autre chose que `f16`, `f32` ou `bf16` exige l'activation de Flash Attention (`--flash-attn on`). Le script gère cela automatiquement pour `serve`, mais soyez vigilant lors d'appels directs aux binaires.
- **Pénalité de débit avec V-cache quantifié.** Lorsque le V-cache est quantifié (p. ex. iso3/iso3), le noyau Metal FA actuel ne peut pas fusionner la déquantification du V-cache dans le calcul d'attention, ce qui entraîne environ 114 découpes de graphe contre 2 avec un V-cache en f16. Cela réduit le débit de traitement des prompts de moitié environ. Cette dégradation est un manque d'optimisation du noyau, pas un problème de qualité.
- **Avertissement Metal JIT.** Sur certaines compilations, le JIT Metal peut basculer silencieusement sur le CPU si des en-têtes personnalisés sont inclus dans le fichier shader Metal. Si l'utilisation GPU semble faible dans le Moniteur d'activité, c'est probablement la cause.

## Références

- [Article TurboQuant](https://arxiv.org/abs/2504.19874) — Zandieh et al., ICLR 2026
- [RotorQuant](https://github.com/scrya-com/rotorquant) — variante algèbre de Clifford
- [Discussion TurboQuant llama.cpp](https://github.com/ggml-org/llama.cpp/discussions/20969)
- [TheTom/turboquant\_plus](https://github.com/TheTom/turboquant_plus) — fork avec accélération Metal
- [Demande de fonctionnalité Ollama #15051](https://github.com/ollama/ollama/issues/15051)

## Licence

Le script est fourni tel quel. Qwen3.5-9B est distribué sous la [Licence Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Codestral 22B est distribué sous la [Licence Non-Production de Mistral AI](https://mistral.ai/licences/MNPL-0.1.md). Vérifiez les termes des licences respectives avant toute utilisation en environnement de production.
