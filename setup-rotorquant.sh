#!/usr/bin/env bash
# ==============================================================================
# setup-rotorquant.sh
#
# Builds turboquant_plus (TurboQuant + Sparse V + layer-adaptive) for Apple
# Silicon, downloads a GGUF model, and serves it with an OpenAI-compatible API.
# Default model: Qwen3.5-9B Q8_0 (hybrid architecture, up to 128K context).
#
# Optimisations over vanilla TurboQuant:
#   - Sparse V dequant: skips negligible attention weights (+22% decode speed)
#   - Asymmetric K/V: q8_0 K-cache + turbo4 V-cache (avoids pre-M5 decode penalty)
#   - Layer-adaptive mode: protects quality-sensitive layers at q8_0
#   - 4-mag LUT: auto-detected on M1–M4 (+38-45% decode at long context)
#
# Usage:
#   chmod +x setup-rotorquant.sh
#   ./setup-rotorquant.sh [setup|serve|perplexity|clean]
#
# Commands:
#   setup       — Install deps, clone, build, download model (default)
#   serve       — Start llama-server with TurboQuant+ KV cache
#   perplexity  — Run perplexity benchmark to validate quality
#   clean       — Remove build artefacts and cloned repo
#
# Environment variables (override defaults):
#   LLAMA_PORT          — Server port               (default: 8080)
#   LLAMA_HOST          — Server bind address        (default: 0.0.0.0)
#   LLAMA_CTX           — Context length             (default: 32768)
#   LLAMA_CACHE_K       — K-cache type               (default: q8_0)
#   LLAMA_CACHE_V       — V-cache type               (default: turbo4)
#   LLAMA_BATCH         — Batch size for prefill      (default: 4096)
#   LLAMA_UBATCH        — Micro-batch size            (default: 1024)
#   LLAMA_NGL           — GPU layers to offload      (default: 99)
#   MODEL_REPO          — HuggingFace repo           (default: bartowski/Qwen_Qwen3.5-9B-GGUF)
#   MODEL_FILE          — GGUF filename              (default: Qwen_Qwen3.5-9B-Q8_0.gguf)
#   INSTALL_DIR         — Working directory           (default: ~/llama-rotorquant)
#
# Requirements: macOS on Apple Silicon (M1/M2/M3/M4), Xcode CLI tools, cmake,
#               git, Python 3 (for hf CLI and perplexity dataset).
#
# Tested on: macOS 15 (Sequoia), M4 Pro 24 GB.
# ==============================================================================
set -euo pipefail

# -------------------------------------------------------------- Configuration
INSTALL_DIR="${INSTALL_DIR:-$HOME/llama-rotorquant}"
REPO_DIR="${INSTALL_DIR}/llama-cpp-turboquant"
MODELS_DIR="${INSTALL_DIR}/models"
VENV_DIR="${INSTALL_DIR}/.venv"
BUILD_DIR="${REPO_DIR}/build"

LLAMA_PORT="${LLAMA_PORT:-8080}"
LLAMA_HOST="${LLAMA_HOST:-0.0.0.0}"
LLAMA_CTX="${LLAMA_CTX:-32768}"
LLAMA_CACHE_K="${LLAMA_CACHE_K:-q8_0}"
LLAMA_CACHE_V="${LLAMA_CACHE_V:-turbo4}"
LLAMA_BATCH="${LLAMA_BATCH:-4096}"
LLAMA_UBATCH="${LLAMA_UBATCH:-1024}"
LLAMA_NGL="${LLAMA_NGL:-99}"

MODEL_REPO="${MODEL_REPO:-bartowski/Qwen_Qwen3.5-9B-GGUF}"
MODEL_FILE="${MODEL_FILE:-Qwen_Qwen3.5-9B-Q8_0.gguf}"

GIT_REMOTE="https://github.com/TheTom/llama-cpp-turboquant.git"
GIT_BRANCH="feature/turboquant-kv-cache"

# Valid cache types for reference
VALID_CACHE_TYPES="f16 bf16 q8_0 q4_0 q4_1 turbo2 turbo3 turbo4 planar3 planar4 iso3 iso4"

# --------------------------------------------------------------- Colours/Logs
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

log()   { printf "${GREEN}[✓]${NC} %s\n" "$*"; }
warn()  { printf "${YELLOW}[!]${NC} %s\n" "$*"; }
err()   { printf "${RED}[✗]${NC} %s\n" "$*" >&2; }
info()  { printf "${CYAN}[i]${NC} %s\n" "$*"; }

# -------------------------------------------------------- Python Venv Helper
# huggingface_hub v1.0+ ships the CLI as 'hf' (not 'huggingface-cli')
HF_CLI="${VENV_DIR}/bin/hf"

ensure_venv() {
  if [[ ! -d "${VENV_DIR}" ]]; then
    log "Creating Python venv at ${VENV_DIR}..."
    python3 -m venv "${VENV_DIR}"
  fi
  # Install/upgrade deps inside the venv
  if [[ ! -x "${HF_CLI}" ]]; then
    log "Installing huggingface-hub into venv..."
    "${VENV_DIR}/bin/pip" install --upgrade pip >/dev/null 2>&1
    "${VENV_DIR}/bin/pip" install huggingface-hub
  fi
}

# --------------------------------------------------------- Preflight Checks
preflight() {
  info "Running preflight checks..."

  # Must be macOS on ARM
  if [[ "$(uname -s)" != "Darwin" ]]; then
    err "This script targets macOS on Apple Silicon."
    exit 1
  fi
  if [[ "$(uname -m)" != "arm64" ]]; then
    err "Apple Silicon (arm64) required. Detected: $(uname -m)"
    exit 1
  fi

  # Check available memory
  local total_mem_gb
  total_mem_gb=$(sysctl -n hw.memsize | awk '{printf "%.0f", $0/1073741824}')
  if (( total_mem_gb < 16 )); then
    err "At least 16 GB unified memory recommended. Detected: ${total_mem_gb} GB."
    exit 1
  fi
  log "Unified memory: ${total_mem_gb} GB"

  # Check available disk space (need ~15 GB for model + build)
  local avail_gb
  avail_gb=$(df -g "$HOME" | awk 'NR==2 {print $4}')
  if (( avail_gb < 20 )); then
    warn "Only ${avail_gb} GB free disk space. Need ~20 GB (model: ~13 GB + build: ~2 GB)."
  fi
  log "Disk available: ${avail_gb} GB"

  # Xcode CLI tools
  if ! xcode-select -p &>/dev/null; then
    warn "Xcode Command Line Tools not found. Installing..."
    xcode-select --install
    err "Re-run this script after Xcode CLI tools installation completes."
    exit 1
  fi
  log "Xcode CLI tools: installed"

  # cmake
  if ! command -v cmake &>/dev/null; then
    warn "cmake not found. Attempting install via Homebrew..."
    if command -v brew &>/dev/null; then
      brew install cmake
    else
      err "cmake not found and Homebrew not available. Install cmake manually."
      exit 1
    fi
  fi
  log "cmake: $(cmake --version | head -1)"

  # git
  if ! command -v git &>/dev/null; then
    err "git not found. Install via Xcode CLI tools or Homebrew."
    exit 1
  fi
  log "git: $(git --version)"

  # Python 3
  if ! command -v python3 &>/dev/null; then
    err "python3 not found. Install via Homebrew: brew install python"
    exit 1
  fi
  log "python3: $(python3 --version)"
}

# ------------------------------------------------------------ Install / Build
do_setup() {
  preflight

  mkdir -p "${INSTALL_DIR}" "${MODELS_DIR}"

  # ---- Clone / update repo
  if [[ -d "${REPO_DIR}/.git" ]]; then
    log "Repository exists. Pulling latest changes..."
    cd "${REPO_DIR}"
    git fetch origin
    git checkout "${GIT_BRANCH}"
    git pull origin "${GIT_BRANCH}"
  else
    log "Cloning llama-cpp-turboquant (branch: ${GIT_BRANCH})..."
    git clone --branch "${GIT_BRANCH}" --single-branch \
      "${GIT_REMOTE}" "${REPO_DIR}"
    cd "${REPO_DIR}"
  fi

  # ---- Build with Metal
  log "Configuring build with Metal acceleration..."
  cmake -B "${BUILD_DIR}" \
    -DGGML_METAL=ON \
    -DGGML_METAL_EMBED_LIBRARY=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_ARCHITECTURES=arm64

  local ncpu
  ncpu=$(sysctl -n hw.ncpu)
  log "Building with ${ncpu} threads..."
  cmake --build "${BUILD_DIR}" -j "${ncpu}"

  # Verify binaries
  local server_bin="${BUILD_DIR}/bin/llama-server"
  local ppl_bin="${BUILD_DIR}/bin/llama-perplexity"

  if [[ ! -x "${server_bin}" ]]; then
    err "Build failed: llama-server binary not found at ${server_bin}"
    exit 1
  fi
  log "Build complete: ${server_bin}"

  # ---- Download model
  local model_path="${MODELS_DIR}/${MODEL_FILE}"
  if [[ -f "${model_path}" ]]; then
    log "Model already downloaded: ${model_path}"
  else
    log "Downloading ${MODEL_FILE} from ${MODEL_REPO}..."
    info "This is ~13 GB — grab a coffee."

    # Ensure venv with hf CLI
    ensure_venv

    "${HF_CLI}" download \
      "${MODEL_REPO}" \
      "${MODEL_FILE}" \
      --local-dir "${MODELS_DIR}"

    if [[ ! -f "${model_path}" ]]; then
      err "Download failed: ${model_path} not found."
      exit 1
    fi
    log "Model downloaded: ${model_path}"
  fi

  # ---- Print summary
  echo ""
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  log "Setup complete!"
  echo ""
  info "  Server binary : ${server_bin}"
  info "  Model         : ${model_path}"
  info "  Cache K-type  : ${LLAMA_CACHE_K}"
  info "  Cache V-type  : ${LLAMA_CACHE_V}"
  info "  Context       : ${LLAMA_CTX}"
  echo ""
  info "  Start serving with:"
  info "    $0 serve"
  echo ""
  info "  Or with different cache types:"
  info "    LLAMA_CACHE_K=turbo3 LLAMA_CACHE_V=turbo3 LLAMA_CTX=131072 $0 serve"
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
}

# ------------------------------------------------------------- Serve
do_serve() {
  local server_bin="${BUILD_DIR}/bin/llama-server"
  local model_path="${MODELS_DIR}/${MODEL_FILE}"

  if [[ ! -x "${server_bin}" ]]; then
    err "Server binary not found. Run '$0 setup' first."
    exit 1
  fi
  if [[ ! -f "${model_path}" ]]; then
    err "Model not found at ${model_path}. Run '$0 setup' first."
    exit 1
  fi

  # Validate cache type
  if [[ ! " ${VALID_CACHE_TYPES} " =~ " ${LLAMA_CACHE_K} " ]]; then
    err "Invalid LLAMA_CACHE_K: ${LLAMA_CACHE_K}"
    info "Valid types: ${VALID_CACHE_TYPES}"
    exit 1
  fi

  echo ""
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  info "Starting with TurboQuant+ KV cache (Sparse V + layer-adaptive)"
  echo ""
  info "  Model    : ${MODEL_FILE}"
  info "  K-cache  : ${LLAMA_CACHE_K}"
  info "  V-cache  : ${LLAMA_CACHE_V}"
  info "  Context  : ${LLAMA_CTX}"
  info "  Batch    : ${LLAMA_BATCH} / ${LLAMA_UBATCH}"
  info "  Endpoint : http://${LLAMA_HOST}:${LLAMA_PORT}/v1/chat/completions"
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  echo ""

  # Layer-adaptive mode: protects quality-sensitive layers at q8_0
  # Auto-enabled in turboquant_plus; set explicitly for clarity
  export TURBO_LAYER_ADAPTIVE="${TURBO_LAYER_ADAPTIVE:-7}"

  exec "${server_bin}" \
    -m "${model_path}" \
    --cache-type-k "${LLAMA_CACHE_K}" \
    --cache-type-v "${LLAMA_CACHE_V}" \
    -c "${LLAMA_CTX}" \
    -ngl "${LLAMA_NGL}" \
    --flash-attn on \
    --batch-size "${LLAMA_BATCH}" \
    --ubatch-size "${LLAMA_UBATCH}" \
    --host "${LLAMA_HOST}" \
    --port "${LLAMA_PORT}" \
    --jinja
}

# ---------------------------------------------------------- Perplexity Bench
do_perplexity() {
  local ppl_bin="${BUILD_DIR}/bin/llama-perplexity"
  local model_path="${MODELS_DIR}/${MODEL_FILE}"
  local wiki_file="/tmp/wiki-test.txt"

  if [[ ! -x "${ppl_bin}" ]]; then
    err "llama-perplexity binary not found. Run '$0 setup' first."
    exit 1
  fi
  if [[ ! -f "${model_path}" ]]; then
    err "Model not found. Run '$0 setup' first."
    exit 1
  fi

  # Download wikitext-2 test set if not cached
  if [[ ! -f "${wiki_file}" ]]; then
    log "Downloading wikitext-2 test set..."
    ensure_venv
    # Install datasets into the venv if missing
    if ! "${VENV_DIR}/bin/python3" -c "import datasets" 2>/dev/null; then
      "${VENV_DIR}/bin/pip" install datasets
    fi
    "${VENV_DIR}/bin/python3" -c "
from datasets import load_dataset
ds = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
with open('${wiki_file}', 'w') as f:
    f.write('\n'.join(ds['text']))
print('Dataset saved to ${wiki_file}')
"
  fi

  echo ""
  info "Running perplexity benchmark..."
  info "  K-cache: ${LLAMA_CACHE_K} | V-cache: ${LLAMA_CACHE_V}"
  info "  A PPL increase < 0.1 vs FP16 baseline is acceptable."
  echo ""

  export TURBO_LAYER_ADAPTIVE="${TURBO_LAYER_ADAPTIVE:-7}"

  "${ppl_bin}" \
    -m "${model_path}" \
    -f "${wiki_file}" \
    -ngl "${LLAMA_NGL}" \
    -c 512 \
    --chunks 20 \
    --flash-attn on \
    --batch-size "${LLAMA_BATCH}" \
    --ubatch-size "${LLAMA_UBATCH}" \
    --cache-type-k "${LLAMA_CACHE_K}" \
    --cache-type-v "${LLAMA_CACHE_V}"
}

# ------------------------------------------------------------------- Clean
do_clean() {
  warn "This will remove the build directory, cloned repository, and Python venv."
  warn "Model files in ${MODELS_DIR} will be preserved."
  read -rp "Continue? [y/N] " confirm
  if [[ "${confirm}" =~ ^[Yy]$ ]]; then
    rm -rf "${REPO_DIR}" "${VENV_DIR}"
    log "Cleaned: ${REPO_DIR} and ${VENV_DIR}"
  else
    info "Cancelled."
  fi
}

# ------------------------------------------------------------------- Help
do_help() {
  cat <<'EOF'

Usage: ./setup-rotorquant.sh [command]

Commands:
  setup        Install dependencies, build turboquant_plus, download model
  serve        Start the OpenAI-compatible server
  perplexity   Run perplexity benchmark to validate quality
  clean        Remove build artefacts (preserves model files)
  help         Show this message

Environment Variables:
  LLAMA_PORT=8080           Server port
  LLAMA_HOST=0.0.0.0        Bind address
  LLAMA_CTX=32768           Context window size
  LLAMA_CACHE_K=q8_0        K-cache type (q8_0 recommended for pre-M5)
  LLAMA_CACHE_V=turbo4      V-cache type (turbo4 for asymmetric compression)
  LLAMA_BATCH=4096          Batch size for prompt processing
  LLAMA_UBATCH=1024         Micro-batch size
  LLAMA_NGL=99              GPU layers to offload (99 = all)
  MODEL_REPO=...            HuggingFace repo for the GGUF
  MODEL_FILE=...            GGUF filename
  INSTALL_DIR=~/llama-rotorquant  Root directory for everything

  TURBO_LAYER_ADAPTIVE=7    Layer-adaptive mode (protects last 8 layers at q8_0)

Optimisations (auto-enabled):
  - Sparse V dequant: skips negligible attention weights (+22% decode speed)
  - 4-mag LUT: auto-detected on M1-M4 (+38-45% decode at long context)
  - Layer-adaptive: boundary layers protected at q8_0 for quality
  - Asymmetric K/V: avoids turbo3 decode penalty on pre-M5 hardware

Examples:
  # Default setup + serve (Qwen3.5-9B, q8_0-K + turbo4-V, 32K context)
  ./setup-rotorquant.sh setup
  ./setup-rotorquant.sh serve

  # Maximum context — 128K
  LLAMA_CTX=131072 ./setup-rotorquant.sh serve

  # Maximum compression — turbo3 V-cache (slower decode on pre-M5)
  LLAMA_CACHE_V=turbo3 ./setup-rotorquant.sh serve

  # Symmetric turbo for maximum compression + memory savings
  LLAMA_CACHE_K=turbo3 LLAMA_CACHE_V=turbo3 ./setup-rotorquant.sh serve

  # Validate quality
  ./setup-rotorquant.sh perplexity

  # Change the port
  LLAMA_PORT=11434 ./setup-rotorquant.sh serve

  # Use a different model
  MODEL_REPO=bartowski/Codestral-22B-v0.1-GGUF \
  MODEL_FILE=Codestral-22B-v0.1-Q4_K_M.gguf \
  ./setup-rotorquant.sh setup

EOF
}

# -------------------------------------------------------------------- Main
main() {
  local cmd="${1:-setup}"

  case "${cmd}" in
    setup)      do_setup ;;
    serve)      do_serve ;;
    perplexity) do_perplexity ;;
    clean)      do_clean ;;
    help|-h|--help) do_help ;;
    *)
      err "Unknown command: ${cmd}"
      do_help
      exit 1
      ;;
  esac
}

main "$@"