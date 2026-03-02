#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# Flash Attention build script for NVIDIA Blackwell GPUs (sm_120)
# Tested on: RTX 5090, Ubuntu 22.04, CUDA 12.8, PyTorch 2.9.x
# ============================================================================

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

info()  { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*" >&2; }

# --- Detect CUDA_HOME ---
if [ -z "${CUDA_HOME:-}" ]; then
    if [ -n "${CONDA_PREFIX:-}" ] && [ -f "$CONDA_PREFIX/bin/nvcc" ]; then
        export CUDA_HOME="$CONDA_PREFIX"
        info "Using conda CUDA: $CUDA_HOME"
    elif [ -f /usr/local/cuda/bin/nvcc ]; then
        export CUDA_HOME=/usr/local/cuda
        info "Using system CUDA: $CUDA_HOME"
    else
        error "Cannot find CUDA. Set CUDA_HOME manually."
        exit 1
    fi
fi

# --- Check nvcc version ---
NVCC="$CUDA_HOME/bin/nvcc"
if [ ! -f "$NVCC" ]; then
    error "nvcc not found at $NVCC"
    exit 1
fi

NVCC_VERSION=$("$NVCC" --version | grep -oP 'release \K[0-9]+\.[0-9]+')
NVCC_MAJOR=$(echo "$NVCC_VERSION" | cut -d. -f1)
NVCC_MINOR=$(echo "$NVCC_VERSION" | cut -d. -f2)

info "nvcc version: $NVCC_VERSION"

if [ "$NVCC_MAJOR" -lt 12 ] || { [ "$NVCC_MAJOR" -eq 12 ] && [ "$NVCC_MINOR" -lt 8 ]; }; then
    error "CUDA >= 12.8 required for sm_120 (found $NVCC_VERSION)"
    error "Install via conda: conda install -c nvidia cuda-toolkit=12.8"
    exit 1
fi

# --- Check GPU ---
if command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    info "GPU: $GPU_NAME"
else
    warn "nvidia-smi not found, skipping GPU check"
fi

# --- Check PyTorch ---
PYTHON="${PYTHON:-python3}"
TORCH_CUDA=$("$PYTHON" -c "import torch; print(torch.version.cuda)" 2>/dev/null || echo "NOT_FOUND")
if [ "$TORCH_CUDA" = "NOT_FOUND" ]; then
    error "PyTorch not found. Install first: pip install torch"
    exit 1
fi
info "PyTorch CUDA: $TORCH_CUDA"

# --- Build config ---
export FLASH_ATTENTION_FORCE_BUILD=TRUE
export FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-120}"
export MAX_JOBS="${MAX_JOBS:-$(( $(nproc) > 8 ? 8 : $(nproc) ))}"

info "Build config:"
info "  CUDA_HOME=$CUDA_HOME"
info "  FLASH_ATTN_CUDA_ARCHS=$FLASH_ATTN_CUDA_ARCHS"
info "  MAX_JOBS=$MAX_JOBS"

# --- Clone and build ---
WORK_DIR=$(mktemp -d)
trap "rm -rf $WORK_DIR" EXIT

info "Cloning flash-attention..."
git clone --depth 1 https://github.com/Dao-AILab/flash-attention.git "$WORK_DIR/flash-attention"

info "Building wheel (this takes 15-30 minutes)..."
cd "$WORK_DIR/flash-attention"
"$PYTHON" -m pip wheel . --no-build-isolation --wheel-dir="$WORK_DIR/dist"

# --- Collect wheel ---
WHL=$(ls "$WORK_DIR/dist"/flash_attn-*.whl 2>/dev/null | head -1)
if [ -z "$WHL" ]; then
    error "Build failed — no .whl found"
    exit 1
fi

DEST="${1:-.}"
cp "$WHL" "$DEST/"
FINAL="$DEST/$(basename "$WHL")"

info "Build successful!"
info "Wheel: $FINAL"
info "Size: $(du -h "$FINAL" | cut -f1)"
echo ""
info "Install with: pip install $FINAL"
