> ✅ **Status: Done — archived on 2026-08-27.** Prebuilt wheels remain downloadable from Releases and are pinned to the torch/CUDA versions listed below. No new builds will be published.

# Flash Attention for RTX 5090 / Blackwell (sm_120)

Pre-built wheels and build scripts for [Flash Attention 2](https://github.com/Dao-AILab/flash-attention) on **NVIDIA RTX 50-series GPUs** (Blackwell / sm_120).

`pip install flash-attn` does **not** ship sm_120 binaries. If you have an RTX 5090, 5080, or 5070 Ti — you get `CUDA error: no kernel image is available for execution on the device`. This repo fixes that.

## Quick Install

Download the wheel for your Python version from [Releases](../../releases), then:

```bash
pip install flash_attn-2.8.3+cu128sm120-cp310-cp310-linux_x86_64.whl
```

Or install directly from the release URL:

```bash
# Python 3.10 + CUDA 12.8
pip install https://github.com/HenryZ838978/flash-attn-blackwell/releases/download/v2.8.3-sm120/flash_attn-2.8.3+cu128sm120-cp310-cp310-linux_x86_64.whl
```

## Available Wheels

| Python | CUDA | PyTorch | Platform | File |
|--------|------|---------|----------|------|
| 3.10 | 12.8 | 2.9.x | Linux x86_64 | `flash_attn-2.8.3+cu128sm120-cp310-cp310-linux_x86_64.whl` |

> More Python versions (3.11, 3.12) coming soon. You can also build your own — see below.

## Supported GPUs

All NVIDIA Blackwell consumer GPUs (SM 12.0 / sm_120):

- **RTX 5090** (32 GB)
- **RTX 5080** (16 GB)
- **RTX 5070 Ti** (16 GB)
- **RTX 5070** (12 GB)
- DGX Spark / GB10

## What Works

| Feature | Status |
|---------|--------|
| FP16 forward + backward | ✅ |
| BF16 forward + backward | ✅ |
| Causal attention | ✅ |
| Non-causal attention | ✅ |
| GQA (Grouped Query Attention) | ✅ |
| MQA (Multi-Query Attention) | ✅ |
| Variable-length sequences (`flash_attn_varlen_func`) | ✅ |
| Head dimensions: 64, 96, 128 | ✅ |
| KV cache decode (`flash_attn_with_kvcache`) | ✅ |

## Verification

```python
import torch
from flash_attn import flash_attn_func

print(f"flash_attn version: {flash_attn.__version__}")
print(f"GPU: {torch.cuda.get_device_name(0)}")

# Quick smoke test
q = torch.randn(2, 256, 8, 64, device="cuda", dtype=torch.float16)
k = torch.randn(2, 256, 8, 64, device="cuda", dtype=torch.float16)
v = torch.randn(2, 256, 8, 64, device="cuda", dtype=torch.float16)
out = flash_attn_func(q, k, v, causal=True)
print(f"Output shape: {out.shape}")  # [2, 256, 8, 64]
print("Flash Attention is working on your Blackwell GPU!")
```

## Build From Source

If you need a different Python version or CUDA toolkit version, use the provided build script:

```bash
git clone https://github.com/HenryZ838978/flash-attn-blackwell.git
cd flash-attn-blackwell
chmod +x build.sh
./build.sh
```

### Build Prerequisites

- NVIDIA Blackwell GPU (sm_120)
- CUDA toolkit **>= 12.8** (12.4 and earlier do NOT support sm_120)
- PyTorch >= 2.4 with matching CUDA version
- ~16 GB RAM for compilation

### Key Environment Variables

These are the critical variables that make the build work. **This is the part most people get wrong:**

```bash
# MUST point to a CUDA >= 12.8 toolkit (system nvcc is often too old)
export CUDA_HOME=/path/to/cuda-12.8

# Force source build (pip defaults to downloading pre-built wheels without sm_120)
export FLASH_ATTENTION_FORCE_BUILD=TRUE

# ONLY build for sm_120 — saves 75% compile time and avoids OOM kills
# Default is "80;90;100;110;120" which compiles 5 architectures
export FLASH_ATTN_CUDA_ARCHS="120"

# Parallel compile jobs (adjust to your RAM — each job uses ~2-4 GB)
export MAX_JOBS=8
```

> **Common mistake**: setting `TORCH_CUDA_ARCH_LIST` instead of `FLASH_ATTN_CUDA_ARCHS`. Flash Attention has its own arch variable and ignores PyTorch's.

## Why Is This Needed?

1. The official `flash-attn` PyPI wheels are compiled for sm_80 and sm_90 only
2. [PR #2268](https://github.com/Dao-AILab/flash-attention/pull/2268) adds proper SM120 CuTe DSL support but is not merged yet
3. The existing source code (`setup.py`) already contains sm_120 gencode support — it just needs the right nvcc version
4. System CUDA toolkit (often 12.4) doesn't know about sm_120 — you need >= 12.8

## Troubleshooting

### `nvcc fatal: Unsupported gpu architecture 'compute_120'`

Your nvcc is too old. You need CUDA toolkit >= 12.8. Check with:

```bash
nvcc --version              # System nvcc
nvcc --list-gpu-arch | grep 120   # Should show compute_120
```

If your system nvcc is old but you have conda, the conda-installed CUDA toolkit works:

```bash
conda install -c nvidia cuda-toolkit=12.8
export CUDA_HOME=$CONDA_PREFIX
```

### Build killed by OOM

Default config compiles for 5 GPU architectures simultaneously. Set:

```bash
export FLASH_ATTN_CUDA_ARCHS="120"
export MAX_JOBS=4   # or lower
```

### `CUDA error: no kernel image is available`

The installed flash-attn doesn't have sm_120 kernels. Reinstall using the wheel from this repo.

## Tested Environment

| Component | Version |
|-----------|---------|
| GPU | NVIDIA GeForce RTX 5090 (32 GB) |
| Driver | 580.76.05 |
| CUDA toolkit (for build) | 12.8 (V12.8.93) |
| PyTorch | 2.9.1+cu128 |
| Python | 3.10.19 |
| OS | Ubuntu 22.04.4 LTS |
| flash-attn | 2.8.3 |

## References

- [flash-attention](https://github.com/Dao-AILab/flash-attention) — Original repo by Tri Dao
- [PR #2268](https://github.com/Dao-AILab/flash-attention/pull/2268) — SM120 CuTe DSL support (pending)
- [NVIDIA/cutlass#3030](https://github.com/NVIDIA/cutlass/pull/3030) — SM120 TMA support in CUTLASS

## License

The pre-built wheels contain code from [flash-attention](https://github.com/Dao-AILab/flash-attention) (BSD-3-Clause). Build scripts and documentation in this repo are MIT licensed.
