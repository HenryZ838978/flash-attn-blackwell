FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel

LABEL maintainer="HenryZ <github.com/HenryZ838978>"
LABEL description="PyTorch + Flash Attention 2.8.3 with Blackwell sm_120 support (RTX 5090/5080/5070Ti)"
LABEL flash_attn.version="2.8.3"
LABEL flash_attn.cuda_arch="sm_120"

ARG WHL_URL=https://github.com/HenryZ838978/flash-attn-blackwell/releases/download/v2.8.3-sm120/flash_attn-2.8.3+cu128sm120-cp310-cp310-linux_x86_64.whl

RUN pip install --no-cache-dir ${WHL_URL} && \
    python -c "import flash_attn; print(f'flash_attn {flash_attn.__version__} installed')"

COPY test_flash_attn.py /opt/test_flash_attn.py

CMD ["python", "-c", "import torch, flash_attn; print(f'PyTorch {torch.__version__} | flash_attn {flash_attn.__version__} | CUDA {torch.version.cuda}')"]
