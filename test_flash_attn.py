"""
Verification script for Flash Attention on Blackwell GPUs (sm_120).
Run: python test_flash_attn.py
"""

import sys
import time

import torch

PASS = 0
FAIL = 0


def check(name: str, fn):
    global PASS, FAIL
    try:
        fn()
        print(f"  [PASS] {name}")
        PASS += 1
    except Exception as e:
        print(f"  [FAIL] {name}: {e}")
        FAIL += 1


def test_basic_fp16():
    from flash_attn import flash_attn_func

    q = torch.randn(2, 256, 8, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(2, 256, 8, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(2, 256, 8, 64, device="cuda", dtype=torch.float16)
    out = flash_attn_func(q, k, v, causal=False)
    assert out.shape == (2, 256, 8, 64)


def test_causal_fp16():
    from flash_attn import flash_attn_func

    q = torch.randn(2, 512, 8, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(2, 512, 8, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(2, 512, 8, 64, device="cuda", dtype=torch.float16)
    out = flash_attn_func(q, k, v, causal=True)
    assert out.shape == (2, 512, 8, 64)


def test_bf16():
    from flash_attn import flash_attn_func

    q = torch.randn(2, 256, 8, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 256, 8, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 256, 8, 64, device="cuda", dtype=torch.bfloat16)
    out = flash_attn_func(q, k, v, causal=True)
    assert out.shape == (2, 256, 8, 64)


def test_gqa():
    from flash_attn import flash_attn_func

    q = torch.randn(2, 256, 16, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(2, 256, 2, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(2, 256, 2, 64, device="cuda", dtype=torch.float16)
    out = flash_attn_func(q, k, v, causal=True)
    assert out.shape == (2, 256, 16, 64)


def test_mqa():
    from flash_attn import flash_attn_func

    q = torch.randn(2, 256, 8, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(2, 256, 1, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(2, 256, 1, 64, device="cuda", dtype=torch.float16)
    out = flash_attn_func(q, k, v, causal=True)
    assert out.shape == (2, 256, 8, 64)


def test_hdim128():
    from flash_attn import flash_attn_func

    q = torch.randn(2, 256, 8, 128, device="cuda", dtype=torch.float16)
    k = torch.randn(2, 256, 8, 128, device="cuda", dtype=torch.float16)
    v = torch.randn(2, 256, 8, 128, device="cuda", dtype=torch.float16)
    out = flash_attn_func(q, k, v, causal=True)
    assert out.shape == (2, 256, 8, 128)


def test_hdim96():
    from flash_attn import flash_attn_func

    q = torch.randn(2, 256, 8, 96, device="cuda", dtype=torch.float16)
    k = torch.randn(2, 256, 8, 96, device="cuda", dtype=torch.float16)
    v = torch.randn(2, 256, 8, 96, device="cuda", dtype=torch.float16)
    out = flash_attn_func(q, k, v, causal=True)
    assert out.shape == (2, 256, 8, 96)


def test_varlen():
    from flash_attn import flash_attn_varlen_func

    total_tokens = 384
    q = torch.randn(total_tokens, 16, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(total_tokens, 2, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(total_tokens, 2, 64, device="cuda", dtype=torch.float16)
    cu = torch.tensor([0, 128, 384], device="cuda", dtype=torch.int32)
    out = flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=cu, cu_seqlens_k=cu,
        max_seqlen_q=256, max_seqlen_k=256,
        causal=True,
    )
    assert out.shape == (total_tokens, 16, 64)


def test_kvcache():
    from flash_attn import flash_attn_with_kvcache

    batch, seqlen, nheads, headdim = 2, 1, 8, 64
    cache_len = 512
    q = torch.randn(batch, seqlen, nheads, headdim, device="cuda", dtype=torch.float16)
    k_cache = torch.randn(batch, cache_len, nheads, headdim, device="cuda", dtype=torch.float16)
    v_cache = torch.randn(batch, cache_len, nheads, headdim, device="cuda", dtype=torch.float16)
    lengths = torch.tensor([256, 300], device="cuda", dtype=torch.int32)
    out = flash_attn_with_kvcache(q, k_cache, v_cache, cache_seqlens=lengths)
    assert out.shape == (batch, seqlen, nheads, headdim)


def bench():
    from flash_attn import flash_attn_func

    configs = [
        (1, 2048, 16, 64, False, "B=1 S=2048 H=16 D=64  non-causal"),
        (1, 2048, 16, 64, True, "B=1 S=2048 H=16 D=64  causal"),
        (1, 2048, 16, 128, False, "B=1 S=2048 H=16 D=128 non-causal"),
        (1, 2048, 16, 128, True, "B=1 S=2048 H=16 D=128 causal"),
        (1, 4096, 16, 64, False, "B=1 S=4096 H=16 D=64  non-causal"),
        (1, 4096, 16, 128, True, "B=1 S=4096 H=16 D=128 causal"),
    ]

    print("\n  Benchmark (20 warmup + 100 iters):")
    print(f"  {'Config':<40} {'Time (ms)':>10} {'TFLOPS':>8}")
    print(f"  {'-'*40} {'-'*10} {'-'*8}")

    for b, s, h, d, causal, name in configs:
        q = torch.randn(b, s, h, d, device="cuda", dtype=torch.float16)
        k = torch.randn(b, s, h, d, device="cuda", dtype=torch.float16)
        v = torch.randn(b, s, h, d, device="cuda", dtype=torch.float16)

        for _ in range(20):
            flash_attn_func(q, k, v, causal=causal)
        torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(100):
            flash_attn_func(q, k, v, causal=causal)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / 100 * 1000

        flops_factor = 1.0 if not causal else 0.5
        flops = 4 * b * h * s * s * d * flops_factor
        tflops = flops / (elapsed / 1000) / 1e12

        print(f"  {name:<40} {elapsed:>9.3f}  {tflops:>7.2f}")


def main():
    global PASS, FAIL

    print(f"\n{'='*60}")
    print(f"Flash Attention Blackwell (sm_120) Verification")
    print(f"{'='*60}")

    import flash_attn
    gpu = torch.cuda.get_device_name(0)
    sm = torch.cuda.get_device_capability(0)
    print(f"  flash_attn : {flash_attn.__version__}")
    print(f"  PyTorch    : {torch.__version__}")
    print(f"  GPU        : {gpu}")
    print(f"  SM         : {sm[0]}.{sm[1]}")
    print()

    if sm[0] < 12:
        print(f"  WARNING: This GPU is sm_{sm[0]}{sm[1]}, not Blackwell.")
        print(f"  Tests may still pass but this repo targets sm_120.\n")

    print("  Correctness tests:")
    check("FP16 non-causal", test_basic_fp16)
    check("FP16 causal", test_causal_fp16)
    check("BF16 causal", test_bf16)
    check("GQA (16 heads, 2 KV heads)", test_gqa)
    check("MQA (8 heads, 1 KV head)", test_mqa)
    check("Head dim 128", test_hdim128)
    check("Head dim 96", test_hdim96)
    check("Variable-length (varlen)", test_varlen)
    check("KV cache decode", test_kvcache)

    if "--bench" in sys.argv:
        bench()

    print(f"\n{'='*60}")
    print(f"  Results: {PASS} passed, {FAIL} failed")
    print(f"{'='*60}\n")

    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
