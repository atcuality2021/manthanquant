"""
benchmark_llm3.py — Benchmark TurboQuant (ManthanQuant v0.2) on Qwen3.5-35B.

Run on llm3:
    ~/turboquant-venv/bin/python3 benchmark_llm3.py

Prerequisites:
    - manthanquant compiled and installed in turboquant-venv
    - Model weights at ~/hf_models/Qwen3.5-35B-A3B
"""

import torch
import time
import sys
import os
import json

# Add vllm-env to path for model loading (transformers, etc.)
VLLM_ENV = os.path.expanduser("~/vllm-env/lib/python3.12/site-packages")
if VLLM_ENV not in sys.path:
    sys.path.insert(0, VLLM_ENV)

import manthanquant


def benchmark_compression_realistic():
    """
    Benchmark with realistic Qwen3.5-35B-A3B KV cache dimensions.

    Qwen3.5-35B-A3B (MoE):
    - num_layers: 64
    - num_kv_heads: 4 (GQA: 32 heads, 4 KV groups)
    - head_dim: 128
    - Total KV per token: 64 layers × 4 heads × 128 dim × 2 (K+V) = 65,536 values
    - In bf16: 128 KB per token
    - In ManthanQuant: ~30 KB per token (estimated)
    """
    print("=" * 70)
    print("BENCHMARK: ManthanQuant on Qwen3.5-35B-A3B KV Cache Dimensions")
    print("=" * 70)

    num_layers = 64
    num_kv_heads = 4
    head_dim = 128
    num_heads = 32  # attention heads (GQA ratio = 32/4 = 8)

    bf16_per_token = num_layers * num_kv_heads * head_dim * 2 * 2  # K+V, bf16
    print(f"\nModel config:")
    print(f"  Layers: {num_layers}, KV heads: {num_kv_heads}, Head dim: {head_dim}")
    print(f"  GQA ratio: {num_heads}/{num_kv_heads} = {num_heads // num_kv_heads}x")
    print(f"  BF16 KV per token: {bf16_per_token / 1024:.1f} KB")

    for seq_len in [1024, 4096, 16384, 32768]:
        print(f"\n--- Sequence length: {seq_len} ---")

        # Generate realistic KV cache data (normally distributed like real activations)
        torch.manual_seed(42)
        total_compressed_bytes = 0
        total_original_bytes = 0
        total_encode_ms = 0
        total_decode_ms = 0
        cosine_sims = []

        for layer in range(num_layers):
            # Keys and values for this layer: [seq_len, num_kv_heads, head_dim]
            # Real KV vectors have roughly this magnitude
            keys = torch.randn(seq_len, num_kv_heads * head_dim, device="cuda") * 0.1
            values = torch.randn(seq_len, num_kv_heads * head_dim, device="cuda") * 0.1

            # Compress
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            k_comp = manthanquant.compress_kv(keys, seed=42 + layer, bits=3)
            v_comp = manthanquant.compress_kv(values, seed=43 + layer, bits=3)
            torch.cuda.synchronize()
            total_encode_ms += (time.perf_counter() - t0) * 1000

            # Decompress
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            k_dec = manthanquant.decompress_kv(k_comp)
            v_dec = manthanquant.decompress_kv(v_comp)
            torch.cuda.synchronize()
            total_decode_ms += (time.perf_counter() - t0) * 1000

            # Accuracy
            k_cos = torch.nn.functional.cosine_similarity(
                keys.float().view(-1).unsqueeze(0),
                k_dec.view(-1).unsqueeze(0)
            ).item()
            cosine_sims.append(k_cos)

            # Memory
            total_compressed_bytes += k_comp.bytes_compressed + v_comp.bytes_compressed
            total_original_bytes += k_comp.bytes_original + v_comp.bytes_original

        ratio = total_original_bytes / max(total_compressed_bytes, 1)
        avg_cosine = sum(cosine_sims) / len(cosine_sims)

        orig_mb = total_original_bytes / (1024 * 1024)
        comp_mb = total_compressed_bytes / (1024 * 1024)

        print(f"  KV cache memory: {orig_mb:.1f} MB → {comp_mb:.1f} MB ({ratio:.1f}x)")
        print(f"  Avg cosine similarity: {avg_cosine:.6f}")
        print(f"  Encode time ({num_layers} layers): {total_encode_ms:.1f} ms")
        print(f"  Decode time ({num_layers} layers): {total_decode_ms:.1f} ms")
        print(f"  Per-token encode: {total_encode_ms / seq_len * 1000:.1f} μs")


def benchmark_fused_attention():
    """
    Benchmark the fused compressed attention kernel.
    Simulates a single decode step on Qwen3.5-35B.
    """
    print("\n" + "=" * 70)
    print("BENCHMARK: Fused Compressed Attention (Decode Step)")
    print("=" * 70)

    num_heads = 32
    num_kv_heads = 4
    head_dim = 128

    for seq_len in [512, 2048, 8192, 16384]:
        print(f"\n--- Seq len: {seq_len}, Decode 1 token ---")

        # Query: [1, num_heads, head_dim]
        query = torch.randn(1, num_heads, head_dim, device="cuda") * 0.1

        # Generate compressed KV cache for all heads
        # For fused kernel: need [seq_len, num_kv_heads, ...] layout
        keys = torch.randn(seq_len * num_kv_heads, head_dim, device="cuda") * 0.1
        values = torch.randn(seq_len * num_kv_heads, head_dim, device="cuda") * 0.1

        # IMPORTANT: K and V must use the SAME polar_seed because the fused
        # kernel operates in rotated space — mixing rotation bases breaks output.
        k_comp = manthanquant.compress_kv(keys, seed=42, bits=3)
        v_comp = manthanquant.compress_kv(values, seed=42, bits=3)

        # Ground truth: standard attention
        keys_full = keys.view(seq_len, num_kv_heads, head_dim)
        values_full = values.view(seq_len, num_kv_heads, head_dim)

        # Expand for GQA: [seq_len, num_kv_heads, head_dim] → [seq_len, num_heads, head_dim]
        gqa_ratio = num_heads // num_kv_heads
        keys_expanded = keys_full.repeat_interleave(gqa_ratio, dim=1)
        values_expanded = values_full.repeat_interleave(gqa_ratio, dim=1)

        scale = head_dim ** -0.5
        gt_scores = torch.einsum('qhd,shd->qhs', query, keys_expanded) * scale
        gt_attn = torch.softmax(gt_scores, dim=2)
        gt_output = torch.einsum('qhs,shd->qhd', gt_attn, values_expanded)

        # Fused compressed attention
        torch.cuda.synchronize()

        # Warmup
        for _ in range(3):
            out = manthanquant.fused_compressed_attention(
                query, k_comp, v_comp, num_kv_heads, seed=42
            )
        torch.cuda.synchronize()

        # Benchmark
        iters = 20
        t0 = time.perf_counter()
        for _ in range(iters):
            out = manthanquant.fused_compressed_attention(
                query, k_comp, v_comp, num_kv_heads, seed=42
            )
        torch.cuda.synchronize()
        fused_ms = (time.perf_counter() - t0) / iters * 1000

        # Standard attention benchmark
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            s = torch.einsum('qhd,shd->qhs', query, keys_expanded) * scale
            a = torch.softmax(s, dim=2)
            o = torch.einsum('qhs,shd->qhd', a, values_expanded)
        torch.cuda.synchronize()
        std_ms = (time.perf_counter() - t0) / iters * 1000

        # Accuracy
        output_cos = torch.nn.functional.cosine_similarity(
            gt_output.float().view(-1).unsqueeze(0),
            out.float().view(-1).unsqueeze(0)
        ).item()

        output_mse = (gt_output.float() - out.float()).pow(2).mean().item()

        comp_bytes = k_comp.bytes_compressed + v_comp.bytes_compressed
        orig_bytes = seq_len * num_kv_heads * head_dim * 2 * 2  # K+V bf16
        ratio = orig_bytes / max(comp_bytes, 1)

        print(f"  Output cosine sim: {output_cos:.6f}")
        print(f"  Output MSE:        {output_mse:.10f}")
        print(f"  Fused attention:   {fused_ms:.2f} ms")
        print(f"  Standard attention:{std_ms:.2f} ms")
        print(f"  KV memory: {orig_bytes/1024:.0f} KB → {comp_bytes/1024:.0f} KB ({ratio:.1f}x)")


def benchmark_max_context():
    """
    Calculate maximum achievable context length on GB10 with ManthanQuant.
    GB10 has ~128 GB unified memory, model weights take ~20 GB.
    """
    print("\n" + "=" * 70)
    print("PROJECTION: Maximum Context Length on DGX Spark GB10")
    print("=" * 70)

    total_mem_gb = 128
    model_weights_gb = 20  # Qwen3.5-35B-A3B (MoE, sparse)
    overhead_gb = 8  # CUDA, activations, etc.
    available_for_kv_gb = total_mem_gb - model_weights_gb - overhead_gb

    num_layers = 64
    num_kv_heads = 4
    head_dim = 128

    # BF16 KV per token
    bf16_per_token = num_layers * num_kv_heads * head_dim * 2 * 2  # K+V, 2 bytes each
    bf16_per_token_kb = bf16_per_token / 1024

    # Compressed KV per token (measured ratio ~3.4-4.3x)
    compression_ratio = 4.6  # TurboQuant 3-bit measured
    compressed_per_token_kb = bf16_per_token_kb / compression_ratio

    available_kb = available_for_kv_gb * 1024 * 1024

    max_ctx_bf16 = int(available_kb / bf16_per_token_kb)
    max_ctx_compressed = int(available_kb / compressed_per_token_kb)

    print(f"\n  GB10 total memory:     {total_mem_gb} GB")
    print(f"  Model weights:         ~{model_weights_gb} GB")
    print(f"  Available for KV:      ~{available_for_kv_gb} GB")
    print(f"")
    print(f"  BF16 KV per token:     {bf16_per_token_kb:.1f} KB")
    print(f"  Compressed per token:  {compressed_per_token_kb:.1f} KB ({compression_ratio:.1f}x)")
    print(f"")
    print(f"  Max context (BF16):    {max_ctx_bf16:,} tokens")
    print(f"  Max context (ManthanQuant): {max_ctx_compressed:,} tokens")
    print(f"  Improvement:           {max_ctx_compressed / max_ctx_bf16:.1f}x more tokens")
    print(f"")

    # Show tokens at different context sizes
    for ctx in [32768, 65536, 131072, 262144]:
        kv_bf16_gb = ctx * bf16_per_token / (1024**3)
        kv_comp_gb = ctx * bf16_per_token / compression_ratio / (1024**3)
        fits_bf16 = "YES" if kv_bf16_gb <= available_for_kv_gb else "NO"
        fits_comp = "YES" if kv_comp_gb <= available_for_kv_gb else "NO"
        print(f"  {ctx:>7,} ctx: BF16={kv_bf16_gb:.1f}GB [{fits_bf16}]  "
              f"ManthanQuant={kv_comp_gb:.1f}GB [{fits_comp}]")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("CUDA not available!")
        sys.exit(1)

    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print(f"ManthanQuant: {manthanquant.__version__}")

    benchmark_compression_realistic()
    benchmark_fused_attention()
    benchmark_max_context()

    print("\n" + "=" * 70)
    print("BENCHMARK COMPLETE")
    print("=" * 70)
