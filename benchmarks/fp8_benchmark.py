#!/usr/bin/env python3
"""
FP8/MX Format Benchmark for DGX Spark

Comprehensive benchmark for low-precision data types:
- Native PyTorch FP8 (E4M3, E5M2)
- TorchAO MX formats (MXFP8, MXFP4)

Tests matmul operations, linear layers, and transformer block simulations.
"""

import argparse
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import torch
import torch.nn as nn

from benchmarks.utils import (
    get_gpu_info,
    save_results,
    print_results_table,
    calculate_tflops,
    cleanup_gpu_memory,
)


@dataclass
class FP8BenchmarkResult:
    """Results from FP8/MX format benchmark."""
    test_type: str  # "native_fp8", "mx_format", "transformer_sim"
    operation: str
    dtype: str  # "e4m3", "mxfp8", "mxfp4"
    M: int
    K: int
    N: int
    latency_baseline_ms: float
    latency_quantized_ms: float
    speedup: float
    tflops_baseline: float
    tflops_quantized: float
    output_diff_mean: float
    output_diff_max: float
    relative_error_percent: float
    timestamp: str
    device: str
    cuda_capability: str


def get_fp8_scale(tensor: torch.Tensor, fp8_max: float = 448.0) -> torch.Tensor:
    """Calculate optimal scale for FP8 quantization."""
    amax = tensor.abs().max().float()
    return fp8_max / amax.clamp(min=1e-12)


def benchmark_native_fp8_matmul(
    M: int = 2048,
    K: int = 4096,
    N: int = 2048,
    num_warmup: int = 50,
    num_runs: int = 200,
) -> Optional[FP8BenchmarkResult]:
    """Benchmark BF16 vs native FP8 E4M3 matmul with proper scaling."""
    device = torch.device("cuda")
    device_name, cuda_cap = get_gpu_info()

    print(f"\n{'='*70}")
    print(f"Native FP8 E4M3 Matmul: ({M}, {K}) x ({K}, {N})")
    print(f"Device: {device_name} (CUDA {cuda_cap})")
    print(f"{'='*70}")

    # Create matrices
    a_bf16 = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    b_bf16 = torch.randn(N, K, device=device, dtype=torch.bfloat16)

    # Calculate scales and convert to FP8
    scale_a = get_fp8_scale(a_bf16)
    scale_b = get_fp8_scale(b_bf16)
    a_fp8 = (a_bf16.float() * scale_a).to(torch.float8_e4m3fn)
    b_fp8 = (b_bf16.float() * scale_b).to(torch.float8_e4m3fn)
    inv_scale_a = torch.tensor(1.0 / scale_a.item(), device=device, dtype=torch.float32)
    inv_scale_b = torch.tensor(1.0 / scale_b.item(), device=device, dtype=torch.float32)

    # Warmup and benchmark BF16
    for _ in range(num_warmup):
        _ = torch.mm(a_bf16, b_bf16.t())
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(num_runs):
        c_bf16 = torch.mm(a_bf16, b_bf16.t())
    torch.cuda.synchronize()
    bf16_time_ms = (time.perf_counter() - start) / num_runs * 1000

    # Warmup and benchmark FP8
    for _ in range(num_warmup):
        _ = torch._scaled_mm(a_fp8, b_fp8.t(), inv_scale_a, inv_scale_b, out_dtype=torch.bfloat16)
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(num_runs):
        c_fp8 = torch._scaled_mm(a_fp8, b_fp8.t(), inv_scale_a, inv_scale_b, out_dtype=torch.bfloat16)
    torch.cuda.synchronize()
    fp8_time_ms = (time.perf_counter() - start) / num_runs * 1000

    # Calculate metrics
    speedup = bf16_time_ms / fp8_time_ms if fp8_time_ms > 0 else 0
    tflops_bf16 = calculate_tflops(M, K, N, bf16_time_ms)
    tflops_fp8 = calculate_tflops(M, K, N, fp8_time_ms)

    diff = (c_bf16 - c_fp8).abs()
    output_diff_mean = diff.mean().item()
    output_diff_max = diff.max().item()
    bf16_norm = c_bf16.abs().mean().item()
    relative_error = (output_diff_mean / bf16_norm) * 100 if bf16_norm > 0 else 0

    print(f"  BF16: {bf16_time_ms:.3f}ms ({tflops_bf16:.1f} TFLOPS)")
    print(f"  FP8:  {fp8_time_ms:.3f}ms ({tflops_fp8:.1f} TFLOPS) - {speedup:.2f}x")
    print(f"  Relative Error: {relative_error:.4f}%")

    return FP8BenchmarkResult(
        test_type="native_fp8",
        operation="matmul",
        dtype="e4m3",
        M=M, K=K, N=N,
        latency_baseline_ms=round(bf16_time_ms, 4),
        latency_quantized_ms=round(fp8_time_ms, 4),
        speedup=round(speedup, 3),
        tflops_baseline=round(tflops_bf16, 2),
        tflops_quantized=round(tflops_fp8, 2),
        output_diff_mean=round(output_diff_mean, 8),
        output_diff_max=round(output_diff_max, 6),
        relative_error_percent=round(relative_error, 4),
        timestamp=datetime.now().isoformat(),
        device=device_name,
        cuda_capability=cuda_cap,
    )


def benchmark_transformer_linear_layers(
    batch_size: int = 32,
    seq_len: int = 512,
    hidden_size: int = 4096,
    intermediate_size: int = 11008,
    num_warmup: int = 50,
    num_runs: int = 100,
) -> list[FP8BenchmarkResult]:
    """Benchmark transformer linear layers (simulating LLM forward pass)."""
    device = torch.device("cuda")
    device_name, cuda_cap = get_gpu_info()
    results = []

    M = batch_size * seq_len

    print(f"\n{'='*70}")
    print(f"Transformer Linear Layer Simulation")
    print(f"Batch: {batch_size}, Seq: {seq_len}, Hidden: {hidden_size}")
    print(f"{'='*70}")

    layers = [
        ("q_proj", hidden_size, hidden_size),
        ("k_proj", hidden_size, hidden_size),
        ("v_proj", hidden_size, hidden_size),
        ("o_proj", hidden_size, hidden_size),
        ("gate_proj", hidden_size, intermediate_size),
        ("up_proj", hidden_size, intermediate_size),
        ("down_proj", intermediate_size, hidden_size),
    ]

    for layer_name, in_features, out_features in layers:
        print(f"\n  {layer_name}: ({M}, {in_features}) -> ({M}, {out_features})")

        x_bf16 = torch.randn(M, in_features, device=device, dtype=torch.bfloat16)
        w_bf16 = torch.randn(out_features, in_features, device=device, dtype=torch.bfloat16)

        scale_x = get_fp8_scale(x_bf16)
        scale_w = get_fp8_scale(w_bf16)
        x_fp8 = (x_bf16.float() * scale_x).to(torch.float8_e4m3fn)
        w_fp8 = (w_bf16.float() * scale_w).to(torch.float8_e4m3fn)
        inv_scale_x = torch.tensor(1.0 / scale_x.item(), device=device, dtype=torch.float32)
        inv_scale_w = torch.tensor(1.0 / scale_w.item(), device=device, dtype=torch.float32)

        # Benchmark BF16
        for _ in range(num_warmup):
            _ = torch.mm(x_bf16, w_bf16.t())
        torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(num_runs):
            y_bf16 = torch.mm(x_bf16, w_bf16.t())
        torch.cuda.synchronize()
        bf16_time_ms = (time.perf_counter() - start) / num_runs * 1000

        # Benchmark FP8
        for _ in range(num_warmup):
            _ = torch._scaled_mm(x_fp8, w_fp8.t(), inv_scale_x, inv_scale_w, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(num_runs):
            y_fp8 = torch._scaled_mm(x_fp8, w_fp8.t(), inv_scale_x, inv_scale_w, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        fp8_time_ms = (time.perf_counter() - start) / num_runs * 1000

        speedup = bf16_time_ms / fp8_time_ms
        tflops_bf16 = calculate_tflops(M, in_features, out_features, bf16_time_ms)
        tflops_fp8 = calculate_tflops(M, in_features, out_features, fp8_time_ms)

        diff = (y_bf16 - y_fp8).abs()
        output_diff_mean = diff.mean().item()
        output_diff_max = diff.max().item()
        bf16_norm = y_bf16.abs().mean().item()
        relative_error = (output_diff_mean / bf16_norm) * 100 if bf16_norm > 0 else 0

        print(f"    BF16: {bf16_time_ms:.2f}ms ({tflops_bf16:.1f} TFLOPS)")
        print(f"    FP8:  {fp8_time_ms:.2f}ms ({tflops_fp8:.1f} TFLOPS) - {speedup:.2f}x")

        results.append(FP8BenchmarkResult(
            test_type="transformer_sim",
            operation=layer_name,
            dtype="e4m3",
            M=M, K=in_features, N=out_features,
            latency_baseline_ms=round(bf16_time_ms, 4),
            latency_quantized_ms=round(fp8_time_ms, 4),
            speedup=round(speedup, 3),
            tflops_baseline=round(tflops_bf16, 2),
            tflops_quantized=round(tflops_fp8, 2),
            output_diff_mean=round(output_diff_mean, 8),
            output_diff_max=round(output_diff_max, 6),
            relative_error_percent=round(relative_error, 4),
            timestamp=datetime.now().isoformat(),
            device=device_name,
            cuda_capability=cuda_cap,
        ))

    # Summary
    total_bf16 = sum(r.latency_baseline_ms for r in results)
    total_fp8 = sum(r.latency_quantized_ms for r in results)
    print(f"\n  Total BF16: {total_bf16:.2f}ms, Total FP8: {total_fp8:.2f}ms")
    print(f"  Overall Speedup: {total_bf16/total_fp8:.2f}x")

    return results


def benchmark_mx_format(
    recipe_name: str,
    hidden_size: int = 4096,
    batch_size: int = 8,
    num_warmup: int = 10,
    num_runs: int = 30,
) -> Optional[FP8BenchmarkResult]:
    """Benchmark TorchAO MX format quantization."""
    device_name, cuda_cap = get_gpu_info()

    print(f"\n{'='*70}")
    print(f"TorchAO MX Format: {recipe_name}")
    print(f"Hidden: {hidden_size}, Batch: {batch_size}")
    print(f"{'='*70}")

    try:
        from torchao.quantization import quantize_
        from torchao.prototype.mx_formats.config import MXLinearConfig, MXLinearRecipeName
    except ImportError:
        print("TorchAO MX formats not available")
        return None

    try:
        recipe_enum = getattr(MXLinearRecipeName, recipe_name)
        config = MXLinearConfig.from_recipe_name(recipe_enum)
    except (AttributeError, Exception) as e:
        print(f"Recipe {recipe_name} not available: {e}")
        return None

    # Simple MLP model
    class SimpleMLP(nn.Module):
        def __init__(self, size):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(size, size * 4),
                nn.ReLU(),
                nn.Linear(size * 4, size),
            )
        def forward(self, x):
            return self.layers(x)

    device = torch.device("cuda")
    model_bf16 = SimpleMLP(hidden_size).to(device).to(torch.bfloat16).eval()
    x = torch.randn(batch_size, hidden_size, device=device, dtype=torch.bfloat16)

    # Benchmark BF16
    for _ in range(num_warmup):
        _ = model_bf16(x)
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(num_runs):
        y_bf16 = model_bf16(x)
    torch.cuda.synchronize()
    bf16_time_ms = (time.perf_counter() - start) / num_runs * 1000

    # Clone and quantize
    model_mx = SimpleMLP(hidden_size).to(device).to(torch.bfloat16).eval()
    model_mx.load_state_dict(model_bf16.state_dict())

    try:
        quantize_(model_mx, config)
    except Exception as e:
        print(f"Quantization failed: {e}")
        return None

    # Benchmark MX
    for _ in range(num_warmup):
        _ = model_mx(x)
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(num_runs):
        y_mx = model_mx(x)
    torch.cuda.synchronize()
    mx_time_ms = (time.perf_counter() - start) / num_runs * 1000

    speedup = bf16_time_ms / mx_time_ms if mx_time_ms > 0 else 0

    diff = (y_bf16 - y_mx).abs()
    output_diff_mean = diff.mean().item()
    output_diff_max = diff.max().item()
    bf16_norm = y_bf16.abs().mean().item()
    relative_error = (output_diff_mean / bf16_norm) * 100 if bf16_norm > 0 else 0

    print(f"  BF16: {bf16_time_ms:.3f}ms")
    print(f"  {recipe_name}: {mx_time_ms:.3f}ms - {speedup:.2f}x")
    print(f"  Relative Error: {relative_error:.4f}%")

    del model_bf16, model_mx
    cleanup_gpu_memory()

    dtype = "mxfp8" if "MXFP8" in recipe_name else "mxfp4"
    return FP8BenchmarkResult(
        test_type="mx_format",
        operation=recipe_name,
        dtype=dtype,
        M=batch_size, K=hidden_size, N=hidden_size * 4,
        latency_baseline_ms=round(bf16_time_ms, 4),
        latency_quantized_ms=round(mx_time_ms, 4),
        speedup=round(speedup, 3),
        tflops_baseline=0, tflops_quantized=0,
        output_diff_mean=round(output_diff_mean, 8),
        output_diff_max=round(output_diff_max, 6),
        relative_error_percent=round(relative_error, 4),
        timestamp=datetime.now().isoformat(),
        device=device_name,
        cuda_capability=cuda_cap,
    )


def _format_result_row(r: FP8BenchmarkResult) -> list:
    return [
        r.operation,
        r.dtype.upper(),
        f"({r.M},{r.K},{r.N})",
        f"{r.latency_baseline_ms:.2f}",
        f"{r.latency_quantized_ms:.2f}",
        f"{r.speedup:.2f}x",
        f"{r.tflops_baseline:.1f}" if r.tflops_baseline > 0 else "-",
        f"{r.tflops_quantized:.1f}" if r.tflops_quantized > 0 else "-",
        f"{r.relative_error_percent:.2f}%",
    ]


TABLE_HEADERS = ["Operation", "Type", "Shape", "BF16(ms)", "Quant(ms)", "Speedup", "BF16 TFLOPS", "Quant TFLOPS", "Rel.Err"]


def main():
    parser = argparse.ArgumentParser(description="FP8/MX Format Benchmark for DGX Spark")
    parser.add_argument("--test", type=str, nargs="+", default=["native", "transformer"],
                        choices=["native", "transformer", "mx"],
                        help="Tests to run. Default: native, transformer.")
    parser.add_argument("--matrix-sizes", type=str, nargs="+",
                        default=["2048,4096,2048", "4096,4096,4096"],
                        help="Matrix sizes as M,K,N for native FP8 test.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for transformer sim.")
    parser.add_argument("--seq-len", type=int, default=512, help="Sequence length for transformer sim.")
    parser.add_argument("--hidden-size", type=int, default=4096, help="Hidden size.")
    parser.add_argument("--mx-recipes", type=str, nargs="+",
                        default=["MXFP8_EMULATED", "MXFP4_EMULATED"],
                        help="MX recipes to test.")
    parser.add_argument("--num-runs", type=int, default=100, help="Number of benchmark runs.")
    parser.add_argument("--output", type=str, default="results/fp8_benchmark.json",
                        help="Output file for results.")
    parser.add_argument("--quick", action="store_true", help="Quick benchmark with minimal runs.")

    args = parser.parse_args()

    num_runs = 30 if args.quick else args.num_runs
    num_warmup = 10 if args.quick else 50

    all_results = []

    if "native" in args.test:
        for size_str in args.matrix_sizes:
            M, K, N = map(int, size_str.split(","))
            result = benchmark_native_fp8_matmul(M, K, N, num_warmup=num_warmup, num_runs=num_runs)
            if result:
                all_results.append(result)

    if "transformer" in args.test:
        results = benchmark_transformer_linear_layers(
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            hidden_size=args.hidden_size,
            num_warmup=num_warmup,
            num_runs=num_runs,
        )
        all_results.extend(results)

    if "mx" in args.test:
        for recipe in args.mx_recipes:
            result = benchmark_mx_format(
                recipe_name=recipe,
                hidden_size=args.hidden_size,
                batch_size=8,
                num_warmup=num_warmup,
                num_runs=num_runs,
            )
            if result:
                all_results.append(result)

    if all_results:
        print_results_table(
            all_results,
            headers=TABLE_HEADERS,
            row_formatter=_format_result_row,
            title="FP8/MX FORMAT BENCHMARK RESULTS",
        )
        save_results(all_results, "fp8_benchmark", args.output)
    else:
        print("No benchmark results collected.")


if __name__ == "__main__":
    main()
