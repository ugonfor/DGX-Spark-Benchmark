"""
Common utilities for DGX Spark Benchmark suite.

This module provides shared functionality across all benchmarks:
- GPU information and memory monitoring
- Result saving and table printing
- Common data structures
"""

import json
import os
from dataclasses import asdict
from datetime import datetime
from typing import Any, Callable, Optional

import torch
from tabulate import tabulate


def get_gpu_info() -> tuple[str, str]:
    """
    Get GPU device name and CUDA capability.

    Returns:
        Tuple of (device_name, cuda_capability)
    """
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        cuda_cap = f"{props.major}.{props.minor}"
        return device_name, cuda_cap
    return "N/A", "N/A"


def get_gpu_memory_gb() -> float:
    """
    Get current GPU memory usage in GB.

    Uses pynvml if available, falls back to torch.cuda.
    """
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return info.used / (1024 ** 3)
    except Exception:
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024 ** 3)
        return 0.0


def get_peak_gpu_memory_gb() -> float:
    """
    Get peak GPU memory usage in GB.

    Uses pynvml if available, falls back to torch.cuda.
    """
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return info.used / (1024 ** 3)
    except Exception:
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024 ** 3)
        return 0.0


def calculate_tflops(M: int, K: int, N: int, time_ms: float) -> float:
    """
    Calculate TFLOPS for a matmul operation.

    Args:
        M, K, N: Matrix dimensions for (M, K) @ (K, N) -> (M, N)
        time_ms: Execution time in milliseconds

    Returns:
        TFLOPS (tera floating-point operations per second)
    """
    if time_ms <= 0:
        return 0.0
    flops = 2 * M * K * N  # multiply + add per element
    return flops / (time_ms / 1000) / 1e12


def save_results(
    results: list,
    benchmark_name: str,
    output_path: str,
    extra_metadata: Optional[dict] = None
) -> None:
    """
    Save benchmark results to JSON file with consistent schema.

    Args:
        results: List of dataclass result objects
        benchmark_name: Name of the benchmark (e.g., "llm_inference")
        output_path: Path to save JSON file
        extra_metadata: Additional metadata to include
    """
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    device_name, cuda_cap = get_gpu_info()

    data = {
        "benchmark": benchmark_name,
        "timestamp": datetime.now().isoformat(),
        "device": device_name,
        "cuda_capability": cuda_cap,
        "metadata": extra_metadata or {},
        "results": [asdict(r) for r in results],
    }

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"\nResults saved to: {output_path}")


def print_results_table(
    results: list,
    headers: list[str],
    row_formatter: Callable[[Any], list],
    title: Optional[str] = None,
    group_by: Optional[str] = None
) -> None:
    """
    Print results in a formatted table.

    Args:
        results: List of result objects
        headers: Table column headers
        row_formatter: Function that converts a result object to a row list
        title: Optional title to print above table
        group_by: Optional attribute name to group results by
    """
    if title:
        print(f"\n{'=' * 80}")
        print(title)
        print("=" * 80)

    if group_by:
        groups: dict[str, list] = {}
        for r in results:
            key = getattr(r, group_by, "Unknown")
            if key not in groups:
                groups[key] = []
            groups[key].append(r)

        for group_name, group_results in groups.items():
            print(f"\n{group_by.title()}: {group_name}")
            rows = [row_formatter(r) for r in group_results]
            print(tabulate(rows, headers=headers, tablefmt="grid"))
    else:
        rows = [row_formatter(r) for r in results]
        print(tabulate(rows, headers=headers, tablefmt="grid"))


def cleanup_gpu_memory() -> None:
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def warmup_gpu(num_iterations: int = 10) -> None:
    """
    Warmup GPU with simple operations.

    Args:
        num_iterations: Number of warmup iterations
    """
    if not torch.cuda.is_available():
        return

    device = torch.device("cuda")
    for _ in range(num_iterations):
        x = torch.randn(1024, 1024, device=device)
        _ = torch.mm(x, x)

    torch.cuda.synchronize()
    torch.cuda.empty_cache()


# Precision constants
PRECISION_BF16 = "bf16"
PRECISION_FP16 = "fp16"
PRECISION_MXFP8 = "mxfp8"
PRECISION_MXFP4 = "mxfp4"

# Default benchmark parameters
DEFAULT_NUM_RUNS = 5
DEFAULT_WARMUP_RUNS = 2
DEFAULT_BATCH_SIZE = 1
