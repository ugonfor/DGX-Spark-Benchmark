#!/usr/bin/env python3
"""
Auto Batch Size Tuning for DGX Spark

Automatically finds the optimal batch size for a given model and memory budget.
Uses binary search to efficiently find the maximum batch size that fits in GPU memory.
"""

import gc
import logging
from dataclasses import dataclass
from typing import Callable, Optional

import torch

from benchmarks.utils import cleanup_gpu_memory, get_gpu_memory_gb

logger = logging.getLogger(__name__)


@dataclass
class BatchTuningResult:
    """Result from auto batch size tuning."""

    optimal_batch_size: int
    peak_memory_gb: float
    throughput: float  # samples/sec at optimal batch
    tested_sizes: list[int]
    failed_sizes: list[int]


def get_available_memory_gb() -> float:
    """Get available GPU memory in GB."""
    if not torch.cuda.is_available():
        return 0.0

    total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    used = get_gpu_memory_gb()
    # Leave 10% buffer for safety
    available = (total - used) * 0.9
    return max(0.0, available)


def test_batch_size(
    run_fn: Callable[[int], float],
    batch_size: int,
    timeout_seconds: float = 60.0,
) -> tuple[bool, float, float]:
    """
    Test if a batch size works without OOM.

    Args:
        run_fn: Function that takes batch_size and returns throughput
        batch_size: Batch size to test
        timeout_seconds: Maximum time for test

    Returns:
        Tuple of (success, throughput, peak_memory_gb)
    """
    cleanup_gpu_memory()

    try:
        # Reset memory tracking
        torch.cuda.reset_peak_memory_stats()

        # Run the function
        throughput = run_fn(batch_size)

        # Get peak memory
        peak_memory = torch.cuda.max_memory_allocated() / (1024**3)

        logger.info(f"Batch {batch_size}: Success, {throughput:.2f} samples/sec, {peak_memory:.2f} GB")
        return True, throughput, peak_memory

    except torch.cuda.OutOfMemoryError:
        logger.warning(f"Batch {batch_size}: OOM")
        cleanup_gpu_memory()
        return False, 0.0, 0.0

    except Exception as e:
        logger.error(f"Batch {batch_size}: Error - {e}")
        cleanup_gpu_memory()
        return False, 0.0, 0.0


def find_optimal_batch_size(
    run_fn: Callable[[int], float],
    min_batch: int = 1,
    max_batch: int = 128,
    memory_budget_gb: Optional[float] = None,
) -> BatchTuningResult:
    """
    Find optimal batch size using binary search.

    Args:
        run_fn: Function that takes batch_size and returns throughput
        min_batch: Minimum batch size to try
        max_batch: Maximum batch size to try
        memory_budget_gb: Optional memory budget (uses available if not specified)

    Returns:
        BatchTuningResult with optimal batch size and metrics
    """
    if memory_budget_gb is None:
        memory_budget_gb = get_available_memory_gb()

    logger.info(f"Auto batch tuning: min={min_batch}, max={max_batch}, budget={memory_budget_gb:.1f}GB")

    tested_sizes = []
    failed_sizes = []
    best_batch = min_batch
    best_throughput = 0.0
    best_memory = 0.0

    # First, test minimum batch to ensure it works
    success, throughput, memory = test_batch_size(run_fn, min_batch)
    tested_sizes.append(min_batch)

    if not success:
        logger.error(f"Even minimum batch size {min_batch} failed!")
        return BatchTuningResult(
            optimal_batch_size=0,
            peak_memory_gb=0.0,
            throughput=0.0,
            tested_sizes=tested_sizes,
            failed_sizes=[min_batch],
        )

    best_batch = min_batch
    best_throughput = throughput
    best_memory = memory

    # Binary search for optimal batch size
    low, high = min_batch, max_batch

    while low <= high:
        mid = (low + high) // 2

        if mid in tested_sizes or mid in failed_sizes:
            # Already tested this size
            if mid in failed_sizes:
                high = mid - 1
            else:
                low = mid + 1
            continue

        success, throughput, memory = test_batch_size(run_fn, mid)

        if success:
            tested_sizes.append(mid)

            # Check memory constraint
            if memory_budget_gb and memory > memory_budget_gb:
                logger.info(f"Batch {mid} exceeds memory budget ({memory:.2f} > {memory_budget_gb:.2f})")
                failed_sizes.append(mid)
                high = mid - 1
            else:
                # Success - try larger
                if throughput > best_throughput:
                    best_batch = mid
                    best_throughput = throughput
                    best_memory = memory
                low = mid + 1
        else:
            failed_sizes.append(mid)
            high = mid - 1

    # Final verification of best batch
    if best_batch not in tested_sizes:
        success, throughput, memory = test_batch_size(run_fn, best_batch)
        if success:
            tested_sizes.append(best_batch)
            best_throughput = throughput
            best_memory = memory

    logger.info(f"Optimal batch size: {best_batch} ({best_throughput:.2f} samples/sec, {best_memory:.2f} GB)")

    return BatchTuningResult(
        optimal_batch_size=best_batch,
        peak_memory_gb=best_memory,
        throughput=best_throughput,
        tested_sizes=sorted(tested_sizes),
        failed_sizes=sorted(failed_sizes),
    )


def auto_tune_for_model(
    model_loader: Callable[[], tuple],
    inference_fn: Callable,
    min_batch: int = 1,
    max_batch: int = 64,
    warmup_iterations: int = 2,
    test_iterations: int = 3,
) -> BatchTuningResult:
    """
    Auto-tune batch size for a specific model.

    Args:
        model_loader: Function that returns (model, tokenizer/processor)
        inference_fn: Function(model, tokenizer, batch_size) -> None
        min_batch: Minimum batch size
        max_batch: Maximum batch size
        warmup_iterations: Number of warmup runs
        test_iterations: Number of test runs for throughput

    Returns:
        BatchTuningResult
    """
    import time

    # Load model once
    logger.info("Loading model for auto-tuning...")
    model, tokenizer = model_loader()

    def run_with_batch(batch_size: int) -> float:
        """Run inference and return throughput."""
        # Warmup
        for _ in range(warmup_iterations):
            inference_fn(model, tokenizer, batch_size)
            torch.cuda.synchronize()

        # Timed runs
        torch.cuda.synchronize()
        start = time.perf_counter()

        for _ in range(test_iterations):
            inference_fn(model, tokenizer, batch_size)
            torch.cuda.synchronize()

        end = time.perf_counter()
        elapsed = end - start

        throughput = (batch_size * test_iterations) / elapsed
        return throughput

    try:
        result = find_optimal_batch_size(run_with_batch, min_batch, max_batch)
    finally:
        # Cleanup
        del model
        if tokenizer:
            del tokenizer
        gc.collect()
        cleanup_gpu_memory()

    return result


# Convenience functions for specific benchmarks


def auto_tune_llm_batch(
    model_name: str,
    precision: str = "bf16",
    seq_length: int = 512,
    min_batch: int = 1,
    max_batch: int = 32,
) -> BatchTuningResult:
    """
    Auto-tune batch size for LLM inference.

    Args:
        model_name: Model name from LLM configs
        precision: Model precision
        seq_length: Sequence length
        min_batch: Minimum batch size
        max_batch: Maximum batch size

    Returns:
        BatchTuningResult
    """
    from benchmarks.llm_inference import MODEL_CONFIGS, load_model_transformers

    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model: {model_name}")

    config = MODEL_CONFIGS[model_name]
    model_id = config.get(precision, config.get("bf16"))

    def model_loader():
        return load_model_transformers(model_id, precision)

    def inference_fn(model, tokenizer, batch_size):
        inputs = tokenizer(
            ["Hello, world!"] * batch_size,
            return_tensors="pt",
            padding=True,
            max_length=seq_length,
            truncation=True,
        ).to(model.device)

        with torch.no_grad():
            _ = model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )

    return auto_tune_for_model(model_loader, inference_fn, min_batch, max_batch)


def auto_tune_embedding_batch(
    model_name: str,
    precision: str = "bf16",
    seq_length: int = 512,
    min_batch: int = 1,
    max_batch: int = 128,
) -> BatchTuningResult:
    """
    Auto-tune batch size for embedding models.

    Args:
        model_name: Model name from embedding configs
        precision: Model precision
        seq_length: Sequence length
        min_batch: Minimum batch size
        max_batch: Maximum batch size

    Returns:
        BatchTuningResult
    """
    from benchmarks.embedding_benchmark import MODEL_CONFIGS, SAMPLE_TEXTS, load_embedding_model

    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model: {model_name}")

    config = MODEL_CONFIGS[model_name]
    model_id = config.get(precision, config.get("bf16"))

    def model_loader():
        return load_embedding_model(model_id, precision)

    def inference_fn(model, tokenizer, batch_size):
        texts = (SAMPLE_TEXTS * (batch_size // len(SAMPLE_TEXTS) + 1))[:batch_size]

        inputs = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            max_length=seq_length,
            truncation=True,
        ).to(model.device)

        with torch.no_grad():
            _ = model(**inputs)

    return auto_tune_for_model(model_loader, inference_fn, min_batch, max_batch)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Auto Batch Size Tuning")
    parser.add_argument(
        "--benchmark",
        choices=["llm", "embedding"],
        required=True,
        help="Benchmark type",
    )
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument("--precision", default="bf16", help="Model precision")
    parser.add_argument("--min-batch", type=int, default=1, help="Minimum batch size")
    parser.add_argument("--max-batch", type=int, default=64, help="Maximum batch size")

    args = parser.parse_args()

    if args.benchmark == "llm":
        result = auto_tune_llm_batch(
            args.model, args.precision, min_batch=args.min_batch, max_batch=args.max_batch
        )
    elif args.benchmark == "embedding":
        result = auto_tune_embedding_batch(
            args.model, args.precision, min_batch=args.min_batch, max_batch=args.max_batch
        )

    print(f"\n{'='*60}")
    print("AUTO BATCH TUNING RESULTS")
    print("=" * 60)
    print(f"Optimal Batch Size: {result.optimal_batch_size}")
    print(f"Peak Memory: {result.peak_memory_gb:.2f} GB")
    print(f"Throughput: {result.throughput:.2f} samples/sec")
    print(f"Tested Sizes: {result.tested_sizes}")
    print(f"Failed Sizes: {result.failed_sizes}")
