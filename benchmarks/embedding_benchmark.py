#!/usr/bin/env python3
"""
Embedding Model Benchmark for DGX Spark

Measures performance for text embedding models:
- BGE (BAAI General Embedding)
- E5 (Embeddings from Bidirectional Encoder Representations)
- GTE (General Text Embeddings)
- Sentence-BERT variants

Supports BF16 and FP8 precisions.
"""

import argparse
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import torch
from torch.nn.functional import normalize

from benchmarks.utils import (
    cleanup_gpu_memory,
    get_gpu_memory_gb,
    print_results_table,
    save_results,
)


@dataclass
class EmbeddingResult:
    """Results from an embedding benchmark run."""

    model: str
    precision: str
    batch_size: int
    seq_length: int
    embedding_dim: int
    throughput: float  # samples/sec
    latency_ms: float  # ms per batch
    vram_gb: float
    timestamp: str


# Model configurations with HuggingFace IDs
MODEL_CONFIGS = {
    "bge-small": {
        "bf16": "BAAI/bge-small-en-v1.5",
        "fp16": "BAAI/bge-small-en-v1.5",
    },
    "bge-base": {
        "bf16": "BAAI/bge-base-en-v1.5",
        "fp16": "BAAI/bge-base-en-v1.5",
    },
    "bge-large": {
        "bf16": "BAAI/bge-large-en-v1.5",
        "fp16": "BAAI/bge-large-en-v1.5",
    },
    "bge-m3": {
        "bf16": "BAAI/bge-m3",
        "fp16": "BAAI/bge-m3",
    },
    "e5-small": {
        "bf16": "intfloat/e5-small-v2",
        "fp16": "intfloat/e5-small-v2",
    },
    "e5-base": {
        "bf16": "intfloat/e5-base-v2",
        "fp16": "intfloat/e5-base-v2",
    },
    "e5-large": {
        "bf16": "intfloat/e5-large-v2",
        "fp16": "intfloat/e5-large-v2",
    },
    "gte-small": {
        "bf16": "thenlper/gte-small",
        "fp16": "thenlper/gte-small",
    },
    "gte-base": {
        "bf16": "thenlper/gte-base",
        "fp16": "thenlper/gte-base",
    },
    "gte-large": {
        "bf16": "thenlper/gte-large",
        "fp16": "thenlper/gte-large",
    },
    "nomic-embed": {
        "bf16": "nomic-ai/nomic-embed-text-v1.5",
        "fp16": "nomic-ai/nomic-embed-text-v1.5",
    },
}


# Sample texts for benchmarking
SAMPLE_TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning models can process large amounts of data efficiently.",
    "NVIDIA DGX Spark provides excellent performance for AI workloads.",
    "Embedding models convert text into dense vector representations.",
    "Semantic search enables finding relevant documents based on meaning.",
    "Retrieval-augmented generation combines search with language models.",
    "Vector databases store and retrieve high-dimensional embeddings.",
    "Natural language processing has advanced significantly with transformers.",
    "GPU acceleration enables real-time inference for production systems.",
    "Quantization reduces model size while maintaining accuracy.",
]


def load_embedding_model(model_id: str, precision: str, device: str = "cuda"):
    """Load an embedding model with specified precision."""
    from transformers import AutoModel, AutoTokenizer

    torch_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()

    return model, tokenizer


def mean_pooling(model_output, attention_mask):
    """Perform mean pooling on token embeddings."""
    token_embeddings = model_output[0]
    input_mask_expanded = (
        attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    )
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
        input_mask_expanded.sum(1), min=1e-9
    )


def get_embeddings(model, tokenizer, texts: list[str], max_length: int = 512):
    """Generate embeddings for a list of texts."""
    # Tokenize
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(model.device)

    # Generate embeddings
    with torch.no_grad():
        outputs = model(**inputs)

    # Mean pooling
    embeddings = mean_pooling(outputs, inputs["attention_mask"])

    # Normalize
    embeddings = normalize(embeddings, p=2, dim=1)

    return embeddings


def benchmark_embedding(
    model_name: str,
    precision: str = "bf16",
    batch_size: int = 32,
    seq_length: int = 512,
    num_runs: int = 10,
    warmup_runs: int = 3,
) -> Optional[EmbeddingResult]:
    """
    Benchmark an embedding model.

    Args:
        model_name: Name of the embedding model
        precision: Model precision (fp16 or bf16)
        batch_size: Number of texts per batch
        seq_length: Maximum sequence length
        num_runs: Number of benchmark runs
        warmup_runs: Number of warmup runs

    Returns:
        EmbeddingResult with benchmark metrics
    """
    if model_name not in MODEL_CONFIGS:
        print(f"Unknown embedding model: {model_name}")
        return None

    config = MODEL_CONFIGS[model_name]
    model_id = config.get(precision, config.get("bf16"))

    print(f"\n{'='*60}")
    print(f"Embedding Benchmark: {model_name} ({precision})")
    print(f"Model ID: {model_id}")
    print(f"Batch Size: {batch_size}, Seq Length: {seq_length}")
    print("=" * 60)

    cleanup_gpu_memory()

    # Load model
    try:
        model, tokenizer = load_embedding_model(model_id, precision)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return None

    # Prepare batch of texts
    texts = SAMPLE_TEXTS * (batch_size // len(SAMPLE_TEXTS) + 1)
    texts = texts[:batch_size]

    # Warmup
    print(f"Running {warmup_runs} warmup iterations...")
    for _ in range(warmup_runs):
        _ = get_embeddings(model, tokenizer, texts, max_length=seq_length)
        torch.cuda.synchronize()

    # Get embedding dimension
    sample_emb = get_embeddings(model, tokenizer, texts[:1], max_length=seq_length)
    embedding_dim = sample_emb.shape[1]

    # Benchmark
    print(f"Running {num_runs} benchmark iterations...")
    times = []

    for i in range(num_runs):
        torch.cuda.synchronize()
        start = time.perf_counter()

        _ = get_embeddings(model, tokenizer, texts, max_length=seq_length)

        torch.cuda.synchronize()
        end = time.perf_counter()

        elapsed = end - start
        times.append(elapsed)
        print(f"  Run {i+1}: {elapsed*1000:.2f}ms ({batch_size/elapsed:.1f} samples/sec)")

    avg_time = sum(times) / len(times)
    throughput = batch_size / avg_time
    latency_ms = avg_time * 1000
    vram_gb = get_gpu_memory_gb()

    result = EmbeddingResult(
        model=model_name,
        precision=precision,
        batch_size=batch_size,
        seq_length=seq_length,
        embedding_dim=embedding_dim,
        throughput=throughput,
        latency_ms=latency_ms,
        vram_gb=vram_gb,
        timestamp=datetime.now().isoformat(),
    )

    print("\nResults:")
    print(f"  Embedding Dimension: {embedding_dim}")
    print(f"  Throughput: {throughput:.1f} samples/sec")
    print(f"  Latency: {latency_ms:.2f}ms per batch")
    print(f"  VRAM: {vram_gb:.2f} GB")

    # Cleanup
    del model
    del tokenizer
    cleanup_gpu_memory()

    return result


def run_all_benchmarks(
    models: Optional[list[str]] = None,
    precisions: Optional[list[str]] = None,
    batch_sizes: Optional[list[int]] = None,
    seq_length: int = 512,
    num_runs: int = 10,
    output_path: str = "results/embedding_benchmark.json",
) -> list[EmbeddingResult]:
    """
    Run embedding benchmarks for all specified configurations.

    Args:
        models: List of models to benchmark
        precisions: List of precisions to test
        batch_sizes: List of batch sizes to test
        seq_length: Maximum sequence length
        num_runs: Number of benchmark runs
        output_path: Path to save results

    Returns:
        List of EmbeddingResults
    """
    if models is None:
        models = ["bge-small", "bge-base", "e5-small", "e5-base"]
    if precisions is None:
        precisions = ["bf16"]
    if batch_sizes is None:
        batch_sizes = [1, 8, 32]

    results = []

    print("\n" + "=" * 80)
    print("EMBEDDING MODEL BENCHMARKS")
    print("=" * 80)

    for model in models:
        for precision in precisions:
            for batch_size in batch_sizes:
                result = benchmark_embedding(
                    model,
                    precision,
                    batch_size=batch_size,
                    seq_length=seq_length,
                    num_runs=num_runs,
                )
                if result:
                    results.append(result)

    # Print summary table
    if results:
        print_results_table(
            results,
            headers=[
                "Model",
                "Precision",
                "Batch",
                "Dim",
                "Throughput",
                "Latency(ms)",
                "VRAM(GB)",
            ],
            row_formatter=lambda r: [
                r.model,
                r.precision.upper(),
                r.batch_size,
                r.embedding_dim,
                f"{r.throughput:.1f}",
                f"{r.latency_ms:.2f}",
                f"{r.vram_gb:.2f}",
            ],
            title="Embedding Benchmark Results",
            group_by="model",
        )

        # Save results
        save_results(
            results,
            "embedding_benchmark",
            output_path,
            extra_metadata={
                "models": models,
                "precisions": precisions,
                "batch_sizes": batch_sizes,
                "seq_length": seq_length,
                "num_runs": num_runs,
            },
        )

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Embedding Model Benchmark for DGX Spark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default settings
  python -m benchmarks.embedding_benchmark

  # Run specific models
  python -m benchmarks.embedding_benchmark --model bge-small bge-large e5-base

  # Run with specific batch sizes
  python -m benchmarks.embedding_benchmark --batch-size 1 8 32 64

  # Quick mode
  python -m benchmarks.embedding_benchmark --quick
        """,
    )

    parser.add_argument(
        "--model",
        nargs="+",
        choices=list(MODEL_CONFIGS.keys()),
        help="Embedding models to benchmark",
    )
    parser.add_argument(
        "--precision",
        nargs="+",
        choices=["fp16", "bf16"],
        default=["bf16"],
        help="Precisions to test (default: bf16)",
    )
    parser.add_argument(
        "--batch-size",
        nargs="+",
        type=int,
        default=[1, 8, 32],
        help="Batch sizes to test (default: 1, 8, 32)",
    )
    parser.add_argument(
        "--seq-length",
        type=int,
        default=512,
        help="Maximum sequence length (default: 512)",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=10,
        help="Number of benchmark runs (default: 10)",
    )
    parser.add_argument(
        "--output",
        default="results/embedding_benchmark.json",
        help="Output JSON file path",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode with minimal models and runs",
    )

    args = parser.parse_args()

    if args.quick:
        models = args.model or ["bge-small"]
        batch_sizes = [8]
        num_runs = 3
    else:
        models = args.model or ["bge-small", "bge-base", "e5-small", "e5-base"]
        batch_sizes = args.batch_size
        num_runs = args.num_runs

    run_all_benchmarks(
        models=models,
        precisions=args.precision,
        batch_sizes=batch_sizes,
        seq_length=args.seq_length,
        num_runs=num_runs,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
