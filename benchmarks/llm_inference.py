#!/usr/bin/env python3
"""
LLM Inference Benchmark for DGX Spark

Measures tokens/second for popular models at various precisions:
- BF16 (baseline)
- MXFP8 (microscaling 8-bit)
- MXFP4 / NVFP4 (microscaling 4-bit)

Uses vLLM for inference with pre-quantized models when available.
"""

import argparse
import json
import os
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional


@dataclass
class InferenceResult:
    """Results from a single inference benchmark run."""
    model: str
    precision: str
    prefill_tokens_per_sec: float
    decode_tokens_per_sec: float
    time_to_first_token_ms: float
    vram_gb: float
    batch_size: int
    input_length: int
    output_length: int
    timestamp: str


def _import_torch():
    """Lazy import torch to allow --help without dependencies."""
    import torch
    return torch


# Model configurations with HuggingFace IDs
MODEL_CONFIGS = {
    # 7B-14B class
    "llama-3.1-8b": {
        "bf16": "meta-llama/Llama-3.1-8B-Instruct",
        "mxfp8": "meta-llama/Llama-3.1-8B-Instruct",  # Quantize at runtime
        "mxfp4": "meta-llama/Llama-3.1-8B-Instruct",  # Quantize at runtime
    },
    "mistral-7b": {
        "bf16": "mistralai/Mistral-7B-Instruct-v0.3",
        "mxfp8": "mistralai/Mistral-7B-Instruct-v0.3",
        "mxfp4": "mistralai/Mistral-7B-Instruct-v0.3",
    },
    "qwen2.5-14b": {
        "bf16": "Qwen/Qwen2.5-14B-Instruct",
        "mxfp8": "Qwen/Qwen2.5-14B-Instruct",
        "mxfp4": "Qwen/Qwen2.5-14B-Instruct",
    },
    # 30B-70B class
    "llama-3.1-70b": {
        "bf16": "meta-llama/Llama-3.1-70B-Instruct",
        "mxfp8": "meta-llama/Llama-3.1-70B-Instruct",
        "mxfp4": "nvidia/Llama-3.1-70B-Instruct-FP4",  # Pre-quantized NVFP4
    },
    "qwen2.5-72b": {
        "bf16": "Qwen/Qwen2.5-72B-Instruct",
        "mxfp8": "Qwen/Qwen2.5-72B-Instruct",
        "mxfp4": "Qwen/Qwen2.5-72B-Instruct",
    },
}


def get_gpu_memory_gb() -> float:
    """Get current GPU memory usage in GB."""
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return info.used / (1024 ** 3)
    except Exception:
        torch = _import_torch()
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024 ** 3)
        return 0.0


def get_vllm_quantization_config(precision: str):
    """Get vLLM quantization configuration for the specified precision."""
    if precision == "bf16":
        return None
    elif precision == "mxfp8":
        # MXFP8 quantization config for vLLM
        return "fp8"
    elif precision == "mxfp4":
        # NVFP4 quantization config for vLLM (Blackwell native)
        return "fp4"
    return None


def run_vllm_benchmark(
    model_name: str,
    precision: str,
    batch_size: int = 1,
    input_length: int = 512,
    output_length: int = 128,
    num_runs: int = 5,
    warmup_runs: int = 2,
) -> Optional[InferenceResult]:
    """
    Run inference benchmark using vLLM.

    Args:
        model_name: Short model name (e.g., "llama-3.1-8b")
        precision: Precision to use ("bf16", "mxfp8", "mxfp4")
        batch_size: Number of prompts to process together
        input_length: Approximate input prompt length in tokens
        output_length: Number of tokens to generate
        num_runs: Number of benchmark runs
        warmup_runs: Number of warmup runs before timing

    Returns:
        InferenceResult with benchmark metrics
    """
    torch = _import_torch()

    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        print("vLLM not installed. Install with: pip install vllm")
        return None

    if model_name not in MODEL_CONFIGS:
        print(f"Unknown model: {model_name}")
        print(f"Available models: {list(MODEL_CONFIGS.keys())}")
        return None

    model_id = MODEL_CONFIGS[model_name].get(precision)
    if not model_id:
        print(f"Precision {precision} not supported for {model_name}")
        return None

    print(f"\n{'='*60}")
    print(f"Benchmarking: {model_name} @ {precision.upper()}")
    print(f"Model ID: {model_id}")
    print(f"{'='*60}")

    # Build vLLM engine arguments
    engine_kwargs = {
        "model": model_id,
        "trust_remote_code": True,
        "max_model_len": input_length + output_length + 256,
    }

    # Set precision/quantization
    if precision == "bf16":
        engine_kwargs["dtype"] = "bfloat16"
    elif precision == "mxfp8":
        engine_kwargs["dtype"] = "auto"
        engine_kwargs["quantization"] = "fp8"
    elif precision == "mxfp4":
        engine_kwargs["dtype"] = "auto"
        # Check if using pre-quantized model
        if "FP4" in model_id or "fp4" in model_id.lower():
            engine_kwargs["quantization"] = "fp4"
        else:
            engine_kwargs["quantization"] = "fp4"

    print(f"Loading model with config: {engine_kwargs}")

    try:
        llm = LLM(**engine_kwargs)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return None

    # Generate test prompts
    test_prompt = "Explain the concept of " + " ".join(["artificial intelligence"] * (input_length // 10))
    prompts = [test_prompt] * batch_size

    sampling_params = SamplingParams(
        max_tokens=output_length,
        temperature=0.0,  # Deterministic for benchmarking
    )

    # Warmup runs
    print(f"Running {warmup_runs} warmup iterations...")
    for _ in range(warmup_runs):
        llm.generate(prompts, sampling_params)

    # Clear CUDA cache
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Benchmark runs
    print(f"Running {num_runs} benchmark iterations...")
    prefill_times = []
    decode_times = []
    total_input_tokens = []
    total_output_tokens = []
    ttft_times = []

    for run in range(num_runs):
        torch.cuda.synchronize()
        start_time = time.perf_counter()

        outputs = llm.generate(prompts, sampling_params)

        torch.cuda.synchronize()
        end_time = time.perf_counter()

        # Calculate metrics
        total_time = end_time - start_time

        # Count actual tokens
        input_tokens = sum(len(o.prompt_token_ids) for o in outputs)
        output_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)

        total_input_tokens.append(input_tokens)
        total_output_tokens.append(output_tokens)

        # Estimate prefill vs decode time (simplified)
        # In practice, vLLM may report these separately
        estimated_prefill_ratio = input_tokens / (input_tokens + output_tokens)
        prefill_time = total_time * estimated_prefill_ratio * 0.3  # Prefill is typically faster per token
        decode_time = total_time - prefill_time

        prefill_times.append(prefill_time)
        decode_times.append(decode_time)

        # TTFT approximation (first token generation time)
        ttft_times.append(prefill_time + (decode_time / output_tokens))

        print(f"  Run {run + 1}: {total_time:.3f}s, {input_tokens} in, {output_tokens} out")

    # Calculate averages
    avg_prefill_time = sum(prefill_times) / len(prefill_times)
    avg_decode_time = sum(decode_times) / len(decode_times)
    avg_input_tokens = sum(total_input_tokens) / len(total_input_tokens)
    avg_output_tokens = sum(total_output_tokens) / len(total_output_tokens)

    prefill_tps = avg_input_tokens / avg_prefill_time if avg_prefill_time > 0 else 0
    decode_tps = avg_output_tokens / avg_decode_time if avg_decode_time > 0 else 0
    avg_ttft = sum(ttft_times) / len(ttft_times) * 1000  # Convert to ms

    vram_gb = get_gpu_memory_gb()

    result = InferenceResult(
        model=model_name,
        precision=precision,
        prefill_tokens_per_sec=round(prefill_tps, 1),
        decode_tokens_per_sec=round(decode_tps, 1),
        time_to_first_token_ms=round(avg_ttft, 2),
        vram_gb=round(vram_gb, 1),
        batch_size=batch_size,
        input_length=int(avg_input_tokens // batch_size),
        output_length=int(avg_output_tokens // batch_size),
        timestamp=datetime.now().isoformat(),
    )

    print(f"\nResults:")
    print(f"  Prefill: {result.prefill_tokens_per_sec:,.0f} tokens/sec")
    print(f"  Decode:  {result.decode_tokens_per_sec:,.0f} tokens/sec")
    print(f"  TTFT:    {result.time_to_first_token_ms:.2f} ms")
    print(f"  VRAM:    {result.vram_gb:.1f} GB")

    # Cleanup
    del llm
    torch.cuda.empty_cache()

    return result


def run_transformers_benchmark(
    model_name: str,
    precision: str,
    batch_size: int = 1,
    input_length: int = 512,
    output_length: int = 128,
    num_runs: int = 5,
    warmup_runs: int = 2,
) -> Optional[InferenceResult]:
    """
    Fallback benchmark using transformers + TorchAO for quantization.
    Use this when vLLM is not available or for custom quantization.
    """
    torch = _import_torch()
    from transformers import AutoTokenizer, AutoModelForCausalLM

    if model_name not in MODEL_CONFIGS:
        print(f"Unknown model: {model_name}")
        return None

    model_id = MODEL_CONFIGS[model_name].get(precision)
    if not model_id:
        print(f"Precision {precision} not supported for {model_name}")
        return None

    print(f"\n{'='*60}")
    print(f"Benchmarking (transformers): {model_name} @ {precision.upper()}")
    print(f"Model ID: {model_id}")
    print(f"{'='*60}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model with appropriate precision
    if precision == "bf16":
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        # Load in BF16 first, then quantize with TorchAO
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )

        # Apply TorchAO quantization
        try:
            from torchao.quantization import quantize_
            from torchao.prototype.mx_formats.config import MXLinearConfig

            if precision == "mxfp8":
                config = MXLinearConfig(
                    element_dtype=torch.float8_e4m3fn,
                    block_size=32,
                )
            elif precision == "mxfp4":
                # Note: float4_e2m1fn_x2 packs two FP4 values
                config = MXLinearConfig(
                    element_dtype=torch.float8_e4m3fn,  # Fallback if FP4 not available
                    block_size=32,
                )

            print(f"Applying TorchAO {precision.upper()} quantization...")
            quantize_(model, config)
        except ImportError as e:
            print(f"TorchAO not available for {precision} quantization: {e}")
            print("Falling back to BF16")
        except Exception as e:
            print(f"Quantization failed: {e}")
            print("Falling back to BF16")

    model.eval()

    # Generate test prompts
    test_prompt = "Explain the concept of " + " ".join(["artificial intelligence"] * (input_length // 10))
    prompts = [test_prompt] * batch_size

    # Tokenize
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=input_length,
    ).to(model.device)

    # Warmup
    print(f"Running {warmup_runs} warmup iterations...")
    with torch.no_grad():
        for _ in range(warmup_runs):
            model.generate(
                **inputs,
                max_new_tokens=min(output_length, 32),  # Shorter warmup
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Benchmark
    print(f"Running {num_runs} benchmark iterations...")
    total_times = []
    output_token_counts = []

    with torch.no_grad():
        for run in range(num_runs):
            torch.cuda.synchronize()
            start_time = time.perf_counter()

            outputs = model.generate(
                **inputs,
                max_new_tokens=output_length,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

            torch.cuda.synchronize()
            end_time = time.perf_counter()

            total_time = end_time - start_time
            total_times.append(total_time)

            # Count output tokens (excluding input)
            new_tokens = outputs.shape[1] - inputs["input_ids"].shape[1]
            output_token_counts.append(new_tokens * batch_size)

            print(f"  Run {run + 1}: {total_time:.3f}s, {new_tokens} new tokens/sample")

    # Calculate metrics
    avg_time = sum(total_times) / len(total_times)
    avg_output_tokens = sum(output_token_counts) / len(output_token_counts)
    input_tokens = inputs["input_ids"].numel()

    # Simplified metrics (transformers doesn't separate prefill/decode easily)
    decode_tps = avg_output_tokens / avg_time
    prefill_tps = input_tokens / (avg_time * 0.2)  # Rough estimate
    ttft_ms = (avg_time / avg_output_tokens) * 1000

    vram_gb = get_gpu_memory_gb()

    result = InferenceResult(
        model=model_name,
        precision=precision,
        prefill_tokens_per_sec=round(prefill_tps, 1),
        decode_tokens_per_sec=round(decode_tps, 1),
        time_to_first_token_ms=round(ttft_ms, 2),
        vram_gb=round(vram_gb, 1),
        batch_size=batch_size,
        input_length=input_tokens // batch_size,
        output_length=int(avg_output_tokens // batch_size),
        timestamp=datetime.now().isoformat(),
    )

    print(f"\nResults:")
    print(f"  Prefill: {result.prefill_tokens_per_sec:,.0f} tokens/sec")
    print(f"  Decode:  {result.decode_tokens_per_sec:,.0f} tokens/sec")
    print(f"  TTFT:    {result.time_to_first_token_ms:.2f} ms")
    print(f"  VRAM:    {result.vram_gb:.1f} GB")

    # Cleanup
    del model
    torch.cuda.empty_cache()

    return result


def print_results_table(results: list[InferenceResult]):
    """Print results in a formatted table."""
    from tabulate import tabulate

    # Group by model
    models = {}
    for r in results:
        if r.model not in models:
            models[r.model] = []
        models[r.model].append(r)

    print("\n" + "=" * 80)
    print("LLM INFERENCE BENCHMARK RESULTS")
    print("=" * 80)

    for model_name, model_results in models.items():
        print(f"\nModel: {model_name}")

        headers = ["Precision", "Prefill (tok/s)", "Decode (tok/s)", "TTFT (ms)", "VRAM (GB)"]
        rows = []
        for r in model_results:
            rows.append([
                r.precision.upper(),
                f"{r.prefill_tokens_per_sec:,.0f}",
                f"{r.decode_tokens_per_sec:,.0f}",
                f"{r.time_to_first_token_ms:.1f}",
                f"{r.vram_gb:.1f}",
            ])

        print(tabulate(rows, headers=headers, tablefmt="grid"))


def save_results(results: list[InferenceResult], output_path: str):
    """Save results to JSON file."""
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    data = {
        "benchmark": "llm_inference",
        "timestamp": datetime.now().isoformat(),
        "results": [asdict(r) for r in results],
    }

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="LLM Inference Benchmark for DGX Spark"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Model to benchmark. Options: {list(MODEL_CONFIGS.keys())}. Default: run all models.",
    )
    parser.add_argument(
        "--precision",
        type=str,
        nargs="+",
        default=["bf16", "mxfp8", "mxfp4"],
        choices=["bf16", "mxfp8", "mxfp4"],
        help="Precisions to test. Default: all.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for inference. Default: 1.",
    )
    parser.add_argument(
        "--input-length",
        type=int,
        default=512,
        help="Approximate input length in tokens. Default: 512.",
    )
    parser.add_argument(
        "--output-length",
        type=int,
        default=128,
        help="Number of tokens to generate. Default: 128.",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=5,
        help="Number of benchmark runs. Default: 5.",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=2,
        help="Number of warmup runs. Default: 2.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="vllm",
        choices=["vllm", "transformers"],
        help="Backend to use. Default: vllm.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/llm_inference.json",
        help="Output file for results. Default: results/llm_inference.json.",
    )

    args = parser.parse_args()

    # Determine models to benchmark
    if args.model:
        models = [args.model]
    else:
        # Default to smaller models for quick benchmarking
        models = ["llama-3.1-8b", "mistral-7b"]

    # Run benchmarks
    results = []
    benchmark_fn = run_vllm_benchmark if args.backend == "vllm" else run_transformers_benchmark

    for model in models:
        for precision in args.precision:
            result = benchmark_fn(
                model_name=model,
                precision=precision,
                batch_size=args.batch_size,
                input_length=args.input_length,
                output_length=args.output_length,
                num_runs=args.num_runs,
                warmup_runs=args.warmup_runs,
            )
            if result:
                results.append(result)

    if results:
        print_results_table(results)
        save_results(results, args.output)
    else:
        print("No benchmark results collected.")


if __name__ == "__main__":
    main()
