#!/usr/bin/env python3
"""
Vision Language Model (VLM) Benchmark for DGX Spark

Measures performance for vision-language models:
- Image captioning
- Visual Question Answering (VQA)
- OCR/Document understanding

Supports BF16 and FP8 precisions with models:
- Qwen3-VL-8B
- Nemotron-Nano-12B-VL
"""

import argparse
import time
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from typing import Optional

import torch
from PIL import Image

from benchmarks.utils import (
    get_gpu_memory_gb,
    save_results,
    print_results_table,
    cleanup_gpu_memory,
)


@dataclass
class VLMResult:
    """Results from a single VLM benchmark run."""
    model: str
    precision: str
    task: str  # "caption", "vqa", "ocr"
    tokens_per_sec: float
    time_to_first_token_ms: float
    vram_gb: float
    input_image_size: str
    output_tokens: int
    timestamp: str


# Model configurations with HuggingFace IDs
MODEL_CONFIGS = {
    "qwen3-vl-8b": {
        "bf16": "Qwen/Qwen3-VL-8B-Instruct",
        "fp8": "Qwen/Qwen3-VL-8B-Instruct-FP8",
    },
    "nemotron-vl-12b": {
        "bf16": "nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16",
        "fp8": "nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-FP8",
    },
}

# Task prompts for benchmarking
TASK_PROMPTS = {
    "caption": "Describe this image in detail.",
    "vqa": "What objects can you see in this image? List them with their positions.",
    "ocr": "Extract all text visible in this image and format it properly.",
}

# Default generation parameters per task
TASK_MAX_TOKENS = {
    "caption": 256,
    "vqa": 512,
    "ocr": 1024,
}


def create_test_image(width: int = 640, height: int = 480) -> Image.Image:
    """
    Create a test image with various visual elements.

    For actual benchmarking, this generates a synthetic image with
    shapes and patterns that VLMs can describe.
    """
    import random

    image = Image.new("RGB", (width, height), color=(240, 240, 240))

    try:
        from PIL import ImageDraw, ImageFont

        draw = ImageDraw.Draw(image)

        # Draw some shapes
        colors = ["red", "blue", "green", "yellow", "purple"]
        for i in range(5):
            x1 = random.randint(0, width - 100)
            y1 = random.randint(0, height - 100)
            x2 = x1 + random.randint(50, 100)
            y2 = y1 + random.randint(50, 100)
            color = colors[i % len(colors)]

            if i % 2 == 0:
                draw.rectangle([x1, y1, x2, y2], fill=color, outline="black")
            else:
                draw.ellipse([x1, y1, x2, y2], fill=color, outline="black")

        # Add some text for OCR testing
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
        except OSError:
            font = ImageFont.load_default()

        draw.text((50, 50), "DGX Spark Benchmark", fill="black", font=font)
        draw.text((50, 100), "Test Image 2024", fill="navy", font=font)
        draw.text((50, 150), "Vision Language Model", fill="darkgreen", font=font)

    except ImportError:
        # If PIL doesn't have ImageDraw, return plain image
        pass

    return image


def run_vlm_benchmark(
    model_name: str,
    precision: str,
    task: str = "caption",
    num_runs: int = 5,
    warmup_runs: int = 2,
    image_width: int = 640,
    image_height: int = 480,
    max_new_tokens: Optional[int] = None,
) -> Optional[VLMResult]:
    """
    Run VLM benchmark using transformers.

    Args:
        model_name: Short model name (e.g., "qwen3-vl-8b")
        precision: Precision to use ("bf16", "fp8")
        task: Task type ("caption", "vqa", "ocr")
        num_runs: Number of benchmark runs
        warmup_runs: Number of warmup runs before timing
        image_width: Test image width
        image_height: Test image height
        max_new_tokens: Max tokens to generate (default: task-specific)

    Returns:
        VLMResult with benchmark metrics
    """
    if model_name not in MODEL_CONFIGS:
        print(f"Unknown model: {model_name}")
        print(f"Available models: {list(MODEL_CONFIGS.keys())}")
        return None

    model_config = MODEL_CONFIGS[model_name]
    if precision not in model_config:
        print(f"Precision {precision} not available for {model_name}")
        print(f"Available precisions: {list(model_config.keys())}")
        return None

    model_id = model_config[precision]

    if task not in TASK_PROMPTS:
        print(f"Unknown task: {task}")
        print(f"Available tasks: {list(TASK_PROMPTS.keys())}")
        return None

    print(f"\n{'='*60}")
    print(f"Benchmarking: {model_name} @ {precision.upper()}")
    print(f"Task: {task}")
    print(f"Model ID: {model_id}")
    print(f"{'='*60}")

    # Determine max tokens
    if max_new_tokens is None:
        max_new_tokens = TASK_MAX_TOKENS[task]

    # Load model and processor based on model type
    try:
        if "qwen3-vl" in model_name.lower() or "qwen" in model_id.lower():
            return _run_qwen_vlm_benchmark(
                model_id=model_id,
                model_name=model_name,
                precision=precision,
                task=task,
                num_runs=num_runs,
                warmup_runs=warmup_runs,
                image_width=image_width,
                image_height=image_height,
                max_new_tokens=max_new_tokens,
            )
        elif "nemotron" in model_name.lower():
            return _run_nemotron_vlm_benchmark(
                model_id=model_id,
                model_name=model_name,
                precision=precision,
                task=task,
                num_runs=num_runs,
                warmup_runs=warmup_runs,
                image_width=image_width,
                image_height=image_height,
                max_new_tokens=max_new_tokens,
            )
        else:
            return _run_generic_vlm_benchmark(
                model_id=model_id,
                model_name=model_name,
                precision=precision,
                task=task,
                num_runs=num_runs,
                warmup_runs=warmup_runs,
                image_width=image_width,
                image_height=image_height,
                max_new_tokens=max_new_tokens,
            )
    except Exception as e:
        print(f"Error running benchmark: {e}")
        import traceback
        traceback.print_exc()
        return None


def _run_qwen_vlm_benchmark(
    model_id: str,
    model_name: str,
    precision: str,
    task: str,
    num_runs: int,
    warmup_runs: int,
    image_width: int,
    image_height: int,
    max_new_tokens: int,
) -> Optional[VLMResult]:
    """Run benchmark for Qwen3-VL models."""
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

    print("Loading Qwen3-VL model and processor...")

    # Load processor
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

    # Load model with appropriate precision
    model_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto",
    }

    if precision == "bf16":
        model_kwargs["torch_dtype"] = torch.bfloat16
    elif precision == "fp8":
        # FP8 models are pre-quantized
        model_kwargs["torch_dtype"] = torch.float16

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **model_kwargs)
    model.eval()

    # Create test image
    test_image = create_test_image(image_width, image_height)
    prompt = TASK_PROMPTS[task]

    # Prepare messages in Qwen format
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": test_image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    # Process inputs
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text],
        images=[test_image],
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    # Warmup
    print(f"Running {warmup_runs} warmup iterations...")
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model.generate(
                **inputs,
                max_new_tokens=min(max_new_tokens, 64),
                do_sample=False,
            )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Benchmark
    print(f"Running {num_runs} benchmark iterations...")
    total_times = []
    ttft_times = []
    output_token_counts = []

    with torch.no_grad():
        for run in range(num_runs):
            torch.cuda.synchronize()
            start_time = time.perf_counter()

            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

            torch.cuda.synchronize()
            end_time = time.perf_counter()

            total_time = end_time - start_time
            total_times.append(total_time)

            # Calculate output tokens
            input_len = inputs["input_ids"].shape[1]
            output_len = outputs.shape[1] - input_len
            output_token_counts.append(output_len)

            # Estimate TTFT (simplified)
            ttft_times.append(total_time / output_len if output_len > 0 else total_time)

            print(f"  Run {run + 1}: {total_time:.3f}s, {output_len} tokens")

    # Calculate metrics
    avg_time = sum(total_times) / len(total_times)
    avg_output_tokens = sum(output_token_counts) / len(output_token_counts)
    avg_ttft = (sum(ttft_times) / len(ttft_times)) * 1000  # ms

    tokens_per_sec = avg_output_tokens / avg_time if avg_time > 0 else 0
    vram_gb = get_gpu_memory_gb()

    result = VLMResult(
        model=model_name,
        precision=precision,
        task=task,
        tokens_per_sec=round(tokens_per_sec, 1),
        time_to_first_token_ms=round(avg_ttft, 2),
        vram_gb=round(vram_gb, 1),
        input_image_size=f"{image_width}x{image_height}",
        output_tokens=int(avg_output_tokens),
        timestamp=datetime.now().isoformat(),
    )

    _print_vlm_results(result)

    # Cleanup
    del model
    del processor
    cleanup_gpu_memory()

    return result


def _run_nemotron_vlm_benchmark(
    model_id: str,
    model_name: str,
    precision: str,
    task: str,
    num_runs: int,
    warmup_runs: int,
    image_width: int,
    image_height: int,
    max_new_tokens: int,
) -> Optional[VLMResult]:
    """Run benchmark for Nemotron VL models."""
    from transformers import AutoModelForVision2Seq, AutoProcessor

    print("Loading Nemotron VL model and processor...")

    # Load processor
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

    # Load model with appropriate precision
    model_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto",
    }

    if precision == "bf16":
        model_kwargs["torch_dtype"] = torch.bfloat16
    elif precision == "fp8":
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForVision2Seq.from_pretrained(model_id, **model_kwargs)
    model.eval()

    # Create test image
    test_image = create_test_image(image_width, image_height)
    prompt = TASK_PROMPTS[task]

    # Prepare inputs
    inputs = processor(
        text=prompt,
        images=test_image,
        return_tensors="pt",
    ).to(model.device)

    # Warmup
    print(f"Running {warmup_runs} warmup iterations...")
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model.generate(
                **inputs,
                max_new_tokens=min(max_new_tokens, 64),
                do_sample=False,
            )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Benchmark
    print(f"Running {num_runs} benchmark iterations...")
    total_times = []
    ttft_times = []
    output_token_counts = []

    with torch.no_grad():
        for run in range(num_runs):
            torch.cuda.synchronize()
            start_time = time.perf_counter()

            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

            torch.cuda.synchronize()
            end_time = time.perf_counter()

            total_time = end_time - start_time
            total_times.append(total_time)

            # Calculate output tokens
            input_len = inputs.get("input_ids", inputs.get("pixel_values")).shape[1] if "input_ids" in inputs else 0
            output_len = outputs.shape[1] - input_len if input_len > 0 else outputs.shape[1]
            output_token_counts.append(output_len)

            ttft_times.append(total_time / output_len if output_len > 0 else total_time)

            print(f"  Run {run + 1}: {total_time:.3f}s, {output_len} tokens")

    # Calculate metrics
    avg_time = sum(total_times) / len(total_times)
    avg_output_tokens = sum(output_token_counts) / len(output_token_counts)
    avg_ttft = (sum(ttft_times) / len(ttft_times)) * 1000

    tokens_per_sec = avg_output_tokens / avg_time if avg_time > 0 else 0
    vram_gb = get_gpu_memory_gb()

    result = VLMResult(
        model=model_name,
        precision=precision,
        task=task,
        tokens_per_sec=round(tokens_per_sec, 1),
        time_to_first_token_ms=round(avg_ttft, 2),
        vram_gb=round(vram_gb, 1),
        input_image_size=f"{image_width}x{image_height}",
        output_tokens=int(avg_output_tokens),
        timestamp=datetime.now().isoformat(),
    )

    _print_vlm_results(result)

    # Cleanup
    del model
    del processor
    cleanup_gpu_memory()

    return result


def _run_generic_vlm_benchmark(
    model_id: str,
    model_name: str,
    precision: str,
    task: str,
    num_runs: int,
    warmup_runs: int,
    image_width: int,
    image_height: int,
    max_new_tokens: int,
) -> Optional[VLMResult]:
    """Run benchmark for generic VLM models using AutoModel."""
    from transformers import AutoModelForVision2Seq, AutoProcessor

    print("Loading model and processor...")

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

    model_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto",
    }

    if precision == "bf16":
        model_kwargs["torch_dtype"] = torch.bfloat16
    else:
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForVision2Seq.from_pretrained(model_id, **model_kwargs)
    model.eval()

    test_image = create_test_image(image_width, image_height)
    prompt = TASK_PROMPTS[task]

    inputs = processor(
        text=prompt,
        images=test_image,
        return_tensors="pt",
    ).to(model.device)

    # Warmup
    print(f"Running {warmup_runs} warmup iterations...")
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model.generate(
                **inputs,
                max_new_tokens=min(max_new_tokens, 64),
                do_sample=False,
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
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

            torch.cuda.synchronize()
            end_time = time.perf_counter()

            total_time = end_time - start_time
            total_times.append(total_time)
            output_token_counts.append(outputs.shape[1])

            print(f"  Run {run + 1}: {total_time:.3f}s")

    avg_time = sum(total_times) / len(total_times)
    avg_output_tokens = sum(output_token_counts) / len(output_token_counts)

    tokens_per_sec = avg_output_tokens / avg_time if avg_time > 0 else 0
    vram_gb = get_gpu_memory_gb()

    result = VLMResult(
        model=model_name,
        precision=precision,
        task=task,
        tokens_per_sec=round(tokens_per_sec, 1),
        time_to_first_token_ms=round((avg_time / avg_output_tokens) * 1000, 2),
        vram_gb=round(vram_gb, 1),
        input_image_size=f"{image_width}x{image_height}",
        output_tokens=int(avg_output_tokens),
        timestamp=datetime.now().isoformat(),
    )

    _print_vlm_results(result)

    del model
    del processor
    cleanup_gpu_memory()

    return result


def _print_vlm_results(result: VLMResult) -> None:
    """Print VLM benchmark results."""
    print(f"\nResults:")
    print(f"  Tokens/sec: {result.tokens_per_sec:,.1f}")
    print(f"  TTFT:       {result.time_to_first_token_ms:.2f} ms")
    print(f"  VRAM:       {result.vram_gb:.1f} GB")
    print(f"  Output:     {result.output_tokens} tokens")


def _format_vlm_result_row(r: VLMResult) -> list:
    """Format a single result for table display."""
    return [
        r.precision.upper(),
        r.task,
        f"{r.tokens_per_sec:,.1f}",
        f"{r.time_to_first_token_ms:.1f}",
        f"{r.vram_gb:.1f}",
        r.input_image_size,
    ]


VLM_TABLE_HEADERS = ["Precision", "Task", "Tokens/sec", "TTFT (ms)", "VRAM (GB)", "Image Size"]


def main():
    parser = argparse.ArgumentParser(
        description="Vision Language Model Benchmark for DGX Spark"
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
        default=["bf16", "fp8"],
        choices=["bf16", "fp8"],
        help="Precisions to test. Default: all.",
    )
    parser.add_argument(
        "--task",
        type=str,
        nargs="+",
        default=["caption"],
        choices=["caption", "vqa", "ocr"],
        help="Tasks to benchmark. Default: caption.",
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
        "--image-width",
        type=int,
        default=640,
        help="Test image width. Default: 640.",
    )
    parser.add_argument(
        "--image-height",
        type=int,
        default=480,
        help="Test image height. Default: 480.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Max tokens to generate. Default: task-specific.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/vlm_benchmark.json",
        help="Output file for results. Default: results/vlm_benchmark.json.",
    )

    args = parser.parse_args()

    # Determine models to benchmark
    if args.model:
        models = [args.model]
    else:
        models = list(MODEL_CONFIGS.keys())

    # Run benchmarks
    results = []

    for model in models:
        for precision in args.precision:
            # Check if precision is available for this model
            if precision not in MODEL_CONFIGS.get(model, {}):
                print(f"Skipping {model} @ {precision} (not available)")
                continue

            for task in args.task:
                result = run_vlm_benchmark(
                    model_name=model,
                    precision=precision,
                    task=task,
                    num_runs=args.num_runs,
                    warmup_runs=args.warmup_runs,
                    image_width=args.image_width,
                    image_height=args.image_height,
                    max_new_tokens=args.max_tokens,
                )
                if result:
                    results.append(result)

    if results:
        print_results_table(
            results,
            headers=VLM_TABLE_HEADERS,
            row_formatter=_format_vlm_result_row,
            title="VLM BENCHMARK RESULTS",
            group_by="model"
        )
        save_results(results, "vlm_benchmark", args.output)
    else:
        print("No benchmark results collected.")


if __name__ == "__main__":
    main()
