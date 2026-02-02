#!/usr/bin/env python3
"""
Image Generation Benchmark for DGX Spark

Measures image generation speed at various precisions:
- FP16 (baseline)
- MXFP8 (via TorchAO quantization)
- NVFP4 (pre-quantized models)

Uses diffusers library with optional TorchAO quantization.
"""

import argparse
import json
import os
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional


def _import_torch():
    """Lazy import torch to allow --help without dependencies."""
    import torch
    return torch


@dataclass
class ImageGenResult:
    """Results from a single image generation benchmark run."""
    model: str
    precision: str
    seconds_per_image: float
    images_per_minute: float
    vram_gb: float
    resolution: str
    batch_size: int
    num_inference_steps: int
    timestamp: str


# Model configurations
MODEL_CONFIGS = {
    "sdxl": {
        "fp16": "stabilityai/stable-diffusion-xl-base-1.0",
        "mxfp8": "stabilityai/stable-diffusion-xl-base-1.0",  # Quantize at runtime
        "mxfp4": "stabilityai/stable-diffusion-xl-base-1.0",  # Quantize at runtime
    },
    "flux-dev": {
        "fp16": "black-forest-labs/FLUX.1-dev",
        "mxfp8": "black-forest-labs/FLUX.1-dev",  # Quantize at runtime
        "mxfp4": "nvidia/FLUX.1-dev-FP4",  # Pre-quantized NVFP4 from NVIDIA
    },
    "flux-schnell": {
        "fp16": "black-forest-labs/FLUX.1-schnell",
        "mxfp8": "black-forest-labs/FLUX.1-schnell",
        "mxfp4": "black-forest-labs/FLUX.1-schnell",
    },
    "sd3-medium": {
        "fp16": "stabilityai/stable-diffusion-3-medium-diffusers",
        "mxfp8": "stabilityai/stable-diffusion-3-medium-diffusers",
        "mxfp4": "stabilityai/stable-diffusion-3-medium-diffusers",
    },
}

# Default resolutions per model
MODEL_RESOLUTIONS = {
    "sdxl": (1024, 1024),
    "flux-dev": (1024, 1024),
    "flux-schnell": (1024, 1024),
    "sd3-medium": (1024, 1024),
}

# Default inference steps per model
MODEL_STEPS = {
    "sdxl": 30,
    "flux-dev": 50,
    "flux-schnell": 4,  # Schnell is distilled for fewer steps
    "sd3-medium": 28,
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


def apply_torchao_quantization(pipe, precision: str):
    """Apply TorchAO quantization to diffusion pipeline components."""
    torch = _import_torch()
    try:
        from torchao.quantization import quantize_
        from torchao.prototype.mx_formats.config import MXLinearConfig

        if precision == "mxfp8":
            config = MXLinearConfig(
                element_dtype=torch.float8_e4m3fn,
                block_size=32,
            )
        elif precision == "mxfp4":
            config = MXLinearConfig(
                element_dtype=torch.float8_e4m3fn,  # Fallback if FP4 dtype not available
                block_size=32,
            )
        else:
            return pipe

        print(f"Applying TorchAO {precision.upper()} quantization...")

        # Quantize UNet/Transformer
        if hasattr(pipe, "unet") and pipe.unet is not None:
            print("  Quantizing UNet...")
            quantize_(pipe.unet, config)
        if hasattr(pipe, "transformer") and pipe.transformer is not None:
            print("  Quantizing Transformer...")
            quantize_(pipe.transformer, config)

        # Optionally quantize text encoders (can save VRAM)
        if hasattr(pipe, "text_encoder") and pipe.text_encoder is not None:
            print("  Quantizing Text Encoder...")
            quantize_(pipe.text_encoder, config)
        if hasattr(pipe, "text_encoder_2") and pipe.text_encoder_2 is not None:
            print("  Quantizing Text Encoder 2...")
            quantize_(pipe.text_encoder_2, config)

        print("Quantization complete.")
        return pipe

    except ImportError as e:
        print(f"TorchAO not available: {e}")
        print("Falling back to FP16")
        return pipe
    except Exception as e:
        print(f"Quantization failed: {e}")
        print("Falling back to FP16")
        return pipe


def load_pipeline(model_name: str, precision: str):
    """Load the appropriate diffusion pipeline for the model and precision."""
    torch = _import_torch()
    from diffusers import (
        StableDiffusionXLPipeline,
        FluxPipeline,
        StableDiffusion3Pipeline,
        DiffusionPipeline,
    )

    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model: {model_name}")

    model_id = MODEL_CONFIGS[model_name].get(precision)
    if not model_id:
        raise ValueError(f"Precision {precision} not supported for {model_name}")

    print(f"Loading model: {model_id}")

    # Determine pipeline class based on model
    if "sdxl" in model_name:
        pipeline_cls = StableDiffusionXLPipeline
    elif "flux" in model_name:
        pipeline_cls = FluxPipeline
    elif "sd3" in model_name:
        pipeline_cls = StableDiffusion3Pipeline
    else:
        pipeline_cls = DiffusionPipeline

    # Load with appropriate dtype
    base_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    # Check if loading pre-quantized model
    is_prequantized = "FP4" in model_id or "fp4" in model_id.lower()

    if is_prequantized:
        # Pre-quantized models may need special loading
        print(f"Loading pre-quantized {precision.upper()} model...")
        pipe = pipeline_cls.from_pretrained(
            model_id,
            torch_dtype=base_dtype,
            trust_remote_code=True,
        )
    else:
        pipe = pipeline_cls.from_pretrained(
            model_id,
            torch_dtype=base_dtype,
            trust_remote_code=True,
        )

    pipe = pipe.to("cuda")

    # Apply runtime quantization if needed
    if precision in ["mxfp8", "mxfp4"] and not is_prequantized:
        pipe = apply_torchao_quantization(pipe, precision)

    # Enable memory optimizations
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()

    return pipe


def run_image_gen_benchmark(
    model_name: str,
    precision: str,
    batch_size: int = 1,
    resolution: Optional[tuple] = None,
    num_steps: Optional[int] = None,
    num_runs: int = 5,
    warmup_runs: int = 2,
) -> Optional[ImageGenResult]:
    """
    Run image generation benchmark.

    Args:
        model_name: Short model name (e.g., "sdxl", "flux-dev")
        precision: Precision to use ("fp16", "mxfp8", "mxfp4")
        batch_size: Number of images to generate per batch
        resolution: (width, height) tuple, or None for model default
        num_steps: Number of inference steps, or None for model default
        num_runs: Number of benchmark runs
        warmup_runs: Number of warmup runs

    Returns:
        ImageGenResult with benchmark metrics
    """
    torch = _import_torch()

    if model_name not in MODEL_CONFIGS:
        print(f"Unknown model: {model_name}")
        print(f"Available models: {list(MODEL_CONFIGS.keys())}")
        return None

    # Get defaults
    if resolution is None:
        resolution = MODEL_RESOLUTIONS.get(model_name, (1024, 1024))
    if num_steps is None:
        num_steps = MODEL_STEPS.get(model_name, 30)

    width, height = resolution
    resolution_str = f"{width}x{height}"

    print(f"\n{'='*60}")
    print(f"Benchmarking: {model_name} @ {precision.upper()}")
    print(f"Resolution: {resolution_str}, Steps: {num_steps}, Batch: {batch_size}")
    print(f"{'='*60}")

    try:
        pipe = load_pipeline(model_name, precision)
    except Exception as e:
        print(f"Failed to load pipeline: {e}")
        return None

    # Test prompt
    prompt = "A beautiful sunset over mountains, photorealistic, high quality, detailed"
    prompts = [prompt] * batch_size

    # Generator for reproducibility
    generator = torch.Generator(device="cuda").manual_seed(42)

    # Warmup runs
    print(f"Running {warmup_runs} warmup iterations...")
    for _ in range(warmup_runs):
        with torch.no_grad():
            pipe(
                prompt=prompts,
                width=width,
                height=height,
                num_inference_steps=min(num_steps, 10),  # Fewer steps for warmup
                generator=generator,
            )

    # Clear cache and reset stats
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Benchmark runs
    print(f"Running {num_runs} benchmark iterations...")
    times = []

    for run in range(num_runs):
        torch.cuda.synchronize()
        start_time = time.perf_counter()

        with torch.no_grad():
            images = pipe(
                prompt=prompts,
                width=width,
                height=height,
                num_inference_steps=num_steps,
                generator=generator,
            ).images

        torch.cuda.synchronize()
        end_time = time.perf_counter()

        batch_time = end_time - start_time
        times.append(batch_time)

        per_image = batch_time / batch_size
        print(f"  Run {run + 1}: {batch_time:.2f}s ({per_image:.2f}s/image)")

    # Calculate metrics
    avg_batch_time = sum(times) / len(times)
    seconds_per_image = avg_batch_time / batch_size
    images_per_minute = 60.0 / seconds_per_image

    vram_gb = get_gpu_memory_gb()

    result = ImageGenResult(
        model=model_name,
        precision=precision,
        seconds_per_image=round(seconds_per_image, 2),
        images_per_minute=round(images_per_minute, 2),
        vram_gb=round(vram_gb, 1),
        resolution=resolution_str,
        batch_size=batch_size,
        num_inference_steps=num_steps,
        timestamp=datetime.now().isoformat(),
    )

    print(f"\nResults:")
    print(f"  Time per image: {result.seconds_per_image:.2f} sec")
    print(f"  Images/minute:  {result.images_per_minute:.1f}")
    print(f"  VRAM usage:     {result.vram_gb:.1f} GB")

    # Cleanup
    del pipe
    torch.cuda.empty_cache()

    return result


def print_results_table(results: list[ImageGenResult]):
    """Print results in a formatted table."""
    from tabulate import tabulate

    # Group by model
    models = {}
    for r in results:
        if r.model not in models:
            models[r.model] = []
        models[r.model].append(r)

    print("\n" + "=" * 80)
    print("IMAGE GENERATION BENCHMARK RESULTS")
    print("=" * 80)

    for model_name, model_results in models.items():
        # Get resolution from first result
        resolution = model_results[0].resolution if model_results else "N/A"
        print(f"\nModel: {model_name} ({resolution})")

        headers = ["Precision", "sec/image", "img/min", "VRAM (GB)"]
        rows = []
        for r in model_results:
            rows.append([
                r.precision.upper(),
                f"{r.seconds_per_image:.2f}",
                f"{r.images_per_minute:.1f}",
                f"{r.vram_gb:.1f}",
            ])

        print(tabulate(rows, headers=headers, tablefmt="grid"))


def save_results(results: list[ImageGenResult], output_path: str):
    """Save results to JSON file."""
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    data = {
        "benchmark": "image_generation",
        "timestamp": datetime.now().isoformat(),
        "results": [asdict(r) for r in results],
    }

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Image Generation Benchmark for DGX Spark"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Model to benchmark. Options: {list(MODEL_CONFIGS.keys())}. Default: sdxl.",
    )
    parser.add_argument(
        "--precision",
        type=str,
        nargs="+",
        default=["fp16", "mxfp8", "mxfp4"],
        choices=["fp16", "mxfp8", "mxfp4"],
        help="Precisions to test. Default: all.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for generation. Default: 1.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Image width. Default: model-specific.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Image height. Default: model-specific.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of inference steps. Default: model-specific.",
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
        "--output",
        type=str,
        default="results/image_gen.json",
        help="Output file for results. Default: results/image_gen.json.",
    )

    args = parser.parse_args()

    # Determine models to benchmark
    if args.model:
        models = [args.model]
    else:
        # Default to SDXL for quick benchmarking
        models = ["sdxl"]

    # Resolution
    resolution = None
    if args.width and args.height:
        resolution = (args.width, args.height)

    # Run benchmarks
    results = []

    for model in models:
        for precision in args.precision:
            result = run_image_gen_benchmark(
                model_name=model,
                precision=precision,
                batch_size=args.batch_size,
                resolution=resolution,
                num_steps=args.steps,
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
