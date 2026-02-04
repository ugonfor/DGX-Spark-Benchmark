#!/usr/bin/env python3
"""
Visualization tools for DGX Spark Benchmark results.

Generates charts and graphs from benchmark JSON files.
Requires: matplotlib, plotly (optional)
"""

import argparse
import json
from pathlib import Path
from typing import Optional


def load_results(results_dir: str) -> dict:
    """Load all benchmark results from a directory."""
    results = {}
    results_path = Path(results_dir)

    if not results_path.exists():
        print(f"Results directory not found: {results_dir}")
        return results

    for json_file in results_path.glob("*.json"):
        if json_file.name == "all_results.json":
            continue  # Skip combined file
        try:
            with open(json_file) as f:
                data = json.load(f)
                results[json_file.stem] = data
        except Exception as e:
            print(f"Warning: Could not load {json_file}: {e}")

    return results


def plot_llm_results(results: list, output_path: Optional[str] = None):
    """Generate LLM benchmark visualization."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed. Run: pip install matplotlib")
        return

    if not results:
        print("No LLM results to visualize")
        return

    # Group by model
    models = {}
    for r in results:
        model = r.get("model", "unknown")
        if model not in models:
            models[model] = []
        models[model].append(r)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 1: Decode tokens/sec by model and precision
    ax1 = axes[0]
    model_names = list(models.keys())
    x = range(len(model_names))
    width = 0.35

    bf16_vals = []
    fp8_vals = []

    for model in model_names:
        model_results = models[model]
        bf16 = next((r.get("decode_tokens_per_sec", 0) for r in model_results
                     if r.get("precision", "").lower() in ["bf16", "fp16"]), 0)
        fp8 = next((r.get("decode_tokens_per_sec", 0) for r in model_results
                    if "fp8" in r.get("precision", "").lower() or
                    "mxfp8" in r.get("precision", "").lower()), 0)
        bf16_vals.append(bf16)
        fp8_vals.append(fp8)

    bars1 = ax1.bar([i - width/2 for i in x], bf16_vals, width, label='BF16')
    bars2 = ax1.bar([i + width/2 for i in x], fp8_vals, width, label='FP8')

    ax1.set_ylabel('Tokens/sec')
    ax1.set_title('LLM Decode Performance')
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    # Add value labels
    for bar in bars1 + bars2:
        height = bar.get_height()
        if height > 0:
            ax1.annotate(f'{height:.0f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)

    # Plot 2: VRAM usage
    ax2 = axes[1]
    vram_bf16 = []
    vram_fp8 = []

    for model in model_names:
        model_results = models[model]
        bf16 = next((r.get("vram_gb", 0) for r in model_results
                     if r.get("precision", "").lower() in ["bf16", "fp16"]), 0)
        fp8 = next((r.get("vram_gb", 0) for r in model_results
                    if "fp8" in r.get("precision", "").lower()), 0)
        vram_bf16.append(bf16)
        vram_fp8.append(fp8)

    bars1 = ax2.bar([i - width/2 for i in x], vram_bf16, width, label='BF16')
    bars2 = ax2.bar([i + width/2 for i in x], vram_fp8, width, label='FP8')

    ax2.set_ylabel('VRAM (GB)')
    ax2.set_title('GPU Memory Usage')
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved LLM chart to: {output_path}")
    else:
        plt.show()

    plt.close()


def plot_fp8_results(results: list, output_path: Optional[str] = None):
    """Generate FP8 benchmark visualization."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed. Run: pip install matplotlib")
        return

    if not results:
        print("No FP8 results to visualize")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Filter for scaled results
    scaled_results = [r for r in results if r.get("test_type") == "fp8_scaled"]

    if scaled_results:
        ax1 = axes[0]
        operations = [r.get("operation", "unknown") for r in scaled_results]
        speedups = [r.get("speedup", 1.0) for r in scaled_results]

        bars = ax1.barh(operations, speedups, color='steelblue')
        ax1.axvline(x=1.0, color='red', linestyle='--', label='1x (baseline)')
        ax1.set_xlabel('Speedup (x)')
        ax1.set_title('FP8 Speedup by Operation')
        ax1.legend()
        ax1.grid(axis='x', alpha=0.3)

        # Add value labels
        for bar, speedup in zip(bars, speedups):
            ax1.annotate(f'{speedup:.2f}x',
                        xy=(bar.get_width(), bar.get_y() + bar.get_height()/2),
                        xytext=(3, 0), textcoords="offset points",
                        ha='left', va='center', fontsize=9)

    # Plot 2: TFLOPS comparison
    ax2 = axes[1]
    if scaled_results:
        operations = [r.get("operation", "unknown")[:15] for r in scaled_results]
        tflops_base = [r.get("tflops_baseline", 0) for r in scaled_results]
        tflops_quant = [r.get("tflops_quantized", 0) for r in scaled_results]

        x = range(len(operations))
        width = 0.35

        ax2.bar([i - width/2 for i in x], tflops_base, width, label='BF16')
        ax2.bar([i + width/2 for i in x], tflops_quant, width, label='FP8')

        ax2.set_ylabel('TFLOPS')
        ax2.set_title('Compute Performance')
        ax2.set_xticks(x)
        ax2.set_xticklabels(operations, rotation=45, ha='right')
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved FP8 chart to: {output_path}")
    else:
        plt.show()

    plt.close()


def plot_image_gen_results(results: list, output_path: Optional[str] = None):
    """Generate image generation benchmark visualization."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed. Run: pip install matplotlib")
        return

    if not results:
        print("No image generation results to visualize")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    # Group by model
    models = {}
    for r in results:
        model = r.get("model", "unknown")
        if model not in models:
            models[model] = []
        models[model].append(r)

    model_names = list(models.keys())
    x = range(len(model_names))

    img_per_min = []
    for model in model_names:
        model_results = models[model]
        avg = sum(r.get("images_per_minute", 0) for r in model_results) / len(model_results)
        img_per_min.append(avg)

    bars = ax.bar(x, img_per_min, color='forestgreen')

    ax.set_ylabel('Images per Minute')
    ax.set_title('Image Generation Performance')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)

    # Add value labels
    for bar, val in zip(bars, img_per_min):
        ax.annotate(f'{val:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved image gen chart to: {output_path}")
    else:
        plt.show()

    plt.close()


def plot_embedding_results(results: list, output_path: Optional[str] = None):
    """Generate embedding benchmark visualization."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed. Run: pip install matplotlib")
        return

    if not results:
        print("No embedding results to visualize")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Group by model
    models = {}
    for r in results:
        model = r.get("model", "unknown")
        if model not in models:
            models[model] = []
        models[model].append(r)

    # Plot 1: Throughput by batch size
    ax1 = axes[0]

    for model_name, model_results in models.items():
        batch_sizes = [r.get("batch_size", 0) for r in model_results]
        throughputs = [r.get("throughput", 0) for r in model_results]
        # Sort by batch size
        sorted_data = sorted(zip(batch_sizes, throughputs))
        batch_sizes, throughputs = zip(*sorted_data) if sorted_data else ([], [])
        ax1.plot(batch_sizes, throughputs, marker='o', label=model_name)

    ax1.set_xlabel('Batch Size')
    ax1.set_ylabel('Throughput (samples/sec)')
    ax1.set_title('Embedding Throughput by Batch Size')
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Plot 2: Latency comparison
    ax2 = axes[1]
    model_names = list(models.keys())
    latencies = []
    for model in model_names:
        # Get batch=8 latency
        model_results = models[model]
        lat = next((r.get("latency_ms", 0) for r in model_results
                    if r.get("batch_size") == 8), 0)
        if lat == 0:
            lat = model_results[0].get("latency_ms", 0) if model_results else 0
        latencies.append(lat)

    x = range(len(model_names))
    ax2.bar(x, latencies, color='coral')

    ax2.set_ylabel('Latency (ms)')
    ax2.set_title('Embedding Latency (batch=8)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names, rotation=45, ha='right')
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved embedding chart to: {output_path}")
    else:
        plt.show()

    plt.close()


def generate_all_charts(
    results_dir: str = "results",
    output_dir: Optional[str] = None
):
    """Generate all available charts from benchmark results."""
    results = load_results(results_dir)

    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
    else:
        output_path = None

    print("\n" + "=" * 60)
    print("Generating Visualization Charts")
    print("=" * 60)

    # LLM results
    if "llm_inference" in results:
        llm_output = str(output_path / "llm_performance.png") if output_path else None
        plot_llm_results(results["llm_inference"].get("results", []), llm_output)

    # FP8 results
    if "fp8_benchmark" in results:
        fp8_output = str(output_path / "fp8_performance.png") if output_path else None
        plot_fp8_results(results["fp8_benchmark"].get("results", []), fp8_output)

    # Image gen results
    if "image_gen" in results:
        img_output = str(output_path / "image_gen_performance.png") if output_path else None
        plot_image_gen_results(results["image_gen"].get("results", []), img_output)

    # Embedding results
    if "embedding_benchmark" in results:
        emb_output = str(output_path / "embedding_performance.png") if output_path else None
        plot_embedding_results(
            results["embedding_benchmark"].get("results", []), emb_output
        )

    print("\nDone generating charts!")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize DGX Spark Benchmark results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate charts from default results directory
  python -m tools.visualize

  # Save charts to output directory
  python -m tools.visualize --output charts/

  # Use custom results directory
  python -m tools.visualize --results custom_results/ --output charts/
        """,
    )

    parser.add_argument(
        "--results",
        default="results",
        help="Results directory path (default: results)",
    )
    parser.add_argument(
        "--output",
        help="Output directory for charts (if not specified, displays interactively)",
    )
    parser.add_argument(
        "--type",
        choices=["llm", "fp8", "image", "embedding", "all"],
        default="all",
        help="Type of chart to generate (default: all)",
    )

    args = parser.parse_args()

    if args.type == "all":
        generate_all_charts(args.results, args.output)
    else:
        results = load_results(args.results)
        output_path = Path(args.output) if args.output else None

        if output_path:
            output_path.mkdir(parents=True, exist_ok=True)

        if args.type == "llm" and "llm_inference" in results:
            out = str(output_path / "llm_performance.png") if output_path else None
            plot_llm_results(results["llm_inference"].get("results", []), out)
        elif args.type == "fp8" and "fp8_benchmark" in results:
            out = str(output_path / "fp8_performance.png") if output_path else None
            plot_fp8_results(results["fp8_benchmark"].get("results", []), out)
        elif args.type == "image" and "image_gen" in results:
            out = str(output_path / "image_gen_performance.png") if output_path else None
            plot_image_gen_results(results["image_gen"].get("results", []), out)
        elif args.type == "embedding" and "embedding_benchmark" in results:
            out = str(output_path / "embedding_performance.png") if output_path else None
            plot_embedding_results(
                results["embedding_benchmark"].get("results", []), out
            )


if __name__ == "__main__":
    main()
