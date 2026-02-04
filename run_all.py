#!/usr/bin/env python3
"""
DGX Spark Benchmark Suite - Run All Benchmarks

This script runs all benchmarks and generates a comprehensive report.
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def get_system_info() -> dict:
    """Gather system information for the benchmark report."""
    import torch

    info = {
        "timestamp": datetime.now().isoformat(),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }

    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        info["gpu_count"] = torch.cuda.device_count()
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_total_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1
        )

        # Try to get more details via pynvml
        try:
            import pynvml
            pynvml.nvmlInit()
            pynvml.nvmlDeviceGetHandleByIndex(0)
            info["driver_version"] = pynvml.nvmlSystemGetDriverVersion()
            info["gpu_compute_capability"] = ".".join(
                str(x) for x in torch.cuda.get_device_capability(0)
            )
        except Exception:
            pass

    return info


def run_benchmark(script_path: str, args: list) -> bool:
    """Run a benchmark script and return success status."""
    cmd = [sys.executable, script_path] + args
    print(f"\nRunning: {' '.join(cmd)}")
    print("-" * 60)

    try:
        result = subprocess.run(cmd, check=True)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"Benchmark failed with exit code {e.returncode}")
        return False
    except Exception as e:
        print(f"Error running benchmark: {e}")
        return False


def load_results(results_dir: str) -> dict:
    """Load all benchmark results from JSON files."""
    results = {}
    results_path = Path(results_dir)

    if not results_path.exists():
        return results

    for json_file in results_path.glob("*.json"):
        try:
            with open(json_file) as f:
                data = json.load(f)
                results[json_file.stem] = data
        except Exception as e:
            print(f"Warning: Could not load {json_file}: {e}")

    return results


def format_llm_results(results: list) -> str:
    """Format LLM inference results as a table."""
    if not results:
        return "No results available.\n"

    # Group by model
    models = {}
    for r in results:
        model = r.get("model", "unknown")
        if model not in models:
            models[model] = []
        models[model].append(r)

    output = []
    for model_name, model_results in models.items():
        output.append(f"\nModel: {model_name}")
        output.append(f"{'Precision':<10} | {'Prefill (tok/s)':<16} | {'Decode (tok/s)':<15} | {'TTFT':<8} | {'VRAM':<8}")
        output.append("-" * 70)

        for r in model_results:
            precision = r.get("precision", "").upper()
            prefill = f"{r.get('prefill_tokens_per_sec', 0):,.0f}"
            decode = f"{r.get('decode_tokens_per_sec', 0):,.0f}"
            ttft = f"{r.get('time_to_first_token_ms', 0):.2f}ms"
            vram = f"{r.get('vram_gb', 0):.1f}GB"
            output.append(f"{precision:<10} | {prefill:<16} | {decode:<15} | {ttft:<8} | {vram:<8}")

    return "\n".join(output)


def format_image_gen_results(results: list) -> str:
    """Format image generation results as a table."""
    if not results:
        return "No results available.\n"

    # Group by model
    models = {}
    for r in results:
        model = r.get("model", "unknown")
        if model not in models:
            models[model] = []
        models[model].append(r)

    output = []
    for model_name, model_results in models.items():
        resolution = model_results[0].get("resolution", "N/A") if model_results else "N/A"
        output.append(f"\nModel: {model_name} ({resolution})")
        output.append(f"{'Precision':<10} | {'sec/image':<12} | {'img/min':<10} | {'VRAM':<8}")
        output.append("-" * 50)

        for r in model_results:
            precision = r.get("precision", "").upper()
            sec_per = f"{r.get('seconds_per_image', 0):.2f}"
            img_min = f"{r.get('images_per_minute', 0):.1f}"
            vram = f"{r.get('vram_gb', 0):.1f}GB"
            output.append(f"{precision:<10} | {sec_per:<12} | {img_min:<10} | {vram:<8}")

    return "\n".join(output)


def format_finetune_results(results: list) -> str:
    """Format fine-tuning results as a table."""
    if not results:
        return "No results available.\n"

    # Group by model and method
    groups = {}
    for r in results:
        model = r.get("model", "unknown")
        method = r.get("method", "").upper()
        key = f"{model} ({method})"
        if key not in groups:
            groups[key] = []
        groups[key].append(r)

    output = []
    for group_name, group_results in groups.items():
        batch = group_results[0].get("batch_size", 0) if group_results else 0
        output.append(f"\nModel: {group_name}, batch={batch}")
        output.append(f"{'Precision':<10} | {'samples/sec':<12} | {'Peak VRAM':<10}")
        output.append("-" * 40)

        for r in group_results:
            precision = r.get("precision", "").upper()
            sps = f"{r.get('samples_per_second', 0):.2f}"
            vram = f"{r.get('peak_vram_gb', 0):.1f}GB"
            output.append(f"{precision:<10} | {sps:<12} | {vram:<10}")

    return "\n".join(output)


def format_vlm_results(results: list) -> str:
    """Format VLM benchmark results as a table."""
    if not results:
        return "No results available.\n"

    # Group by model
    models = {}
    for r in results:
        model = r.get("model", "unknown")
        if model not in models:
            models[model] = []
        models[model].append(r)

    output = []
    for model_name, model_results in models.items():
        output.append(f"\nModel: {model_name}")
        output.append(f"{'Precision':<10} | {'Task':<10} | {'tok/s':<10} | {'TTFT':<10} | {'VRAM':<8}")
        output.append("-" * 60)

        for r in model_results:
            precision = r.get("precision", "").upper()
            task = r.get("task", "")
            tps = f"{r.get('tokens_per_sec', 0):,.1f}"
            ttft = f"{r.get('time_to_first_token_ms', 0):.2f}ms"
            vram = f"{r.get('vram_gb', 0):.1f}GB"
            output.append(f"{precision:<10} | {task:<10} | {tps:<10} | {ttft:<10} | {vram:<8}")

    return "\n".join(output)


def format_embedding_results(results: list) -> str:
    """Format embedding benchmark results as a table."""
    if not results:
        return "No results available.\n"

    # Group by model
    models = {}
    for r in results:
        model = r.get("model", "unknown")
        if model not in models:
            models[model] = []
        models[model].append(r)

    output = []
    for model_name, model_results in models.items():
        output.append(f"\nModel: {model_name}")
        output.append(f"{'Batch':<8} | {'Dim':<8} | {'Throughput':<12} | {'Latency(ms)':<12} | {'VRAM':<8}")
        output.append("-" * 60)

        for r in sorted(model_results, key=lambda x: x.get("batch_size", 0)):
            batch = str(r.get("batch_size", 0))
            dim = str(r.get("embedding_dim", 0))
            throughput = f"{r.get('throughput', 0):.1f}"
            latency = f"{r.get('latency_ms', 0):.2f}"
            vram = f"{r.get('vram_gb', 0):.1f}GB"
            output.append(f"{batch:<8} | {dim:<8} | {throughput:<12} | {latency:<12} | {vram:<8}")

    return "\n".join(output)


def format_audio_results(results: list) -> str:
    """Format audio benchmark results as a table."""
    if not results:
        return "No results available.\n"

    # Separate by type (STT, TTS, AudioGen)
    stt_results = [r for r in results if "audio_duration_sec" in r and "text_length" not in r and "prompt_length" not in r]
    tts_results = [r for r in results if "text_length" in r]
    audiogen_results = [r for r in results if "prompt_length" in r]

    output = []

    if stt_results:
        output.append("\n--- Speech-to-Text ---")
        output.append(f"{'Model':<25} | {'Precision':<10} | {'Audio(s)':<10} | {'Time(s)':<10} | {'RTFx':<8} | {'VRAM':<8}")
        output.append("-" * 85)
        for r in stt_results:
            model = r.get("model", "unknown")
            precision = r.get("precision", "").upper()
            audio_dur = f"{r.get('audio_duration_sec', 0):.1f}"
            proc_time = f"{r.get('processing_time_sec', 0):.3f}"
            rtfx = f"{r.get('rtfx', 0):.2f}x"
            vram = f"{r.get('vram_gb', 0):.1f}GB"
            output.append(f"{model:<25} | {precision:<10} | {audio_dur:<10} | {proc_time:<10} | {rtfx:<8} | {vram:<8}")

    if tts_results:
        output.append("\n--- Text-to-Speech ---")
        output.append(f"{'Model':<25} | {'Precision':<10} | {'Text Len':<10} | {'Audio(s)':<10} | {'RTFx':<8} | {'VRAM':<8}")
        output.append("-" * 85)
        for r in tts_results:
            model = r.get("model", "unknown")
            precision = r.get("precision", "").upper()
            text_len = str(r.get("text_length", 0))
            audio_dur = f"{r.get('audio_duration_sec', 0):.2f}"
            rtfx = f"{r.get('rtfx', 0):.2f}x"
            vram = f"{r.get('vram_gb', 0):.1f}GB"
            output.append(f"{model:<25} | {precision:<10} | {text_len:<10} | {audio_dur:<10} | {rtfx:<8} | {vram:<8}")

    if audiogen_results:
        output.append("\n--- Audio Generation ---")
        output.append(f"{'Model':<25} | {'Precision':<10} | {'Audio(s)':<10} | {'Time(s)':<10} | {'RTFx':<8} | {'VRAM':<8}")
        output.append("-" * 85)
        for r in audiogen_results:
            model = r.get("model", "unknown")
            precision = r.get("precision", "").upper()
            audio_dur = f"{r.get('audio_duration_sec', 0):.2f}"
            proc_time = f"{r.get('processing_time_sec', 0):.3f}"
            rtfx = f"{r.get('rtfx', 0):.2f}x"
            vram = f"{r.get('vram_gb', 0):.1f}GB"
            output.append(f"{model:<25} | {precision:<10} | {audio_dur:<10} | {proc_time:<10} | {rtfx:<8} | {vram:<8}")

    return "\n".join(output)


def generate_report(results: dict, system_info: dict, output_path: str):
    """Generate a comprehensive benchmark report."""
    report = []
    report.append("=" * 80)
    report.append("DGX SPARK BENCHMARK SUITE RESULTS")
    report.append("=" * 80)
    report.append("")

    # System info
    report.append("SYSTEM INFORMATION")
    report.append("-" * 40)
    if system_info.get("gpu_name"):
        report.append(f"GPU: {system_info['gpu_name']}")
    if system_info.get("gpu_count"):
        report.append(f"GPU Count: {system_info['gpu_count']}")
    if system_info.get("gpu_memory_total_gb"):
        report.append(f"GPU Memory: {system_info['gpu_memory_total_gb']} GB")
    if system_info.get("cuda_version"):
        report.append(f"CUDA Version: {system_info['cuda_version']}")
    if system_info.get("torch_version"):
        report.append(f"PyTorch Version: {system_info['torch_version']}")
    if system_info.get("driver_version"):
        report.append(f"Driver Version: {system_info['driver_version']}")
    report.append(f"Timestamp: {system_info.get('timestamp', 'N/A')}")
    report.append("")

    # LLM Inference Results
    report.append("=" * 80)
    report.append("LLM INFERENCE BENCHMARK")
    report.append("=" * 80)
    if "llm_inference" in results:
        report.append(format_llm_results(results["llm_inference"].get("results", [])))
    else:
        report.append("No LLM inference results available.")
    report.append("")

    # Image Generation Results
    report.append("=" * 80)
    report.append("IMAGE GENERATION BENCHMARK")
    report.append("=" * 80)
    if "image_gen" in results:
        report.append(format_image_gen_results(results["image_gen"].get("results", [])))
    else:
        report.append("No image generation results available.")
    report.append("")

    # Fine-tuning Results
    report.append("=" * 80)
    report.append("FINE-TUNING BENCHMARK")
    report.append("=" * 80)
    if "finetune" in results:
        report.append(format_finetune_results(results["finetune"].get("results", [])))
    else:
        report.append("No fine-tuning results available.")
    report.append("")

    # VLM Results
    report.append("=" * 80)
    report.append("VISION LANGUAGE MODEL BENCHMARK")
    report.append("=" * 80)
    if "vlm_benchmark" in results:
        report.append(format_vlm_results(results["vlm_benchmark"].get("results", [])))
    else:
        report.append("No VLM results available.")
    report.append("")

    # Audio Results
    report.append("=" * 80)
    report.append("AUDIO BENCHMARK (STT / TTS / Audio Generation)")
    report.append("=" * 80)
    if "audio_benchmark" in results:
        report.append(format_audio_results(results["audio_benchmark"].get("results", [])))
    else:
        report.append("No audio benchmark results available.")
    report.append("")

    # Embedding Results
    report.append("=" * 80)
    report.append("EMBEDDING BENCHMARK")
    report.append("=" * 80)
    if "embedding_benchmark" in results:
        report.append(format_embedding_results(results["embedding_benchmark"].get("results", [])))
    else:
        report.append("No embedding benchmark results available.")
    report.append("")

    report.append("=" * 80)
    report.append("END OF REPORT")
    report.append("=" * 80)

    report_text = "\n".join(report)

    # Print to console
    print(report_text)

    # Save to file
    with open(output_path, "w") as f:
        f.write(report_text)

    print(f"\nReport saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="DGX Spark Benchmark Suite - Run All Benchmarks"
    )
    parser.add_argument(
        "--benchmarks",
        type=str,
        nargs="+",
        default=["llm", "image", "finetune"],
        choices=["llm", "image", "finetune", "vlm", "audio", "embedding", "all"],
        help="Benchmarks to run. Default: llm, image, finetune.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick benchmarks with reduced iterations.",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=None,
        help="Specific models to benchmark.",
    )
    parser.add_argument(
        "--precisions",
        type=str,
        nargs="+",
        default=None,
        help="Specific precisions to test.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory for benchmark results. Default: results.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Only generate report from existing results.",
    )

    args = parser.parse_args()

    # Get script directory
    script_dir = Path(__file__).parent
    benchmarks_dir = script_dir / "benchmarks"
    results_dir = script_dir / args.output_dir

    # Create results directory
    results_dir.mkdir(exist_ok=True)

    # Determine which benchmarks to run
    if "all" in args.benchmarks:
        benchmarks_to_run = ["llm", "image", "finetune", "vlm", "audio", "embedding"]
    else:
        benchmarks_to_run = args.benchmarks

    # Get system info
    print("Gathering system information...")
    system_info = get_system_info()
    print(f"GPU: {system_info.get('gpu_name', 'Not detected')}")
    print(f"CUDA: {system_info.get('cuda_version', 'Not available')}")

    if not args.report_only:
        # Run benchmarks
        benchmark_configs = {
            "llm": {
                "script": benchmarks_dir / "llm_inference.py",
                "args": ["--output", str(results_dir / "llm_inference.json")],
            },
            "image": {
                "script": benchmarks_dir / "image_gen.py",
                "args": ["--output", str(results_dir / "image_gen.json")],
            },
            "finetune": {
                "script": benchmarks_dir / "finetune_benchmark.py",
                "args": ["--output", str(results_dir / "finetune.json")],
            },
            "vlm": {
                "script": benchmarks_dir / "vlm_benchmark.py",
                "args": ["--output", str(results_dir / "vlm_benchmark.json")],
            },
            "audio": {
                "script": benchmarks_dir / "audio_benchmark.py",
                "args": ["--output", str(results_dir / "audio_benchmark.json")],
            },
            "embedding": {
                "script": benchmarks_dir / "embedding_benchmark.py",
                "args": ["--output", str(results_dir / "embedding_benchmark.json")],
            },
        }

        # Add quick mode settings
        if args.quick:
            for config in benchmark_configs.values():
                config["args"].extend(["--num-runs", "2", "--warmup-runs", "1"])

        # Add model filter
        if args.models:
            for config in benchmark_configs.values():
                for model in args.models:
                    config["args"].extend(["--model", model])

        # Add precision filter
        if args.precisions:
            for config in benchmark_configs.values():
                config["args"].extend(["--precision"] + args.precisions)

        # Run each benchmark
        results_status = {}
        for benchmark_name in benchmarks_to_run:
            if benchmark_name in benchmark_configs:
                config = benchmark_configs[benchmark_name]
                print(f"\n{'='*60}")
                print(f"RUNNING: {benchmark_name.upper()} BENCHMARK")
                print(f"{'='*60}")

                success = run_benchmark(str(config["script"]), config["args"])
                results_status[benchmark_name] = "SUCCESS" if success else "FAILED"
            else:
                print(f"Unknown benchmark: {benchmark_name}")
                results_status[benchmark_name] = "SKIPPED"

        # Print summary
        print("\n" + "=" * 60)
        print("BENCHMARK EXECUTION SUMMARY")
        print("=" * 60)
        for name, status in results_status.items():
            print(f"  {name}: {status}")

    # Load results and generate report
    print("\n" + "=" * 60)
    print("GENERATING REPORT")
    print("=" * 60)

    results = load_results(str(results_dir))
    report_path = results_dir / "benchmark_report.txt"
    generate_report(results, system_info, str(report_path))

    # Also save results as combined JSON
    combined_results = {
        "system_info": system_info,
        "benchmarks": results,
    }
    combined_path = results_dir / "all_results.json"
    with open(combined_path, "w") as f:
        json.dump(combined_results, f, indent=2)
    print(f"Combined results saved to: {combined_path}")


if __name__ == "__main__":
    main()
