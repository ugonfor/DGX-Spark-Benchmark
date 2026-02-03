# DGX Spark Benchmark Suite
# Benchmarks for NVIDIA DGX Spark with MXFP4/MXFP8 support

__version__ = "0.1.0"

from benchmarks.utils import (
    get_gpu_info,
    get_gpu_memory_gb,
    get_peak_gpu_memory_gb,
    save_results,
    print_results_table,
    cleanup_gpu_memory,
    calculate_tflops,
)

from benchmarks.vlm_benchmark import (
    VLMResult,
    MODEL_CONFIGS as VLM_MODEL_CONFIGS,
    run_vlm_benchmark,
)

__all__ = [
    # Utilities
    "get_gpu_info",
    "get_gpu_memory_gb",
    "get_peak_gpu_memory_gb",
    "save_results",
    "print_results_table",
    "cleanup_gpu_memory",
    "calculate_tflops",
    # VLM
    "VLMResult",
    "VLM_MODEL_CONFIGS",
    "run_vlm_benchmark",
]
