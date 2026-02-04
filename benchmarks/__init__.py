# DGX Spark Benchmark Suite
# Benchmarks for NVIDIA DGX Spark with MXFP4/MXFP8 support

__version__ = "0.1.0"

from benchmarks.audio_benchmark import (
    AUDIOGEN_MODEL_CONFIGS,
    STT_MODEL_CONFIGS,
    TTS_MODEL_CONFIGS,
    AudioGenResult,
    STTResult,
    TTSResult,
)
from benchmarks.audio_benchmark import (
    run_all_benchmarks as run_audio_benchmark,
)
from benchmarks.embedding_benchmark import (
    MODEL_CONFIGS as EMBEDDING_MODEL_CONFIGS,
)
from benchmarks.embedding_benchmark import (
    EmbeddingResult,
)
from benchmarks.embedding_benchmark import (
    run_all_benchmarks as run_embedding_benchmark,
)
from benchmarks.utils import (
    calculate_tflops,
    cleanup_gpu_memory,
    get_gpu_info,
    get_gpu_memory_gb,
    get_peak_gpu_memory_gb,
    print_results_table,
    save_results,
)
from benchmarks.vlm_benchmark import (
    MODEL_CONFIGS as VLM_MODEL_CONFIGS,
)
from benchmarks.vlm_benchmark import (
    VLMResult,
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
    # Audio
    "STTResult",
    "TTSResult",
    "AudioGenResult",
    "STT_MODEL_CONFIGS",
    "TTS_MODEL_CONFIGS",
    "AUDIOGEN_MODEL_CONFIGS",
    "run_audio_benchmark",
    # Embedding
    "EmbeddingResult",
    "EMBEDDING_MODEL_CONFIGS",
    "run_embedding_benchmark",
]
