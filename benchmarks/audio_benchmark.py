#!/usr/bin/env python3
"""
Audio Benchmark for DGX Spark

Measures performance for audio models:
- Speech-to-Text (STT): Whisper, NVIDIA Parakeet
- Text-to-Speech (TTS): Parler-TTS, Bark, XTTS
- Audio Generation: MusicGen, AudioGen

Supports FP16 and BF16 precisions.
"""

import argparse
import io
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np
import torch

from benchmarks.utils import (
    cleanup_gpu_memory,
    get_gpu_memory_gb,
    print_results_table,
    save_results,
)


@dataclass
class STTResult:
    """Results from a Speech-to-Text benchmark run."""

    model: str
    precision: str
    audio_duration_sec: float
    processing_time_sec: float
    rtfx: float  # Real-Time Factor (higher is better, >1 means faster than realtime)
    vram_gb: float
    sample_rate: int
    timestamp: str


@dataclass
class TTSResult:
    """Results from a Text-to-Speech benchmark run."""

    model: str
    precision: str
    text_length: int
    audio_duration_sec: float
    processing_time_sec: float
    rtfx: float  # Real-Time Factor (higher is better)
    vram_gb: float
    sample_rate: int
    timestamp: str


@dataclass
class AudioGenResult:
    """Results from an Audio Generation benchmark run."""

    model: str
    precision: str
    prompt_length: int
    audio_duration_sec: float
    processing_time_sec: float
    rtfx: float
    vram_gb: float
    sample_rate: int
    timestamp: str


# Model configurations with HuggingFace IDs
STT_MODEL_CONFIGS = {
    "whisper-small": {
        "fp16": "openai/whisper-small",
        "bf16": "openai/whisper-small",
    },
    "whisper-medium": {
        "fp16": "openai/whisper-medium",
        "bf16": "openai/whisper-medium",
    },
    "whisper-large-v3": {
        "fp16": "openai/whisper-large-v3",
        "bf16": "openai/whisper-large-v3",
    },
    "whisper-large-v3-turbo": {
        "fp16": "openai/whisper-large-v3-turbo",
        "bf16": "openai/whisper-large-v3-turbo",
    },
    "parakeet-tdt-0.6b": {
        "fp16": "nvidia/parakeet-tdt-0.6b-v2",
        "bf16": "nvidia/parakeet-tdt-0.6b-v2",
    },
}

TTS_MODEL_CONFIGS = {
    "parler-tts-mini": {
        "fp16": "parler-tts/parler_tts_mini_v0.1",
        "bf16": "parler-tts/parler_tts_mini_v0.1",
    },
    "parler-tts-large": {
        "fp16": "parler-tts/parler-tts-large-v1",
        "bf16": "parler-tts/parler-tts-large-v1",
    },
    "bark": {
        "fp16": "suno/bark",
        "bf16": "suno/bark",
    },
    "bark-small": {
        "fp16": "suno/bark-small",
        "bf16": "suno/bark-small",
    },
}

AUDIOGEN_MODEL_CONFIGS = {
    "musicgen-small": {
        "fp16": "facebook/musicgen-small",
        "bf16": "facebook/musicgen-small",
    },
    "musicgen-medium": {
        "fp16": "facebook/musicgen-medium",
        "bf16": "facebook/musicgen-medium",
    },
    "musicgen-large": {
        "fp16": "facebook/musicgen-large",
        "bf16": "facebook/musicgen-large",
    },
    "audiogen-medium": {
        "fp16": "facebook/audiogen-medium",
        "bf16": "facebook/audiogen-medium",
    },
}


def generate_test_audio(
    duration_sec: float = 10.0, sample_rate: int = 16000
) -> np.ndarray:
    """
    Generate a synthetic test audio signal.

    Creates a combination of sine waves to simulate speech-like audio.

    Args:
        duration_sec: Duration of audio in seconds
        sample_rate: Audio sample rate in Hz

    Returns:
        Audio waveform as numpy array
    """
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), dtype=np.float32)

    # Combine multiple frequencies to create a richer signal
    frequencies = [200, 400, 800, 1200]  # Hz
    amplitudes = [0.3, 0.25, 0.2, 0.15]

    audio = np.zeros_like(t)
    for freq, amp in zip(frequencies, amplitudes):
        audio += amp * np.sin(2 * np.pi * freq * t)

    # Add some noise for realism
    audio += 0.05 * np.random.randn(len(t)).astype(np.float32)

    # Normalize
    audio = audio / np.max(np.abs(audio)) * 0.9

    return audio


def load_whisper_model(model_id: str, precision: str, device: str = "cuda"):
    """Load a Whisper model with specified precision."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    torch_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=device,
        low_cpu_mem_usage=True,
    )
    model.eval()

    return model, processor


def load_parakeet_model(model_id: str, precision: str, device: str = "cuda"):
    """Load a NVIDIA Parakeet ASR model."""
    try:
        import nemo.collections.asr as nemo_asr

        model = nemo_asr.models.ASRModel.from_pretrained(model_id)
        model = model.to(device)
        model.eval()
        return model, None
    except ImportError:
        print("NeMo not installed. Skipping Parakeet model.")
        return None, None


def load_parler_tts_model(model_id: str, precision: str, device: str = "cuda"):
    """Load a Parler-TTS model."""
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    torch_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = ParlerTTSForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=device,
    )
    model.eval()

    return model, tokenizer


def load_bark_model(model_id: str, precision: str, device: str = "cuda"):
    """Load a Bark TTS model."""
    from transformers import AutoProcessor, BarkModel

    torch_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    processor = AutoProcessor.from_pretrained(model_id)
    model = BarkModel.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=device,
    )
    model.eval()

    return model, processor


def load_musicgen_model(model_id: str, precision: str, device: str = "cuda"):
    """Load a MusicGen model."""
    from transformers import AutoProcessor, MusicgenForConditionalGeneration

    torch_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    processor = AutoProcessor.from_pretrained(model_id)
    model = MusicgenForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=device,
    )
    model.eval()

    return model, processor


def benchmark_stt(
    model_name: str,
    precision: str = "fp16",
    audio_duration: float = 10.0,
    num_runs: int = 3,
    warmup_runs: int = 1,
) -> Optional[STTResult]:
    """
    Benchmark a Speech-to-Text model.

    Args:
        model_name: Name of the STT model
        precision: Model precision (fp16 or bf16)
        audio_duration: Duration of test audio in seconds
        num_runs: Number of benchmark runs
        warmup_runs: Number of warmup runs

    Returns:
        STTResult with benchmark metrics
    """
    if model_name not in STT_MODEL_CONFIGS:
        print(f"Unknown STT model: {model_name}")
        return None

    config = STT_MODEL_CONFIGS[model_name]
    model_id = config.get(precision, config.get("fp16"))

    print(f"\n{'='*60}")
    print(f"STT Benchmark: {model_name} ({precision})")
    print(f"Model ID: {model_id}")
    print(f"Audio Duration: {audio_duration}s")
    print("=" * 60)

    cleanup_gpu_memory()

    # Generate test audio
    sample_rate = 16000
    audio = generate_test_audio(audio_duration, sample_rate)

    # Load model
    try:
        if "parakeet" in model_name:
            model, processor = load_parakeet_model(model_id, precision)
            if model is None:
                return None
        else:
            model, processor = load_whisper_model(model_id, precision)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return None

    # Prepare input
    if "parakeet" in model_name:
        # NeMo expects file path or tensor
        pass
    else:
        inputs = processor(
            audio, sampling_rate=sample_rate, return_tensors="pt"
        ).input_features.to(model.device)

    # Warmup
    print(f"Running {warmup_runs} warmup iterations...")
    for _ in range(warmup_runs):
        with torch.no_grad():
            if "parakeet" in model_name:
                # Write audio to temporary file for NeMo
                import soundfile as sf
                import tempfile

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    sf.write(f.name, audio, sample_rate)
                    _ = model.transcribe([f.name])
            else:
                _ = model.generate(inputs, max_new_tokens=128)
        torch.cuda.synchronize()

    # Benchmark
    print(f"Running {num_runs} benchmark iterations...")
    times = []

    for i in range(num_runs):
        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.no_grad():
            if "parakeet" in model_name:
                import soundfile as sf
                import tempfile

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    sf.write(f.name, audio, sample_rate)
                    _ = model.transcribe([f.name])
            else:
                _ = model.generate(inputs, max_new_tokens=128)

        torch.cuda.synchronize()
        end = time.perf_counter()

        elapsed = end - start
        times.append(elapsed)
        print(f"  Run {i+1}: {elapsed:.3f}s")

    avg_time = sum(times) / len(times)
    rtfx = audio_duration / avg_time
    vram_gb = get_gpu_memory_gb()

    result = STTResult(
        model=model_name,
        precision=precision,
        audio_duration_sec=audio_duration,
        processing_time_sec=avg_time,
        rtfx=rtfx,
        vram_gb=vram_gb,
        sample_rate=sample_rate,
        timestamp=datetime.now().isoformat(),
    )

    print(f"\nResults:")
    print(f"  Average Processing Time: {avg_time:.3f}s")
    print(f"  RTFx: {rtfx:.2f}x (real-time factor)")
    print(f"  VRAM: {vram_gb:.2f} GB")

    # Cleanup
    del model
    if processor:
        del processor
    cleanup_gpu_memory()

    return result


def benchmark_tts(
    model_name: str,
    precision: str = "fp16",
    text: Optional[str] = None,
    num_runs: int = 3,
    warmup_runs: int = 1,
) -> Optional[TTSResult]:
    """
    Benchmark a Text-to-Speech model.

    Args:
        model_name: Name of the TTS model
        precision: Model precision (fp16 or bf16)
        text: Text to synthesize (default: standard benchmark text)
        num_runs: Number of benchmark runs
        warmup_runs: Number of warmup runs

    Returns:
        TTSResult with benchmark metrics
    """
    if model_name not in TTS_MODEL_CONFIGS:
        print(f"Unknown TTS model: {model_name}")
        return None

    config = TTS_MODEL_CONFIGS[model_name]
    model_id = config.get(precision, config.get("fp16"))

    if text is None:
        text = (
            "Hello, this is a benchmark test for text to speech synthesis. "
            "The quick brown fox jumps over the lazy dog. "
            "Testing performance on DGX Spark with various audio models."
        )

    print(f"\n{'='*60}")
    print(f"TTS Benchmark: {model_name} ({precision})")
    print(f"Model ID: {model_id}")
    print(f"Text Length: {len(text)} characters")
    print("=" * 60)

    cleanup_gpu_memory()

    # Load model
    try:
        if "parler" in model_name:
            model, tokenizer = load_parler_tts_model(model_id, precision)
            sample_rate = 44100  # Parler-TTS default

            # Prepare input with description
            description = "A female speaker with a clear, natural voice."
            input_ids = tokenizer(description, return_tensors="pt").input_ids.to(
                model.device
            )
            prompt_input_ids = tokenizer(text, return_tensors="pt").input_ids.to(
                model.device
            )
        elif "bark" in model_name:
            model, processor = load_bark_model(model_id, precision)
            sample_rate = model.generation_config.sample_rate

            inputs = processor(text, return_tensors="pt").to(model.device)
        else:
            print(f"TTS model type not supported: {model_name}")
            return None
    except Exception as e:
        print(f"Failed to load model: {e}")
        return None

    # Warmup
    print(f"Running {warmup_runs} warmup iterations...")
    for _ in range(warmup_runs):
        with torch.no_grad():
            if "parler" in model_name:
                _ = model.generate(input_ids=input_ids, prompt_input_ids=prompt_input_ids)
            else:
                _ = model.generate(**inputs)
        torch.cuda.synchronize()

    # Benchmark
    print(f"Running {num_runs} benchmark iterations...")
    times = []
    audio_durations = []

    for i in range(num_runs):
        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.no_grad():
            if "parler" in model_name:
                output = model.generate(
                    input_ids=input_ids, prompt_input_ids=prompt_input_ids
                )
            else:
                output = model.generate(**inputs)

        torch.cuda.synchronize()
        end = time.perf_counter()

        elapsed = end - start
        times.append(elapsed)

        # Calculate audio duration
        audio_samples = output.shape[-1]
        audio_dur = audio_samples / sample_rate
        audio_durations.append(audio_dur)

        print(f"  Run {i+1}: {elapsed:.3f}s, Audio: {audio_dur:.2f}s")

    avg_time = sum(times) / len(times)
    avg_audio_dur = sum(audio_durations) / len(audio_durations)
    rtfx = avg_audio_dur / avg_time
    vram_gb = get_gpu_memory_gb()

    result = TTSResult(
        model=model_name,
        precision=precision,
        text_length=len(text),
        audio_duration_sec=avg_audio_dur,
        processing_time_sec=avg_time,
        rtfx=rtfx,
        vram_gb=vram_gb,
        sample_rate=sample_rate,
        timestamp=datetime.now().isoformat(),
    )

    print(f"\nResults:")
    print(f"  Average Processing Time: {avg_time:.3f}s")
    print(f"  Average Audio Duration: {avg_audio_dur:.2f}s")
    print(f"  RTFx: {rtfx:.2f}x (real-time factor)")
    print(f"  VRAM: {vram_gb:.2f} GB")

    # Cleanup
    del model
    cleanup_gpu_memory()

    return result


def benchmark_audiogen(
    model_name: str,
    precision: str = "fp16",
    prompt: Optional[str] = None,
    duration: float = 5.0,
    num_runs: int = 3,
    warmup_runs: int = 1,
) -> Optional[AudioGenResult]:
    """
    Benchmark an Audio Generation model.

    Args:
        model_name: Name of the audio gen model
        precision: Model precision (fp16 or bf16)
        prompt: Text prompt for generation
        duration: Target audio duration in seconds
        num_runs: Number of benchmark runs
        warmup_runs: Number of warmup runs

    Returns:
        AudioGenResult with benchmark metrics
    """
    if model_name not in AUDIOGEN_MODEL_CONFIGS:
        print(f"Unknown Audio Gen model: {model_name}")
        return None

    config = AUDIOGEN_MODEL_CONFIGS[model_name]
    model_id = config.get(precision, config.get("fp16"))

    if prompt is None:
        if "musicgen" in model_name:
            prompt = "upbeat electronic dance music with a catchy melody"
        else:
            prompt = "rain falling on a tin roof with thunder in the distance"

    print(f"\n{'='*60}")
    print(f"Audio Gen Benchmark: {model_name} ({precision})")
    print(f"Model ID: {model_id}")
    print(f"Prompt: {prompt}")
    print(f"Target Duration: {duration}s")
    print("=" * 60)

    cleanup_gpu_memory()

    # Load model
    try:
        model, processor = load_musicgen_model(model_id, precision)
        sample_rate = model.config.audio_encoder.sampling_rate
    except Exception as e:
        print(f"Failed to load model: {e}")
        return None

    inputs = processor(text=[prompt], padding=True, return_tensors="pt").to(
        model.device
    )

    # Calculate max_new_tokens for target duration
    # MusicGen generates at ~50 tokens per second of audio
    tokens_per_second = 50
    max_new_tokens = int(duration * tokens_per_second)

    # Warmup
    print(f"Running {warmup_runs} warmup iterations...")
    for _ in range(warmup_runs):
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=max_new_tokens // 2)
        torch.cuda.synchronize()

    # Benchmark
    print(f"Running {num_runs} benchmark iterations...")
    times = []
    audio_durations = []

    for i in range(num_runs):
        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens)

        torch.cuda.synchronize()
        end = time.perf_counter()

        elapsed = end - start
        times.append(elapsed)

        # Calculate actual audio duration
        audio_samples = output.shape[-1]
        audio_dur = audio_samples / sample_rate
        audio_durations.append(audio_dur)

        print(f"  Run {i+1}: {elapsed:.3f}s, Audio: {audio_dur:.2f}s")

    avg_time = sum(times) / len(times)
    avg_audio_dur = sum(audio_durations) / len(audio_durations)
    rtfx = avg_audio_dur / avg_time
    vram_gb = get_gpu_memory_gb()

    result = AudioGenResult(
        model=model_name,
        precision=precision,
        prompt_length=len(prompt),
        audio_duration_sec=avg_audio_dur,
        processing_time_sec=avg_time,
        rtfx=rtfx,
        vram_gb=vram_gb,
        sample_rate=sample_rate,
        timestamp=datetime.now().isoformat(),
    )

    print(f"\nResults:")
    print(f"  Average Processing Time: {avg_time:.3f}s")
    print(f"  Average Audio Duration: {avg_audio_dur:.2f}s")
    print(f"  RTFx: {rtfx:.2f}x (real-time factor)")
    print(f"  VRAM: {vram_gb:.2f} GB")

    # Cleanup
    del model
    del processor
    cleanup_gpu_memory()

    return result


def run_all_benchmarks(
    stt_models: Optional[list[str]] = None,
    tts_models: Optional[list[str]] = None,
    audiogen_models: Optional[list[str]] = None,
    precisions: Optional[list[str]] = None,
    num_runs: int = 3,
    output_path: str = "results/audio_benchmark.json",
) -> dict:
    """
    Run all audio benchmarks.

    Args:
        stt_models: List of STT models to benchmark
        tts_models: List of TTS models to benchmark
        audiogen_models: List of audio gen models to benchmark
        precisions: List of precisions to test
        num_runs: Number of benchmark runs
        output_path: Path to save results

    Returns:
        Dictionary with all results
    """
    if stt_models is None:
        stt_models = ["whisper-small", "whisper-large-v3-turbo"]
    if tts_models is None:
        tts_models = ["bark-small"]
    if audiogen_models is None:
        audiogen_models = ["musicgen-small"]
    if precisions is None:
        precisions = ["fp16"]

    all_results = {
        "stt": [],
        "tts": [],
        "audiogen": [],
    }

    # Run STT benchmarks
    print("\n" + "=" * 80)
    print("SPEECH-TO-TEXT BENCHMARKS")
    print("=" * 80)

    for model in stt_models:
        for precision in precisions:
            result = benchmark_stt(model, precision, num_runs=num_runs)
            if result:
                all_results["stt"].append(result)

    # Run TTS benchmarks
    print("\n" + "=" * 80)
    print("TEXT-TO-SPEECH BENCHMARKS")
    print("=" * 80)

    for model in tts_models:
        for precision in precisions:
            result = benchmark_tts(model, precision, num_runs=num_runs)
            if result:
                all_results["tts"].append(result)

    # Run Audio Gen benchmarks
    print("\n" + "=" * 80)
    print("AUDIO GENERATION BENCHMARKS")
    print("=" * 80)

    for model in audiogen_models:
        for precision in precisions:
            result = benchmark_audiogen(model, precision, num_runs=num_runs)
            if result:
                all_results["audiogen"].append(result)

    # Print summary tables
    if all_results["stt"]:
        print_results_table(
            all_results["stt"],
            headers=["Model", "Precision", "Audio(s)", "Time(s)", "RTFx", "VRAM(GB)"],
            row_formatter=lambda r: [
                r.model,
                r.precision,
                f"{r.audio_duration_sec:.1f}",
                f"{r.processing_time_sec:.3f}",
                f"{r.rtfx:.2f}x",
                f"{r.vram_gb:.2f}",
            ],
            title="Speech-to-Text Results",
        )

    if all_results["tts"]:
        print_results_table(
            all_results["tts"],
            headers=[
                "Model",
                "Precision",
                "Text Len",
                "Audio(s)",
                "Time(s)",
                "RTFx",
                "VRAM(GB)",
            ],
            row_formatter=lambda r: [
                r.model,
                r.precision,
                r.text_length,
                f"{r.audio_duration_sec:.2f}",
                f"{r.processing_time_sec:.3f}",
                f"{r.rtfx:.2f}x",
                f"{r.vram_gb:.2f}",
            ],
            title="Text-to-Speech Results",
        )

    if all_results["audiogen"]:
        print_results_table(
            all_results["audiogen"],
            headers=[
                "Model",
                "Precision",
                "Audio(s)",
                "Time(s)",
                "RTFx",
                "VRAM(GB)",
            ],
            row_formatter=lambda r: [
                r.model,
                r.precision,
                f"{r.audio_duration_sec:.2f}",
                f"{r.processing_time_sec:.3f}",
                f"{r.rtfx:.2f}x",
                f"{r.vram_gb:.2f}",
            ],
            title="Audio Generation Results",
        )

    # Save results
    combined_results = (
        all_results["stt"] + all_results["tts"] + all_results["audiogen"]
    )
    if combined_results:
        save_results(
            combined_results,
            "audio_benchmark",
            output_path,
            extra_metadata={
                "stt_models": stt_models,
                "tts_models": tts_models,
                "audiogen_models": audiogen_models,
                "precisions": precisions,
                "num_runs": num_runs,
            },
        )

    return all_results


def main():
    parser = argparse.ArgumentParser(
        description="Audio Benchmark for DGX Spark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default settings
  python -m benchmarks.audio_benchmark

  # Run specific STT models
  python -m benchmarks.audio_benchmark --stt whisper-small whisper-large-v3

  # Run TTS benchmarks
  python -m benchmarks.audio_benchmark --tts bark-small parler-tts-mini

  # Run audio generation benchmarks
  python -m benchmarks.audio_benchmark --audiogen musicgen-small musicgen-medium

  # Run all with specific precision
  python -m benchmarks.audio_benchmark --precision fp16 bf16
        """,
    )

    parser.add_argument(
        "--stt",
        nargs="+",
        choices=list(STT_MODEL_CONFIGS.keys()),
        help="STT models to benchmark",
    )
    parser.add_argument(
        "--tts",
        nargs="+",
        choices=list(TTS_MODEL_CONFIGS.keys()),
        help="TTS models to benchmark",
    )
    parser.add_argument(
        "--audiogen",
        nargs="+",
        choices=list(AUDIOGEN_MODEL_CONFIGS.keys()),
        help="Audio generation models to benchmark",
    )
    parser.add_argument(
        "--precision",
        nargs="+",
        choices=["fp16", "bf16"],
        default=["fp16"],
        help="Precisions to test (default: fp16)",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=3,
        help="Number of benchmark runs (default: 3)",
    )
    parser.add_argument(
        "--output",
        default="results/audio_benchmark.json",
        help="Output JSON file path",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode with minimal models and runs",
    )

    args = parser.parse_args()

    if args.quick:
        stt_models = args.stt or ["whisper-small"]
        tts_models = args.tts or []
        audiogen_models = args.audiogen or ["musicgen-small"]
        num_runs = 1
    else:
        stt_models = args.stt or ["whisper-small", "whisper-large-v3-turbo"]
        tts_models = args.tts or ["bark-small"]
        audiogen_models = args.audiogen or ["musicgen-small"]
        num_runs = args.num_runs

    run_all_benchmarks(
        stt_models=stt_models,
        tts_models=tts_models,
        audiogen_models=audiogen_models,
        precisions=args.precision,
        num_runs=num_runs,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
