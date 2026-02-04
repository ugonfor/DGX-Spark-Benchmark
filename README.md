# DGX Spark Benchmark Suite

Practical benchmarks for **NVIDIA DGX Spark** with GB10 GPU (Blackwell architecture), optimized for MXFP4/MXFP8 quantization and native FP8 support.

## Features

- **LLM Inference**: vLLM and transformers backend with BF16/MXFP8/MXFP4 precision
- **Vision Language Models (VLM)**: Image captioning, VQA, OCR with Qwen3-VL and Nemotron VL
- **Image Generation**: Diffusers with SDXL, FLUX, SD3 models
- **Audio Processing**: STT (Whisper, Parakeet), TTS (Bark, Parler-TTS), Audio Gen (MusicGen)
- **Embedding Models**: BGE, E5, GTE for RAG and semantic search
- **Fine-tuning**: LoRA/QLoRA benchmarks with PEFT
- **Low-level FP8**: Native PyTorch FP8 (E4M3) and TorchAO MX format benchmarks
- **Visualization Tools**: Auto-generated charts and performance graphs
- **~2.5x speedup** with FP8 quantization on Blackwell GPU

## Requirements

- Python >= 3.10
- CUDA 12.0+ (CUDA 13.0 for GB10)
- NVIDIA DGX Spark or compatible GPU (GB10 with 128GB memory)

### Check Your Environment

```bash
nvcc --version
nvidia-smi
python -c "import torch; print(f'CUDA: {torch.version.cuda}, cuDNN: {torch.backends.cudnn.version()}')"
```

## Installation

```bash
# Clone repository
git clone https://github.com/your-username/DGX-Spark-Benchmark.git
cd DGX-Spark-Benchmark

# Install with uv (recommended)
uv sync

# Or with pip
pip install -e .
```

## DGX Spark Optimization Guide

### FP8 Quantization (Recommended)

DGX Spark's GB10 GPU supports native FP8 (E4M3) operations with **~2.5x speedup**:

```bash
# vLLM with FP8 (best for inference)
python benchmarks/llm_inference.py --backend vllm --precision mxfp8

# Native FP8 matmul benchmark
python benchmarks/fp8_benchmark.py --test native
```

### Memory Optimization by Model Size

| Model Size | BF16 VRAM | FP8 VRAM | Recommended Batch |
|------------|-----------|----------|-------------------|
| 7B-9B | ~14-18 GB | ~8-10 GB | BF16: 4-8, FP8: 8-16 |
| 14B-20B | ~28-40 GB | ~15-22 GB | BF16: 2-4, FP8: 4-8 |
| 30B+ | ~60-80 GB | ~35-45 GB | BF16: 1-2, FP8: 2-4 |

### Known Limitations

> **Warning**: TorchAO MXFP4/MXFP8 currently runs in **emulation mode** on GB10.
> - CUBLAS/CUTLASS kernels are not yet optimized for Blackwell
> - Use native FP8 (E4M3) via `torch._scaled_mm()` for best performance

## Quick Start

### Run All Benchmarks

```bash
# Run all benchmarks (LLM, VLM, Image Gen, Audio, Fine-tuning)
python run_all.py --benchmarks all

# Quick mode (fewer iterations)
python run_all.py --quick

# Select specific benchmarks
python run_all.py --benchmarks llm vlm image audio finetune
```

### LLM Inference Benchmark

```bash
# Default settings
python benchmarks/llm_inference.py

# Specific model and precision
python benchmarks/llm_inference.py --model qwen2.5-7b --precision bf16 mxfp8

# Using transformers backend
python benchmarks/llm_inference.py --backend transformers --model nemotron-nano-9b
```

**Supported Models**:
- **7B-9B**: `qwen2.5-7b`, `nemotron-nano-9b`
- **14B-20B**: `qwen2.5-14b`, `gpt-oss-20b`
- **30B+**: `qwen2.5-32b`, `nemotron-nano-30b`, `gpt-oss-120b`

### Vision Language Model (VLM) Benchmark

```bash
# Default: All VLM models with captioning task
python benchmarks/vlm_benchmark.py

# Specific model and task
python benchmarks/vlm_benchmark.py --model qwen3-vl-8b --task caption vqa ocr

# Custom image size
python benchmarks/vlm_benchmark.py --image-width 1024 --image-height 768
```

**Supported Models**: `qwen3-vl-8b`, `nemotron-vl-12b`

**Tasks**: `caption` (image description), `vqa` (visual Q&A), `ocr` (text extraction)

### Audio Benchmark

```bash
# Run all audio benchmarks
python benchmarks/audio_benchmark.py

# Speech-to-Text only
python benchmarks/audio_benchmark.py --stt whisper-small whisper-large-v3-turbo

# Text-to-Speech only
python benchmarks/audio_benchmark.py --tts bark-small parler-tts-mini

# Audio Generation only
python benchmarks/audio_benchmark.py --audiogen musicgen-small musicgen-medium

# Quick mode
python benchmarks/audio_benchmark.py --quick
```

**STT Models**: `whisper-small`, `whisper-medium`, `whisper-large-v3`, `whisper-large-v3-turbo`, `parakeet-tdt-0.6b`

**TTS Models**: `parler-tts-mini`, `parler-tts-large`, `bark`, `bark-small`

**Audio Gen Models**: `musicgen-small`, `musicgen-medium`, `musicgen-large`, `audiogen-medium`

### Image Generation Benchmark

```bash
# Default: SDXL with all precisions
python benchmarks/image_gen.py

# FLUX model
python benchmarks/image_gen.py --model flux-dev --precision fp16 mxfp8

# Custom resolution
python benchmarks/image_gen.py --model sdxl --width 1024 --height 1024 --steps 30
```

**Supported Models**: `sdxl`, `flux-dev`, `flux-schnell`, `sd3-medium`

### Embedding Benchmark

```bash
# Run with default settings
python benchmarks/embedding_benchmark.py

# Specific models
python benchmarks/embedding_benchmark.py --model bge-small bge-large e5-base

# Test different batch sizes
python benchmarks/embedding_benchmark.py --batch-size 1 8 32 64

# Quick mode
python benchmarks/embedding_benchmark.py --quick
```

**Supported Models**: `bge-small`, `bge-base`, `bge-large`, `bge-m3`, `e5-small`, `e5-base`, `e5-large`, `gte-small`, `gte-base`, `gte-large`, `nomic-embed`

### Fine-tuning Benchmark

```bash
# LoRA fine-tuning
python benchmarks/finetune_benchmark.py --model qwen2.5-7b --method lora

# QLoRA (4-bit quantized)
python benchmarks/finetune_benchmark.py --method qlora --batch-size 4

# Custom LoRA settings
python benchmarks/finetune_benchmark.py --lora-rank 32 --seq-length 1024
```

### FP8/MX Format Benchmark

```bash
# Native FP8 (recommended for best performance)
python benchmarks/fp8_benchmark.py --test native

# Transformer layer simulation
python benchmarks/fp8_benchmark.py --test transformer --batch-size 32 --seq-len 512

# TorchAO MX format (emulated)
python benchmarks/fp8_benchmark.py --test mx

# All tests
python benchmarks/fp8_benchmark.py --test native transformer mx
```

### Visualization & Reports

```bash
# Generate charts from results
python -m tools.visualize --output charts/

# Generate HTML report
python -m tools.report --output results/report.html

# Auto-tune batch size for a model
python -m benchmarks.auto_batch --benchmark llm --model qwen2.5-7b
```

## Understanding Results

### Key Metrics Explained

| Metric | Description | Target |
|--------|-------------|--------|
| **Tokens/sec** | Token generation speed | Higher is better (50+ for LLM) |
| **Prefill tok/s** | Prompt processing speed | Higher is better |
| **Decode tok/s** | Output generation speed | Higher is better |
| **TTFT** | Time to First Token (ms) | Lower is better (<100ms ideal) |
| **RTFx** | Real-Time Factor for audio | >1x means faster than realtime |
| **VRAM** | GPU memory usage (GB) | Lower allows larger batches |

### Performance Comparison Tips

1. **FP8 vs BF16**: Expect ~2.5x speedup with ~3.75% accuracy loss
2. **vLLM vs transformers**: vLLM is 2-3x faster for serving workloads
3. **Batch size scaling**: Linear throughput increase until memory limit

## Example Results (GB10 GPU)

### Native FP8 Performance

| Operation | BF16 (ms) | FP8 (ms) | Speedup | FP8 TFLOPS |
|-----------|-----------|----------|---------|------------|
| MatMul 4096x4096 | 2.20 | 0.79 | **2.8x** | 174.6 |
| q_proj (16K,4K,4K) | 8.89 | 3.60 | **2.5x** | 152.7 |
| Transformer Block | 111.2 | 44.3 | **2.5x** | - |

### LLM Inference

| Model | Precision | Prefill (tok/s) | Decode (tok/s) | VRAM |
|-------|-----------|-----------------|----------------|------|
| qwen2.5-7b | BF16 | 54 | 12 | 14.2 GB |
| qwen2.5-7b | FP8 | 120 | 28 | 8.5 GB |

### Audio Processing

| Model | Task | Duration | Processing | RTFx | VRAM |
|-------|------|----------|------------|------|------|
| whisper-large-v3-turbo | STT | 10s | 0.15s | 67x | 3.2 GB |
| musicgen-small | Gen | 5s | 2.3s | 2.2x | 4.1 GB |

## Project Structure

```
DGX-Spark-Benchmark/
├── benchmarks/
│   ├── __init__.py           # Package exports
│   ├── utils.py              # Common utilities
│   ├── logging_config.py     # Logging and error handling
│   ├── auto_batch.py         # Auto batch size tuning
│   ├── llm_inference.py      # LLM inference (vLLM/transformers)
│   ├── vlm_benchmark.py      # Vision Language Models
│   ├── audio_benchmark.py    # Audio (STT/TTS/AudioGen)
│   ├── embedding_benchmark.py # Embedding models (BGE, E5, GTE)
│   ├── image_gen.py          # Image generation
│   ├── finetune_benchmark.py # Fine-tuning (LoRA/QLoRA)
│   └── fp8_benchmark.py      # FP8/MX format tests
├── tools/
│   ├── visualize.py          # Chart generation
│   └── report.py             # HTML report generator
├── tests/                    # Unit tests
├── .github/workflows/        # CI/CD pipelines
├── results/                  # Benchmark outputs
├── run_all.py               # Main orchestrator
├── pyproject.toml           # Dependencies
└── README.md
```

## Troubleshooting

### Out of Memory (OOM)

```bash
# Reduce batch size
python benchmarks/llm_inference.py --batch-size 1

# Use smaller model
python benchmarks/llm_inference.py --model qwen2.5-7b

# For fine-tuning
python benchmarks/finetune_benchmark.py --seq-length 256 --batch-size 2
```

### vLLM Installation Issues

If vLLM fails, use transformers backend:

```bash
python benchmarks/llm_inference.py --backend transformers
```

### Audio Dependencies

For TTS benchmarks with Parler-TTS (has version conflict with vLLM):

```bash
# Option 1: Install parler-tts separately (without vLLM)
pip install parler-tts

# Option 2: Whisper and MusicGen work without additional deps
# (they use transformers which is already installed)
```

## Key Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| torch | >= 2.5.0 | MX format support |
| torchao | >= 0.5.0 | MXFP4/MXFP8 quantization |
| vllm | >= 0.7.0 | LLM inference engine |
| transformers | >= 4.44.0 | Model loading |
| diffusers | >= 0.30.0 | Image generation |
| peft | >= 0.12.0 | LoRA/QLoRA |
| parler-tts | >= 0.2.0 | TTS models |
| soundfile | >= 0.12.0 | Audio I/O |

## Output

Results are saved to `results/` directory:

```
results/
├── llm_inference.json    # LLM results
├── vlm_benchmark.json    # VLM results
├── audio_benchmark.json  # Audio results
├── image_gen.json        # Image generation results
├── finetune.json         # Fine-tuning results
├── fp8_benchmark.json    # FP8/MX results
├── benchmark_report.txt  # Human-readable summary
└── all_results.json      # Combined results
```

## Before Running Benchmarks

### HuggingFace Authentication

Some models require authentication:

```bash
huggingface-cli login
```

**Required for:**
- `black-forest-labs/FLUX.*` models - [Accept license](https://huggingface.co/black-forest-labs/FLUX.1-dev)
- Some gated models on HuggingFace Hub

## License

MIT License
