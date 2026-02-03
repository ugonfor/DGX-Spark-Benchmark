# DGX Spark Benchmark Suite

Practical benchmarks for **NVIDIA DGX Spark** with GB10 GPU (Blackwell architecture), optimized for MXFP4/MXFP8 quantization and native FP8 support.

## Features

- **LLM Inference**: vLLM and transformers backend with BF16/MXFP8/MXFP4 precision
- **Vision Language Models (VLM)**: Image captioning, VQA, OCR with Qwen3-VL and Nemotron VL
- **Image Generation**: Diffusers with SDXL, FLUX, SD3 models
- **Fine-tuning**: LoRA/QLoRA benchmarks with PEFT
- **Low-level FP8**: Native PyTorch FP8 (E4M3) and TorchAO MX format benchmarks
- **~2.5x speedup** with FP8 quantization on Blackwell GPU

## Requirements

- Python >= 3.10
- CUDA 12.0+ (for Blackwell architecture)
- NVIDIA DGX Spark or compatible GPU (GB10)

### Check Your Environment

```bash
nvcc --version
nvidia-smi
python -c "import torch; print(torch.version.cuda)"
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

## Before Running Benchmarks

### HuggingFace Authentication

Some models require authentication and license agreement:

```bash
# Login to HuggingFace Hub
huggingface-cli login
```

**Required for:**
- `meta-llama/Llama-3.1-*` models - [Accept license](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
- `black-forest-labs/FLUX.*` models - [Accept license](https://huggingface.co/black-forest-labs/FLUX.1-dev)

## Quick Start

### Run All Benchmarks

```bash
# Run all benchmarks (LLM, VLM, Image Gen, Fine-tuning)
python run_all.py

# Quick mode (fewer iterations)
python run_all.py --quick

# Select specific benchmarks
python run_all.py --benchmarks llm vlm image finetune
```

> **Note**: FP8/MX format benchmark runs separately (see below).

### LLM Inference Benchmark

```bash
# Default: Llama-3.1-8B and Mistral-7B with all precisions
python benchmarks/llm_inference.py

# Specific model and precision
python benchmarks/llm_inference.py --model llama-3.1-8b --precision bf16 mxfp8

# Using transformers backend (instead of vLLM)
python benchmarks/llm_inference.py --backend transformers --model mistral-7b
```

**Supported Models**: `qwen2.5-7b`, `qwen2.5-14b`, `qwen2.5-32b`, `nemotron-nano-9b`, `nemotron-nano-30b`, `gpt-oss-20b`, `gpt-oss-120b`

**Backend Selection**:
- `vllm` (default): Optimized for serving, higher throughput
- `transformers`: Better for debugging, easier to customize

### Vision Language Model (VLM) Benchmark

```bash
# Default: All VLM models with captioning task
python benchmarks/vlm_benchmark.py

# Specific model and precision
python benchmarks/vlm_benchmark.py --model qwen3-vl-8b --precision bf16 fp8

# Run specific tasks
python benchmarks/vlm_benchmark.py --model nemotron-vl-12b --task caption vqa ocr

# Custom image size
python benchmarks/vlm_benchmark.py --image-width 1024 --image-height 768
```

**Supported Models**: `qwen3-vl-8b`, `nemotron-vl-12b`

**Tasks**:
- `caption`: Image captioning (default)
- `vqa`: Visual Question Answering
- `ocr`: Text extraction from images

### Image Generation Benchmark

```bash
# Default: SDXL with all precisions
python benchmarks/image_gen.py

# FLUX model
python benchmarks/image_gen.py --model flux-dev --precision fp16 mxfp8

# Custom resolution and steps
python benchmarks/image_gen.py --model sdxl --width 1024 --height 1024 --steps 30
```

**Supported Models**: `sdxl`, `flux-dev`, `flux-schnell`, `sd3-medium`

### Fine-tuning Benchmark

```bash
# LoRA fine-tuning with BF16
python benchmarks/finetune_benchmark.py --model llama-3.1-8b --method lora

# QLoRA (4-bit quantized base model)
python benchmarks/finetune_benchmark.py --method qlora --batch-size 4

# Custom LoRA rank
python benchmarks/finetune_benchmark.py --lora-rank 32 --seq-length 1024
```

### FP8/MX Format Benchmark

```bash
# Native FP8 matmul benchmark
python benchmarks/fp8_benchmark.py --test native

# Transformer layer simulation (recommended)
python benchmarks/fp8_benchmark.py --test transformer --batch-size 32 --seq-len 512

# TorchAO MX format (emulated mode on Blackwell)
python benchmarks/fp8_benchmark.py --test mx --mx-recipes MXFP8_EMULATED

# Full benchmark
python benchmarks/fp8_benchmark.py --test native transformer mx
```

## Example Results

### Native FP8 Performance (GB10 GPU)

| Operation | BF16 (ms) | FP8 (ms) | Speedup | FP8 TFLOPS |
|-----------|-----------|----------|---------|------------|
| MatMul 4096x4096 | 2.20 | 0.79 | **2.8x** | 174.6 |
| q_proj (16K,4K,4K) | 8.89 | 3.60 | **2.5x** | 152.7 |
| gate_proj (16K,4K,11K) | 24.68 | 10.04 | **2.5x** | 147.2 |
| **Total (1 block)** | 111.2 | 44.3 | **2.5x** | - |

### LLM Inference (Llama-3.1-8B)

| Precision | Decode (tok/s) | VRAM (GB) |
|-----------|----------------|-----------|
| BF16 | 45 | 16.2 |
| MXFP8 | 95 | 9.1 |
| MXFP4 | 110 | 5.8 |

### Vision Language Model (Qwen3-VL-8B)

| Precision | Task | Tokens/sec | TTFT (ms) | VRAM (GB) |
|-----------|------|------------|-----------|-----------|
| BF16 | caption | 35 | 180 | 18.5 |
| FP8 | caption | 65 | 95 | 10.2 |
| BF16 | vqa | 32 | 195 | 18.5 |
| FP8 | vqa | 58 | 105 | 10.2 |

## Project Structure

```
DGX-Spark-Benchmark/
├── benchmarks/
│   ├── __init__.py           # Package exports
│   ├── utils.py              # Common utilities (GPU info, result saving)
│   ├── llm_inference.py      # LLM inference benchmark (vLLM/transformers)
│   ├── vlm_benchmark.py      # Vision Language Model benchmark (Qwen3-VL, Nemotron VL)
│   ├── image_gen.py          # Image generation benchmark (diffusers)
│   ├── finetune_benchmark.py # Fine-tuning benchmark (LoRA/QLoRA)
│   └── fp8_benchmark.py      # Low-level FP8/MX format benchmark
├── results/                  # Benchmark outputs (JSON + reports)
├── run_all.py                # Orchestrator for main benchmarks
├── pyproject.toml            # Project configuration
└── README.md
```

## Troubleshooting

### Out of Memory (OOM)

```bash
# Reduce batch size
python benchmarks/llm_inference.py --batch-size 1

# Use smaller model
python benchmarks/llm_inference.py --model mistral-7b

# For fine-tuning, reduce sequence length
python benchmarks/finetune_benchmark.py --seq-length 256 --batch-size 2
```

### vLLM Installation Issues

If vLLM fails to install, use transformers backend:

```bash
python benchmarks/llm_inference.py --backend transformers
```

### CUDA Version Mismatch

Ensure PyTorch CUDA version matches your system:

```bash
python -c "import torch; print(torch.version.cuda)"
```

## Key Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| torch | >= 2.5.0 | MX format support |
| torchao | >= 0.5.0 | MXFP4/MXFP8 quantization |
| vllm | >= 0.7.0 | LLM inference engine |
| transformers | >= 4.51.0 | Model loading (Qwen3-VL support) |
| diffusers | >= 0.30.0 | Image generation |
| peft | >= 0.12.0 | LoRA/QLoRA fine-tuning |

## Output

Results are saved to `results/` directory:

```
results/
├── llm_inference.json    # LLM benchmark results
├── vlm_benchmark.json    # VLM benchmark results
├── image_gen.json        # Image generation results
├── finetune.json         # Fine-tuning results
├── fp8_benchmark.json    # FP8/MX benchmark results
├── benchmark_report.txt  # Human-readable summary
└── all_results.json      # Combined results with system info
```

### JSON Schema

All result files follow a consistent schema:

```json
{
  "benchmark": "benchmark_name",
  "timestamp": "ISO timestamp",
  "device": "NVIDIA GB10",
  "cuda_capability": "12.1",
  "results": [...]
}
```

## License

MIT License
