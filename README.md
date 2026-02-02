# DGX Spark Benchmark Suite

Practical benchmarks for NVIDIA DGX Spark measuring real-world AI workload performance with MXFP4/MXFP8 precision support.

## Overview

This benchmark suite measures performance across three key AI workloads:

1. **LLM Inference** - Tokens/second for popular language models
2. **Image Generation** - Images/second for diffusion models
3. **Fine-tuning** - Samples/second for LoRA/QLoRA training

Each benchmark tests multiple precision formats:
- **BF16/FP16** - Baseline full precision
- **MXFP8** - Microscaling 8-bit format
- **MXFP4/NVFP4** - Microscaling 4-bit format

## Quick Start

```bash
# Install dependencies with uv
uv sync

# Run all benchmarks
uv run python run_all.py

# Run with quick mode (fewer iterations)
uv run python run_all.py --quick

# Run specific benchmark
uv run python run_all.py --benchmarks llm

# Run individual benchmark directly
uv run python benchmarks/llm_inference.py --model llama-3.1-8b --precision bf16 mxfp8
```

### Alternative: pip install
```bash
# If you prefer pip
pip install -e .

# Then run directly
python run_all.py
```

## Requirements

- NVIDIA GPU with CUDA support
- CUDA 12.0+ recommended
- Python 3.10+
- 24GB+ VRAM for 7B models, 80GB+ for 70B models

### Hardware Support for MX Formats

| GPU Architecture | MXFP8 | MXFP4/NVFP4 |
|-----------------|-------|-------------|
| Blackwell (SM100+) | Native Tensor Core | Native Tensor Core |
| Hopper (SM90) | Triton/Software | Triton/Software |
| Ada/Ampere | Limited support | Limited support |

## Benchmarks

### LLM Inference (`benchmarks/llm_inference.py`)

Measures inference speed for language models using vLLM.

**Models:**
- Llama 3.1 8B, 70B
- Mistral 7B
- Qwen2.5 14B, 72B

**Metrics:**
- Prefill speed (tokens/sec)
- Decode speed (tokens/sec)
- Time to first token (TTFT)
- VRAM usage

```bash
# Run with specific model and precisions
python benchmarks/llm_inference.py --model llama-3.1-8b --precision bf16 mxfp8 mxfp4

# Use transformers backend instead of vLLM
python benchmarks/llm_inference.py --backend transformers --model mistral-7b
```

### Image Generation (`benchmarks/image_gen.py`)

Measures image generation speed for diffusion models.

**Models:**
- Stable Diffusion XL
- FLUX.1-dev (NVFP4 checkpoint available)
- FLUX.1-schnell
- Stable Diffusion 3 Medium

**Metrics:**
- Seconds per image
- Images per minute
- VRAM usage

```bash
# Run SDXL benchmark
python benchmarks/image_gen.py --model sdxl --precision fp16 mxfp8

# Run FLUX with pre-quantized NVFP4
python benchmarks/image_gen.py --model flux-dev --precision mxfp4
```

### Fine-tuning (`benchmarks/finetune_benchmark.py`)

Measures training throughput for LoRA/QLoRA fine-tuning.

**Methods:**
- LoRA (Low-Rank Adaptation)
- QLoRA (4-bit quantized base + LoRA)

**Precisions:**
- BF16 (baseline)
- MXFP8 (experimental for training)

**Metrics:**
- Samples per second
- Peak VRAM usage

```bash
# LoRA benchmark
python benchmarks/finetune_benchmark.py --model llama-3.1-8b --method lora

# QLoRA benchmark
python benchmarks/finetune_benchmark.py --model llama-3.1-8b --method qlora
```

## Output Format

Results are saved to `results/` directory:

```
results/
├── llm_inference.json      # LLM benchmark results
├── image_gen.json          # Image generation results
├── finetune.json           # Fine-tuning results
├── all_results.json        # Combined results
└── benchmark_report.txt    # Human-readable report
```

### Example Output

```
=== LLM Inference Benchmark ===
Model: llama-3.1-8b
Precision  | Prefill (tok/s) | Decode (tok/s) | TTFT     | VRAM
-----------|-----------------|----------------|----------|--------
BF16       | 12,450          | 85             | 0.23ms   | 16.0GB
MXFP8      | 18,200          | 142            | 0.15ms   | 8.0GB
MXFP4      | 24,500          | 198            | 0.11ms   | 4.0GB

=== Image Generation Benchmark ===
Model: sdxl (1024x1024)
Precision  | sec/image | img/min | VRAM
-----------|-----------|---------|--------
FP16       | 2.80      | 21.4    | 12.0GB
MXFP8      | 1.90      | 31.6    | 6.0GB
MXFP4      | 1.40      | 42.9    | 3.0GB

=== Fine-tuning Benchmark ===
Model: llama-3.1-8b (LORA), batch=4
Precision  | samples/sec | Peak VRAM
-----------|-------------|----------
BF16       | 12.50       | 24.0GB
MXFP8      | 18.20       | 14.0GB
```

## MXFP4/MXFP8 Background

### What are MX Formats?

MX (Microscaling) formats use block-wise scaling to achieve better numerical precision than standard low-bit formats:

- **MXFP8**: 8-bit with E4M3 or E5M2 format, 32 elements share one E8M0 scale
- **MXFP4**: 4-bit E2M1 format with block size of 32
- **NVFP4**: NVIDIA's variant with smaller block size (16) for better accuracy

### Using Pre-quantized Models

Many models are available pre-quantized on HuggingFace:

```python
# NVFP4 pre-quantized models
"nvidia/Llama-3.1-70B-Instruct-FP4"
"nvidia/FLUX.1-dev-FP4"
"nvidia/DeepSeek-R1-0528-FP4"
```

### Runtime Quantization with TorchAO

```python
from torchao.quantization import quantize_
from torchao.prototype.mx_formats.config import MXLinearConfig
import torch

# MXFP8 quantization
config = MXLinearConfig(
    element_dtype=torch.float8_e4m3fn,
    block_size=32,
)
quantize_(model, config)
```

## Command-Line Options

### run_all.py

| Option | Description |
|--------|-------------|
| `--benchmarks` | Benchmarks to run: llm, image, finetune, all |
| `--quick` | Quick mode with reduced iterations |
| `--models` | Specific models to benchmark |
| `--precisions` | Specific precisions to test |
| `--output-dir` | Results directory (default: results) |
| `--report-only` | Only generate report from existing results |

### Individual Benchmarks

Common options for all benchmarks:

| Option | Description |
|--------|-------------|
| `--model` | Model to benchmark |
| `--precision` | Precisions to test |
| `--num-runs` | Number of benchmark runs |
| `--warmup-runs` | Number of warmup runs |
| `--output` | Output JSON file path |

## Troubleshooting

### Out of Memory

- Use smaller batch sizes: `--batch-size 1`
- Try lower precision: `--precision mxfp4`
- Use gradient checkpointing for fine-tuning

### vLLM Not Available

- Install vLLM: `pip install vllm`
- Or use transformers backend: `--backend transformers`

### TorchAO Quantization Fails

- Ensure torch >= 2.5: `pip install torch>=2.5`
- Install torchao: `pip install torchao`
- Some models may not support all quantization modes

## License

MIT License
