#!/usr/bin/env python3
"""
Fine-tuning Benchmark for DGX Spark

Measures training throughput at various precisions:
- BF16 (baseline)
- MXFP8 (via TorchAO MXLinearConfig)

Tests LoRA and QLoRA fine-tuning methods.
Uses transformers + peft + TorchAO.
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
class FinetuneResult:
    """Results from a single fine-tuning benchmark run."""
    model: str
    precision: str
    method: str  # "lora" or "qlora"
    samples_per_second: float
    peak_vram_gb: float
    batch_size: int
    gradient_accumulation_steps: int
    effective_batch_size: int
    lora_rank: int
    seq_length: int
    timestamp: str


# Model configurations
MODEL_CONFIGS = {
    "llama-3.1-8b": {
        "model_id": "meta-llama/Llama-3.1-8B",
        "supports_qlora": True,
    },
    "mistral-7b": {
        "model_id": "mistralai/Mistral-7B-v0.3",
        "supports_qlora": True,
    },
    "qwen2.5-7b": {
        "model_id": "Qwen/Qwen2.5-7B",
        "supports_qlora": True,
    },
    "llama-3.1-70b": {
        "model_id": "meta-llama/Llama-3.1-70B",
        "supports_qlora": True,
    },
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


def get_peak_gpu_memory_gb() -> float:
    """Get peak GPU memory usage in GB."""
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return info.used / (1024 ** 3)
    except Exception:
        torch = _import_torch()
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024 ** 3)
        return 0.0


def create_dummy_dataset(tokenizer, num_samples: int = 1000, seq_length: int = 512):
    """Create a dummy dataset for benchmarking."""
    from datasets import Dataset

    # Generate random text samples
    texts = []
    for i in range(num_samples):
        # Simple instruction-following format
        text = f"### Instruction:\nExplain concept number {i} in detail.\n\n### Response:\n"
        text += " ".join(["This is a detailed explanation of the concept."] * (seq_length // 20))
        texts.append(text)

    dataset = Dataset.from_dict({"text": texts})

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=seq_length,
            padding="max_length",
            return_tensors=None,
        )

    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
    )

    return tokenized_dataset


def load_model_for_finetuning(
    model_name: str,
    precision: str,
    method: str,
    lora_rank: int = 16,
):
    """Load model configured for fine-tuning."""
    torch = _import_torch()
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model: {model_name}")

    model_id = MODEL_CONFIGS[model_name]["model_id"]

    print(f"Loading model: {model_id}")
    print(f"Method: {method}, Precision: {precision}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Determine loading configuration based on method
    if method == "qlora":
        # QLoRA: 4-bit quantized base model with LoRA adapters
        print("Loading with 4-bit quantization (QLoRA)...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        # LoRA: Full precision base model
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )

    # Apply MXFP8 quantization if requested
    if precision == "mxfp8" and method == "lora":
        try:
            from torchao.quantization import quantize_
            from torchao.prototype.mx_formats.config import MXLinearConfig

            print("Applying TorchAO MXFP8 quantization for training...")
            config = MXLinearConfig(
                element_dtype=torch.float8_e4m3fn,
                block_size=32,
            )
            # Note: For training, we may need special handling
            # This is experimental and may not work with all models
            quantize_(model, config)
        except Exception as e:
            print(f"MXFP8 quantization not available for training: {e}")
            print("Continuing with BF16")

    # Configure LoRA
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


def run_finetune_benchmark(
    model_name: str,
    precision: str,
    method: str = "lora",
    batch_size: int = 4,
    gradient_accumulation_steps: int = 1,
    lora_rank: int = 16,
    seq_length: int = 512,
    num_steps: int = 50,
    warmup_steps: int = 5,
) -> Optional[FinetuneResult]:
    """
    Run fine-tuning benchmark.

    Args:
        model_name: Short model name (e.g., "llama-3.1-8b")
        precision: Precision for training ("bf16", "mxfp8")
        method: Fine-tuning method ("lora", "qlora")
        batch_size: Per-device batch size
        gradient_accumulation_steps: Gradient accumulation steps
        lora_rank: LoRA rank parameter
        seq_length: Sequence length for training
        num_steps: Number of training steps to benchmark
        warmup_steps: Number of warmup steps

    Returns:
        FinetuneResult with benchmark metrics
    """
    torch = _import_torch()
    from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling

    if model_name not in MODEL_CONFIGS:
        print(f"Unknown model: {model_name}")
        print(f"Available models: {list(MODEL_CONFIGS.keys())}")
        return None

    effective_batch_size = batch_size * gradient_accumulation_steps

    print(f"\n{'='*60}")
    print(f"Benchmarking Fine-tuning: {model_name}")
    print(f"Method: {method.upper()}, Precision: {precision.upper()}")
    print(f"Batch size: {batch_size}, Grad accum: {gradient_accumulation_steps}")
    print(f"Effective batch size: {effective_batch_size}")
    print(f"LoRA rank: {lora_rank}, Seq length: {seq_length}")
    print(f"{'='*60}")

    try:
        model, tokenizer = load_model_for_finetuning(
            model_name=model_name,
            precision=precision,
            method=method,
            lora_rank=lora_rank,
        )
    except Exception as e:
        print(f"Failed to load model: {e}")
        return None

    # Create dataset
    print("Creating benchmark dataset...")
    num_samples = (num_steps + warmup_steps) * effective_batch_size * 2  # Extra samples
    dataset = create_dummy_dataset(tokenizer, num_samples=num_samples, seq_length=seq_length)

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir="/tmp/benchmark_output",
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_steps=num_steps + warmup_steps,
        logging_steps=10,
        save_steps=999999,  # Don't save during benchmark
        bf16=True,
        fp16=False,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        report_to="none",
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    # Reset memory stats
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    # Run warmup
    print(f"Running {warmup_steps} warmup steps...")

    # Custom training loop for precise timing
    model.train()
    train_dataloader = trainer.get_train_dataloader()
    data_iter = iter(train_dataloader)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler()

    # Warmup
    for step in range(warmup_steps):
        batch = next(data_iter)
        batch = {k: v.to(model.device) for k, v in batch.items()}

        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            outputs = model(**batch)
            loss = outputs.loss / gradient_accumulation_steps

        loss.backward()

        if (step + 1) % gradient_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

    torch.cuda.synchronize()

    # Benchmark
    print(f"Running {num_steps} benchmark steps...")
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    for step in range(num_steps):
        batch = next(data_iter)
        batch = {k: v.to(model.device) for k, v in batch.items()}

        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            outputs = model(**batch)
            loss = outputs.loss / gradient_accumulation_steps

        loss.backward()

        if (step + 1) % gradient_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

        if (step + 1) % 10 == 0:
            print(f"  Step {step + 1}/{num_steps}, Loss: {loss.item() * gradient_accumulation_steps:.4f}")

    torch.cuda.synchronize()
    end_time = time.perf_counter()

    # Calculate metrics
    total_time = end_time - start_time
    total_samples = num_steps * batch_size
    samples_per_second = total_samples / total_time

    peak_vram_gb = get_peak_gpu_memory_gb()

    result = FinetuneResult(
        model=model_name,
        precision=precision,
        method=method,
        samples_per_second=round(samples_per_second, 2),
        peak_vram_gb=round(peak_vram_gb, 1),
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        effective_batch_size=effective_batch_size,
        lora_rank=lora_rank,
        seq_length=seq_length,
        timestamp=datetime.now().isoformat(),
    )

    print(f"\nResults:")
    print(f"  Samples/second: {result.samples_per_second:.2f}")
    print(f"  Peak VRAM:      {result.peak_vram_gb:.1f} GB")
    print(f"  Total time:     {total_time:.2f} sec for {total_samples} samples")

    # Cleanup
    del model, trainer, optimizer
    torch.cuda.empty_cache()

    return result


def print_results_table(results: list[FinetuneResult]):
    """Print results in a formatted table."""
    from tabulate import tabulate

    # Group by model and method
    groups = {}
    for r in results:
        key = f"{r.model} ({r.method.upper()})"
        if key not in groups:
            groups[key] = []
        groups[key].append(r)

    print("\n" + "=" * 80)
    print("FINE-TUNING BENCHMARK RESULTS")
    print("=" * 80)

    for group_name, group_results in groups.items():
        batch_info = f"batch={group_results[0].batch_size}" if group_results else ""
        print(f"\nModel: {group_name}, {batch_info}")

        headers = ["Precision", "samples/sec", "Peak VRAM (GB)"]
        rows = []
        for r in group_results:
            rows.append([
                r.precision.upper(),
                f"{r.samples_per_second:.2f}",
                f"{r.peak_vram_gb:.1f}",
            ])

        print(tabulate(rows, headers=headers, tablefmt="grid"))


def save_results(results: list[FinetuneResult], output_path: str):
    """Save results to JSON file."""
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    data = {
        "benchmark": "finetune",
        "timestamp": datetime.now().isoformat(),
        "results": [asdict(r) for r in results],
    }

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tuning Benchmark for DGX Spark"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Model to benchmark. Options: {list(MODEL_CONFIGS.keys())}. Default: llama-3.1-8b.",
    )
    parser.add_argument(
        "--precision",
        type=str,
        nargs="+",
        default=["bf16", "mxfp8"],
        choices=["bf16", "mxfp8"],
        help="Precisions to test. Default: bf16, mxfp8.",
    )
    parser.add_argument(
        "--method",
        type=str,
        nargs="+",
        default=["lora"],
        choices=["lora", "qlora"],
        help="Fine-tuning methods. Default: lora.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Per-device batch size. Default: 4.",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps. Default: 1.",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=16,
        help="LoRA rank. Default: 16.",
    )
    parser.add_argument(
        "--seq-length",
        type=int,
        default=512,
        help="Sequence length. Default: 512.",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=50,
        help="Number of training steps. Default: 50.",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=5,
        help="Number of warmup steps. Default: 5.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/finetune.json",
        help="Output file for results. Default: results/finetune.json.",
    )

    args = parser.parse_args()

    # Determine models to benchmark
    if args.model:
        models = [args.model]
    else:
        models = ["llama-3.1-8b"]

    # Run benchmarks
    results = []

    for model in models:
        for method in args.method:
            for precision in args.precision:
                # Skip invalid combinations
                if method == "qlora" and precision == "mxfp8":
                    print(f"\nSkipping {model} QLoRA + MXFP8 (incompatible combination)")
                    continue

                result = run_finetune_benchmark(
                    model_name=model,
                    precision=precision,
                    method=method,
                    batch_size=args.batch_size,
                    gradient_accumulation_steps=args.gradient_accumulation_steps,
                    lora_rank=args.lora_rank,
                    seq_length=args.seq_length,
                    num_steps=args.num_steps,
                    warmup_steps=args.warmup_steps,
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
