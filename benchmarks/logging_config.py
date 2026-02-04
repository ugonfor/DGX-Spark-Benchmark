#!/usr/bin/env python3
"""
Logging configuration for DGX Spark Benchmark.

Provides consistent logging setup across all benchmarks with:
- Console output with configurable verbosity
- Optional file logging
- Structured format for easy parsing
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colored output for terminal."""

    COLORS = {
        "DEBUG": "\033[36m",     # Cyan
        "INFO": "\033[32m",      # Green
        "WARNING": "\033[33m",   # Yellow
        "ERROR": "\033[31m",     # Red
        "CRITICAL": "\033[35m",  # Magenta
    }
    RESET = "\033[0m"

    def format(self, record):
        # Add color to levelname
        if record.levelname in self.COLORS:
            record.levelname = (
                f"{self.COLORS[record.levelname]}{record.levelname}{self.RESET}"
            )
        return super().format(record)


def setup_logging(
    verbosity: str = "info",
    log_file: Optional[str] = None,
    log_dir: str = "logs",
    name: Optional[str] = None,
) -> logging.Logger:
    """
    Set up logging for benchmarks.

    Args:
        verbosity: Log level ("debug", "info", "warning", "error")
        log_file: Optional specific log file path
        log_dir: Directory for log files
        name: Logger name (default: root)

    Returns:
        Configured logger
    """
    # Map verbosity to logging level
    level_map = {
        "debug": logging.DEBUG,
        "info": logging.INFO,
        "warning": logging.WARNING,
        "error": logging.ERROR,
        "quiet": logging.ERROR,
    }
    level = level_map.get(verbosity.lower(), logging.INFO)

    # Get or create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Clear existing handlers
    logger.handlers.clear()

    # Console handler with colors
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)

    if sys.stdout.isatty():
        console_format = ColoredFormatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    else:
        console_format = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File handler if specified
    if log_file or log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)

        if log_file:
            file_path = Path(log_file)
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_path = log_path / f"benchmark_{timestamp}.log"

        file_handler = logging.FileHandler(file_path)
        file_handler.setLevel(logging.DEBUG)  # Always log everything to file

        file_format = logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)

        logger.info(f"Logging to file: {file_path}")

    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger with the given name.

    Args:
        name: Logger name (usually __name__)

    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class BenchmarkProgress:
    """Simple progress tracker for benchmarks."""

    def __init__(self, total: int, description: str = "Progress"):
        self.total = total
        self.current = 0
        self.description = description
        self.logger = get_logger(__name__)

    def update(self, n: int = 1, message: str = ""):
        """Update progress by n steps."""
        self.current += n
        pct = (self.current / self.total) * 100 if self.total > 0 else 0

        if message:
            self.logger.info(f"{self.description}: [{self.current}/{self.total}] ({pct:.0f}%) - {message}")
        else:
            self.logger.info(f"{self.description}: [{self.current}/{self.total}] ({pct:.0f}%)")

    def finish(self):
        """Mark progress as complete."""
        self.current = self.total
        self.logger.info(f"{self.description}: Complete!")


# Error handling utilities


class BenchmarkError(Exception):
    """Base exception for benchmark errors."""

    pass


class ModelLoadError(BenchmarkError):
    """Error loading a model."""

    def __init__(self, model_name: str, reason: str):
        self.model_name = model_name
        self.reason = reason
        super().__init__(f"Failed to load model '{model_name}': {reason}")


class OutOfMemoryError(BenchmarkError):
    """GPU out of memory error."""

    def __init__(self, operation: str, memory_used: float, memory_total: float):
        self.operation = operation
        self.memory_used = memory_used
        self.memory_total = memory_total
        super().__init__(
            f"OOM during '{operation}': {memory_used:.1f}GB used of {memory_total:.1f}GB total"
        )


class ConfigurationError(BenchmarkError):
    """Invalid configuration error."""

    def __init__(self, param: str, value, reason: str):
        self.param = param
        self.value = value
        self.reason = reason
        super().__init__(f"Invalid configuration '{param}={value}': {reason}")


def safe_benchmark_run(func):
    """
    Decorator for safe benchmark execution with error handling.

    Catches common errors and provides helpful messages.
    """
    import functools

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        import torch

        from benchmarks.utils import cleanup_gpu_memory

        logger = get_logger(func.__module__)

        try:
            return func(*args, **kwargs)

        except torch.cuda.OutOfMemoryError as e:
            logger.error(f"GPU Out of Memory: {e}")
            logger.info("Suggestions:")
            logger.info("  - Reduce batch size with --batch-size")
            logger.info("  - Use smaller model")
            logger.info("  - Enable gradient checkpointing")
            cleanup_gpu_memory()
            return None

        except ImportError as e:
            logger.error(f"Missing dependency: {e}")
            logger.info(f"Install with: pip install {e.name}" if hasattr(e, "name") else "")
            return None

        except FileNotFoundError as e:
            logger.error(f"File not found: {e}")
            return None

        except KeyboardInterrupt:
            logger.warning("Benchmark interrupted by user")
            cleanup_gpu_memory()
            return None

        except Exception as e:
            logger.exception(f"Unexpected error: {e}")
            cleanup_gpu_memory()
            raise

    return wrapper
