"""Tests for benchmarks/utils.py"""

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime

import pytest
import torch

from benchmarks.utils import (
    calculate_tflops,
    cleanup_gpu_memory,
    get_gpu_info,
    get_gpu_memory_gb,
    print_results_table,
    save_results,
)


class TestGetGpuInfo:
    """Tests for get_gpu_info function."""

    def test_returns_tuple(self):
        """Should return a tuple of (device_name, cuda_capability)."""
        result = get_gpu_info()
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_returns_strings(self):
        """Both elements should be strings."""
        device_name, cuda_cap = get_gpu_info()
        assert isinstance(device_name, str)
        assert isinstance(cuda_cap, str)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_returns_valid_info_when_cuda_available(self):
        """When CUDA is available, should return valid device info."""
        device_name, cuda_cap = get_gpu_info()
        assert device_name != "N/A"
        assert cuda_cap != "N/A"
        # CUDA capability should be in format "X.Y"
        assert "." in cuda_cap


class TestGetGpuMemoryGb:
    """Tests for get_gpu_memory_gb function."""

    def test_returns_float(self):
        """Should return a float."""
        result = get_gpu_memory_gb()
        assert isinstance(result, float)

    def test_returns_non_negative(self):
        """Should return non-negative value."""
        result = get_gpu_memory_gb()
        assert result >= 0.0


class TestCalculateTflops:
    """Tests for calculate_tflops function."""

    def test_basic_calculation(self):
        """Test basic TFLOPS calculation."""
        # MatMul (1024, 1024) @ (1024, 1024) in 1ms
        # FLOPS = 2 * 1024 * 1024 * 1024 = 2,147,483,648
        # TFLOPS = 2,147,483,648 / 0.001 / 1e12 = 2.147
        M, K, N = 1024, 1024, 1024
        time_ms = 1.0
        result = calculate_tflops(M, K, N, time_ms)
        expected = 2 * M * K * N / (time_ms / 1000) / 1e12
        assert abs(result - expected) < 0.001

    def test_zero_time_returns_zero(self):
        """Should return 0 when time is 0."""
        result = calculate_tflops(1024, 1024, 1024, 0.0)
        assert result == 0.0

    def test_negative_time_returns_zero(self):
        """Should return 0 when time is negative."""
        result = calculate_tflops(1024, 1024, 1024, -1.0)
        assert result == 0.0


class TestSaveResults:
    """Tests for save_results function."""

    @dataclass
    class MockResult:
        name: str
        value: float

    def test_saves_json_file(self):
        """Should save results to JSON file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "test_results.json")
            results = [self.MockResult("test1", 1.0), self.MockResult("test2", 2.0)]

            save_results(results, "test_benchmark", output_path)

            assert os.path.exists(output_path)

    def test_json_structure(self):
        """Saved JSON should have correct structure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "test_results.json")
            results = [self.MockResult("test1", 1.0)]

            save_results(results, "test_benchmark", output_path)

            with open(output_path) as f:
                data = json.load(f)

            assert "benchmark" in data
            assert "timestamp" in data
            assert "device" in data
            assert "cuda_capability" in data
            assert "results" in data
            assert data["benchmark"] == "test_benchmark"

    def test_extra_metadata(self):
        """Extra metadata should be included."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "test_results.json")
            results = [self.MockResult("test1", 1.0)]
            metadata = {"custom_key": "custom_value"}

            save_results(results, "test_benchmark", output_path, extra_metadata=metadata)

            with open(output_path) as f:
                data = json.load(f)

            assert data["metadata"]["custom_key"] == "custom_value"

    def test_creates_directory_if_not_exists(self):
        """Should create output directory if it doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "subdir", "test_results.json")
            results = [self.MockResult("test1", 1.0)]

            save_results(results, "test_benchmark", output_path)

            assert os.path.exists(output_path)


class TestCleanupGpuMemory:
    """Tests for cleanup_gpu_memory function."""

    def test_runs_without_error(self):
        """Should run without raising any errors."""
        cleanup_gpu_memory()  # Should not raise


class TestPrintResultsTable:
    """Tests for print_results_table function."""

    @dataclass
    class MockResult:
        name: str
        value: float
        category: str

    def test_prints_without_error(self, capsys):
        """Should print without raising errors."""
        results = [
            self.MockResult("test1", 1.0, "cat1"),
            self.MockResult("test2", 2.0, "cat1"),
        ]
        headers = ["Name", "Value"]
        row_formatter = lambda r: [r.name, f"{r.value:.1f}"]

        print_results_table(results, headers, row_formatter)

        captured = capsys.readouterr()
        assert "test1" in captured.out
        assert "test2" in captured.out

    def test_with_title(self, capsys):
        """Should print title when provided."""
        results = [self.MockResult("test1", 1.0, "cat1")]
        headers = ["Name", "Value"]
        row_formatter = lambda r: [r.name, f"{r.value:.1f}"]

        print_results_table(results, headers, row_formatter, title="Test Title")

        captured = capsys.readouterr()
        assert "Test Title" in captured.out

    def test_with_group_by(self, capsys):
        """Should group results when group_by is provided."""
        results = [
            self.MockResult("test1", 1.0, "cat1"),
            self.MockResult("test2", 2.0, "cat2"),
        ]
        headers = ["Name", "Value"]
        row_formatter = lambda r: [r.name, f"{r.value:.1f}"]

        print_results_table(results, headers, row_formatter, group_by="category")

        captured = capsys.readouterr()
        assert "cat1" in captured.out
        assert "cat2" in captured.out
