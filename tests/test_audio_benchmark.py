"""Tests for benchmarks/audio_benchmark.py"""

import numpy as np
import pytest

from benchmarks.audio_benchmark import (
    AUDIOGEN_MODEL_CONFIGS,
    STT_MODEL_CONFIGS,
    TTS_MODEL_CONFIGS,
    AudioGenResult,
    STTResult,
    TTSResult,
    generate_test_audio,
)


class TestModelConfigs:
    """Tests for model configuration dictionaries."""

    def test_stt_model_configs_not_empty(self):
        """STT model configs should not be empty."""
        assert len(STT_MODEL_CONFIGS) > 0

    def test_tts_model_configs_not_empty(self):
        """TTS model configs should not be empty."""
        assert len(TTS_MODEL_CONFIGS) > 0

    def test_audiogen_model_configs_not_empty(self):
        """AudioGen model configs should not be empty."""
        assert len(AUDIOGEN_MODEL_CONFIGS) > 0

    def test_stt_configs_have_required_precisions(self):
        """Each STT model should have fp16 or bf16 config."""
        for model_name, config in STT_MODEL_CONFIGS.items():
            assert "fp16" in config or "bf16" in config, f"{model_name} missing precision config"

    def test_tts_configs_have_required_precisions(self):
        """Each TTS model should have fp16 or bf16 config."""
        for model_name, config in TTS_MODEL_CONFIGS.items():
            assert "fp16" in config or "bf16" in config, f"{model_name} missing precision config"

    def test_audiogen_configs_have_required_precisions(self):
        """Each AudioGen model should have fp16 or bf16 config."""
        for model_name, config in AUDIOGEN_MODEL_CONFIGS.items():
            assert "fp16" in config or "bf16" in config, f"{model_name} missing precision config"


class TestGenerateTestAudio:
    """Tests for generate_test_audio function."""

    def test_returns_numpy_array(self):
        """Should return a numpy array."""
        audio = generate_test_audio()
        assert isinstance(audio, np.ndarray)

    def test_correct_duration(self):
        """Should return audio of correct duration."""
        duration = 5.0
        sample_rate = 16000
        audio = generate_test_audio(duration_sec=duration, sample_rate=sample_rate)

        expected_samples = int(sample_rate * duration)
        assert len(audio) == expected_samples

    def test_correct_dtype(self):
        """Should return float32 audio."""
        audio = generate_test_audio()
        assert audio.dtype == np.float32

    def test_normalized_range(self):
        """Audio should be normalized to [-1, 1] range."""
        audio = generate_test_audio()
        assert np.max(np.abs(audio)) <= 1.0

    def test_different_durations(self):
        """Should handle different durations."""
        for duration in [1.0, 5.0, 10.0, 30.0]:
            audio = generate_test_audio(duration_sec=duration)
            expected_samples = int(16000 * duration)
            assert len(audio) == expected_samples

    def test_different_sample_rates(self):
        """Should handle different sample rates."""
        for sample_rate in [8000, 16000, 22050, 44100]:
            audio = generate_test_audio(duration_sec=1.0, sample_rate=sample_rate)
            assert len(audio) == sample_rate


class TestSTTResult:
    """Tests for STTResult dataclass."""

    def test_creation(self):
        """Should create STTResult with all fields."""
        result = STTResult(
            model="whisper-small",
            precision="fp16",
            audio_duration_sec=10.0,
            processing_time_sec=1.5,
            rtfx=6.67,
            vram_gb=2.5,
            sample_rate=16000,
            timestamp="2024-01-01T00:00:00",
        )

        assert result.model == "whisper-small"
        assert result.precision == "fp16"
        assert result.audio_duration_sec == 10.0
        assert result.processing_time_sec == 1.5
        assert result.rtfx == 6.67
        assert result.vram_gb == 2.5
        assert result.sample_rate == 16000


class TestTTSResult:
    """Tests for TTSResult dataclass."""

    def test_creation(self):
        """Should create TTSResult with all fields."""
        result = TTSResult(
            model="bark-small",
            precision="fp16",
            text_length=100,
            audio_duration_sec=5.0,
            processing_time_sec=2.0,
            rtfx=2.5,
            vram_gb=4.0,
            sample_rate=24000,
            timestamp="2024-01-01T00:00:00",
        )

        assert result.model == "bark-small"
        assert result.text_length == 100
        assert result.audio_duration_sec == 5.0


class TestAudioGenResult:
    """Tests for AudioGenResult dataclass."""

    def test_creation(self):
        """Should create AudioGenResult with all fields."""
        result = AudioGenResult(
            model="musicgen-small",
            precision="fp16",
            prompt_length=50,
            audio_duration_sec=10.0,
            processing_time_sec=5.0,
            rtfx=2.0,
            vram_gb=6.0,
            sample_rate=32000,
            timestamp="2024-01-01T00:00:00",
        )

        assert result.model == "musicgen-small"
        assert result.prompt_length == 50
        assert result.rtfx == 2.0
