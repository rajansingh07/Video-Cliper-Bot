"""Tests for audio analysis (energy, RMS dBFS, silence detection)."""
import math
from pathlib import Path
import struct
import wave
import pytest

from pipeline.audio import AudioAnalysisResult, AudioAnalyzer, SilenceInterval

def create_synthetic_wav(path: Path, duration_sec: float = 3.0, sample_rate: int = 16000):
    """Creates synthetic WAV with 1 second tone, 1 second silence, 1 second tone."""
    total_frames = int(sample_rate * duration_sec)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)

        frames = bytearray()
        for i in range(total_frames):
            t = i / sample_rate
            # Silence between 1.0s and 2.0s
            if 1.0 <= t <= 2.0:
                val = 0
            else:
                val = int(16000 * math.sin(2 * math.pi * 440 * t))
            frames.extend(struct.pack("<h", val))

        wf.writeframes(frames)

def test_analyze_audio_file(tmp_path: Path):
    wav_file = tmp_path / "test_energy.wav"
    create_synthetic_wav(wav_file, duration_sec=3.0)

    analysis = AudioAnalyzer.analyze_audio_file(wav_file, subwindow_sec=0.25)
    assert analysis.duration_seconds >= 2.9
    assert len(analysis.energy_db_values) > 0
    assert len(analysis.time_points) == len(analysis.energy_db_values)

    # Window covering tone (0.0 to 0.8s) should have high energy
    tone_features = analysis.get_window_features(0.0, 0.8)
    assert tone_features["mean_energy_db"] > -30.0

    # Window covering silence (1.2 to 1.8s) should have lower energy
    silence_features = analysis.get_window_features(1.2, 1.8)
    assert silence_features["mean_energy_db"] < -60.0
