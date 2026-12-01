"""Audio extraction and deterministic audio signal analysis (silence, energy, peaks)."""
import asyncio
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, List, Optional, Tuple
import wave
import numpy as np

from backend.logger import logger

@dataclass
class SilenceInterval:
    start: float
    end: float
    duration: float

@dataclass
class AudioAnalysisResult:
    duration_seconds: float
    silence_intervals: List[SilenceInterval] = field(default_factory=list)
    time_points: List[float] = field(default_factory=list)  # timestamps for each subwindow
    energy_db_values: List[float] = field(default_factory=list)  # RMS energy in dBFS
    overall_mean_db: float = -60.0
    overall_std_db: float = 0.0

    def get_window_features(self, start_time: float, end_time: float) -> Dict[str, float]:
        """Calculates silence ratio, energy variation, and loudness peak count within a window."""
        duration = max(0.1, end_time - start_time)

        # 1. Silence ratio
        silence_sec = 0.0
        for s in self.silence_intervals:
            # Overlap between [s.start, s.end] and [start_time, end_time]
            overlap_s = max(start_time, s.start)
            overlap_e = min(end_time, s.end)
            if overlap_e > overlap_s:
                silence_sec += (overlap_e - overlap_s)
        silence_ratio = min(1.0, silence_sec / duration)

        # 2. Subwindow energy variance and peaks
        window_energies = []
        for t, db in zip(self.time_points, self.energy_db_values):
            if start_time <= t <= end_time:
                window_energies.append(db)

        if len(window_energies) >= 1:
            arr = np.array(window_energies)
            mean_db = float(np.mean(arr))
            std_db = float(np.std(arr)) if len(arr) > 1 else 0.0
            peak_threshold = mean_db + (1.2 * max(2.0, std_db))
            peak_count = int(np.sum(arr > peak_threshold)) if len(arr) > 1 else 0
        else:
            mean_db = -90.0
            std_db = 0.0
            peak_count = 0

        return {
            "silence_ratio": round(silence_ratio, 3),
            "mean_energy_db": round(mean_db, 2),
            "energy_variance": round(std_db, 2),
            "peak_count": peak_count,
        }

class AudioAnalyzer:
    """Extracts and analyzes audio tracks deterministically using FFmpeg and NumPy."""

    @staticmethod
    async def extract_audio_wav(
        video_path: Path,
        output_wav: Path,
        sample_rate: int = 16000,
        timeout_seconds: int = 180,
    ) -> bool:
        """Extracts 16kHz mono 16-bit PCM WAV audio."""
        if not video_path.exists():
            raise FileNotFoundError(f"Source video not found: {video_path}")

        output_wav.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(video_path),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", str(sample_rate),
            "-ac", "1",
            str(output_wav),
        ]

        def _run():
            return subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )

        try:
            proc = await asyncio.to_thread(_run)
            return proc.returncode == 0 and output_wav.exists() and output_wav.stat().st_size > 1000
        except Exception as e:
            logger.error(f"Failed to extract audio from {video_path}: {e}")
            return False

    @classmethod
    def detect_silence_ffmpeg(
        cls,
        audio_path: Path,
        noise_threshold_db: float = -30.0,
        min_silence_sec: float = 0.5,
    ) -> List[SilenceInterval]:
        """Uses FFmpeg silencedetect filter to find silence timestamps."""
        if not audio_path.exists():
            return []

        cmd = [
            "ffmpeg",
            "-i", str(audio_path),
            "-af", f"silencedetect=noise={noise_threshold_db}dB:d={min_silence_sec}",
            "-f", "null",
            "-",
        ]

        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )

        silence_intervals: List[SilenceInterval] = []
        silence_start_re = re.compile(r"silence_start:\s*([0-9.]+)")
        silence_end_re = re.compile(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)")

        cur_start: Optional[float] = None
        for line in proc.stderr.splitlines():
            start_m = silence_start_re.search(line)
            if start_m:
                cur_start = float(start_m.group(1))

            end_m = silence_end_re.search(line)
            if end_m and cur_start is not None:
                end_t = float(end_m.group(1))
                dur = float(end_m.group(2))
                silence_intervals.append(SilenceInterval(
                    start=round(cur_start, 2),
                    end=round(end_t, 2),
                    duration=round(dur, 2),
                ))
                cur_start = None

        return silence_intervals

    @classmethod
    def analyze_audio_file(
        cls,
        audio_path: Path,
        subwindow_sec: float = 0.5,
    ) -> AudioAnalysisResult:
        """
        Reads WAV file in streaming chunks, calculates RMS energy envelope in dBFS,
        and identifies silence intervals.
        """
        if not audio_path.exists():
            return AudioAnalysisResult(duration_seconds=0.0)

        silence_intervals = cls.detect_silence_ffmpeg(audio_path)

        time_points: List[float] = []
        energy_db_values: List[float] = []
        total_duration = 0.0

        try:
            with wave.open(str(audio_path), "rb") as wf:
                sample_rate = wf.getframerate()
                num_channels = wf.getnchannels()
                sample_width = wf.getsampwidth()
                total_frames = wf.getnframes()
                total_duration = total_frames / float(sample_rate)

                chunk_size = int(sample_rate * subwindow_sec)
                cur_frame = 0

                dtype = np.int16 if sample_width == 2 else np.int8

                while cur_frame < total_frames:
                    frames_to_read = min(chunk_size, total_frames - cur_frame)
                    raw_data = wf.readframes(frames_to_read)
                    if not raw_data:
                        break

                    data = np.frombuffer(raw_data, dtype=dtype)
                    if num_channels > 1:
                        data = data.reshape(-1, num_channels)[:, 0]

                    # Compute RMS
                    if len(data) > 0:
                        float_data = data.astype(np.float32) / 32768.0
                        rms = float(np.sqrt(np.mean(float_data ** 2)))
                        # Convert to dBFS (max 0 dBFS, min -90 dBFS)
                        db = 20.0 * math.log10(max(rms, 1e-4))
                        db = max(-90.0, min(0.0, db))
                    else:
                        db = -90.0

                    t_sec = round((cur_frame + frames_to_read / 2) / sample_rate, 2)
                    time_points.append(t_sec)
                    energy_db_values.append(round(db, 2))

                    cur_frame += frames_to_read

        except Exception as e:
            logger.warning(f"Error reading WAV energy for {audio_path}: {e}")

        if energy_db_values:
            overall_mean = float(np.mean(energy_db_values))
            overall_std = float(np.std(energy_db_values))
        else:
            overall_mean = -50.0
            overall_std = 0.0

        return AudioAnalysisResult(
            duration_seconds=round(total_duration, 2),
            silence_intervals=silence_intervals,
            time_points=time_points,
            energy_db_values=energy_db_values,
            overall_mean_db=round(overall_mean, 2),
            overall_std_db=round(overall_std, 2),
        )
