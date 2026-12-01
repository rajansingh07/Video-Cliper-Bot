"""Audio extraction using FFmpeg for optimal speech-to-text processing."""
import asyncio
from pathlib import Path
import subprocess
from typing import Optional

from backend.logger import logger

class AudioExtractor:
    """Extracts 16kHz mono WAV audio required by speech-to-text engines."""

    @staticmethod
    async def extract_audio(
        video_path: Path,
        output_wav_path: Path,
        timeout_seconds: int = 180,
    ) -> bool:
        """
        Runs ffmpeg to rip audio track into 16kHz 16-bit PCM mono WAV.
        Returns True if audio successfully extracted, False if silent or failed.
        """
        if not video_path.exists():
            raise FileNotFoundError(f"Source video not found: {video_path}")

        output_wav_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(video_path),
            "-vn",                       # Skip video stream
            "-acodec", "pcm_s16le",      # 16-bit uncompressed PCM
            "-ar", "16000",              # 16,000 Hz sample rate
            "-ac", "1",                  # 1 channel (Mono)
            str(output_wav_path),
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
            if proc.returncode != 0:
                logger.warning(
                    f"FFmpeg audio extraction returned non-zero code {proc.returncode}: {proc.stderr.strip()}"
                )
                return False

            if not output_wav_path.exists() or output_wav_path.stat().st_size < 1000:
                logger.warning(f"Audio file {output_wav_path.name} was not generated or is empty.")
                return False

            return True

        except subprocess.TimeoutExpired:
            logger.error(f"FFmpeg audio extraction timed out for {video_path.name}")
            return False
        except Exception as e:
            logger.error(f"Failed to extract audio from {video_path.name}: {e}")
            return False

