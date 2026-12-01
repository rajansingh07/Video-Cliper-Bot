"""Accurate video cutting using FFmpeg while preserving audio/video synchronization."""
import asyncio
from pathlib import Path
import subprocess

from backend.logger import logger

class VideoClipper:
    """Handles lossless or fast re-encoded temporal cutting."""

    @staticmethod
    async def cut_segment(
        source_path: Path,
        output_path: Path,
        start_time: float,
        duration: float,
        timeout_seconds: int = 120,
    ) -> bool:
        """
        Cuts exact segment from source video using FFmpeg.
        Places -ss before -i for fast seek, with frame-accurate cut.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-ss", f"{start_time:.2f}",
            "-t", f"{duration:.2f}",
            "-i", str(source_path),
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-c:a", "aac",
            "-b:a", "128k",
            "-avoid_negative_ts", "make_zero",
            str(output_path),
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
            return proc.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0
        except Exception as e:
            logger.error(f"Error cutting segment from {source_path}: {e}")
            return False
