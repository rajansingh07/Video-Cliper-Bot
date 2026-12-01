"""Video downloader for Telegram uploads and external URLs via yt-dlp."""
import asyncio
from pathlib import Path
import subprocess
from typing import Any, Callable, Dict, Optional
from urllib.parse import urlparse
import yt_dlp

from backend.config import settings
from backend.logger import logger
from pipeline.validator import MediaValidator, SecurityValidator
from storage.local_storage import storage_manager

class Downloader:
    """Manages secure downloads of videos from Telegram or web URLs."""

    @staticmethod
    async def download_from_url(
        url: str,
        job_id: str,
        progress_callback: Optional[Callable[[int, str], Any]] = None,
    ) -> Dict[str, Any]:
        """
        Downloads a video using yt-dlp with strict format limits, timeouts, and size caps.
        Returns dict with file_path, title, duration, size_bytes.
        """
        is_safe, error_msg = SecurityValidator.validate_url(url)
        if not is_safe:
            raise ValueError(f"Security check failed: {error_msg}")

        job_dir = storage_manager.get_job_dir(job_id)
        output_template = str(job_dir / "source.%(ext)s")

        if progress_callback:
            await progress_callback(10, "Extracting video metadata...")

        # yt-dlp configuration optimized for Railway / low CPU & RAM
        ydl_opts = {
            "outtmpl": output_template,
            # Prefer 720p or lower to conserve RAM, CPU, and disk space
            "format": "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[ext=mp4]/best",
            "merge_output_format": "mp4",
            "max_filesize": settings.MAX_FILE_SIZE_MB * 1024 * 1024,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "socket_timeout": 30,
            "retries": 3,
        }

        # Run extraction in asyncio thread pool so we don't block the event loop
        def _extract_and_download():
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if not info:
                    raise ValueError("Could not retrieve video stream information.")

                duration = float(info.get("duration") or 0.0)
                if duration > settings.MAX_VIDEO_DURATION_SECONDS:
                    max_min = settings.MAX_VIDEO_DURATION_SECONDS // 60
                    raise ValueError(f"Video duration ({duration/60:.1f}m) exceeds limit of {max_min} minutes.")

                title = info.get("title", "Online Video")
                # Now download
                ydl.download([url])
                return info

        if progress_callback:
            await progress_callback(20, "Downloading source video...")

        info = await asyncio.to_thread(_extract_and_download)

        # Locate downloaded source file
        downloaded_file = None
        for candidate in job_dir.glob("source.*"):
            if candidate.suffix.lower() in [".mp4", ".mkv", ".webm"]:
                downloaded_file = candidate
                break

        if not downloaded_file or not downloaded_file.exists():
            raise FileNotFoundError("Video download completed but output file could not be found.")

        # Ensure file is MP4 container for seamless downstream FFmpeg processing
        final_mp4 = job_dir / "source.mp4"
        if downloaded_file != final_mp4:
            if final_mp4.exists():
                final_mp4.unlink()
            downloaded_file.rename(final_mp4)
            downloaded_file = final_mp4

        # Validate with FFprobe
        is_valid, validation_err, meta = MediaValidator.validate_video_file(downloaded_file)
        if not is_valid:
            downloaded_file.unlink(missing_ok=True)
            raise ValueError(f"Downloaded media is invalid: {validation_err}")

        return {
            "file_path": downloaded_file,
            "title": info.get("title", "Video"),
            "duration": meta.get("duration", 0.0),
            "size_bytes": downloaded_file.stat().st_size,
        }

    @staticmethod
    async def save_telegram_video(
        file_path_on_disk: Path,
        job_id: str,
        original_filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Processes and validates an uploaded Telegram video file.
        """
        job_dir = storage_manager.get_job_dir(job_id)
        target_path = job_dir / "source.mp4"

        if file_path_on_disk != target_path:
            if target_path.exists():
                target_path.unlink()
            file_path_on_disk.rename(target_path)

        is_valid, err_msg, meta = MediaValidator.validate_video_file(target_path)
        if not is_valid:
            target_path.unlink(missing_ok=True)
            raise ValueError(f"Uploaded video invalid: {err_msg}")

        return {
            "file_path": target_path,
            "title": original_filename or "Uploaded Video",
            "duration": meta.get("duration", 0.0),
            "size_bytes": target_path.stat().st_size,
        }

