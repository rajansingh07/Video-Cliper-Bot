"""Local storage management for jobs with strict path containment."""
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
from typing import List, Optional
from backend.config import settings
from backend.logger import logger

class LocalStorage:
    def __init__(self, base_dir: Optional[Path] = None):
        self.base_dir = (base_dir or settings.storage_path).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def get_job_dir(self, job_id: str) -> Path:
        """Returns the isolated directory for a specific job."""
        if not job_id or ".." in job_id or "/" in job_id or "\\" in job_id:
            raise ValueError(f"Invalid job ID traversal attempt: {job_id}")

        safe_id = "".join(c for c in job_id if c.isalnum() or c in "-_")
        if not safe_id:
            raise ValueError(f"Invalid job ID traversal attempt: {job_id}")

        job_dir = (self.base_dir / safe_id).resolve()
        # Verify path containment to prevent path traversal
        if not str(job_dir).startswith(str(self.base_dir)):
            raise ValueError(f"Invalid job ID traversal attempt: {job_id}")
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir

    def get_source_file_path(self, job_id: str, extension: str = "mp4") -> Path:
        ext = extension.lstrip(".")
        return self.get_job_dir(job_id) / f"source.{ext}"

    def get_audio_file_path(self, job_id: str) -> Path:
        return self.get_job_dir(job_id) / "audio.wav"

    def get_clips_dir(self, job_id: str) -> Path:
        clips_dir = self.get_job_dir(job_id) / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        return clips_dir

    def cleanup_job(self, job_id: str) -> bool:
        """Removes the entire job folder and its media contents."""
        try:
            job_dir = self.get_job_dir(job_id)
            if job_dir.exists():
                shutil.rmtree(job_dir, ignore_errors=True)
                logger.info(f"Cleaned up storage directory for job {job_id}")
                return True
        except Exception as e:
            logger.error(f"Error cleaning up job {job_id}: {e}")
        return False

    def get_free_disk_space_mb(self) -> int:
        """Returns available disk space on the storage volume in MB."""
        try:
            total, used, free = shutil.disk_usage(self.base_dir)
            return int(free / (1024 * 1024))
        except Exception:
            return 1024

storage_manager = LocalStorage()
