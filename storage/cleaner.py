"""Background cleaner that purges stale job directories."""
import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
from backend.config import settings
from backend.logger import logger
from storage.local_storage import storage_manager

class StorageCleaner:
    def __init__(self, retention_hours: int = 2):
        self.retention_hours = retention_hours

    def purge_expired_directories(self) -> int:
        """Finds and deletes job directories older than retention_hours."""
        cleaned_count = 0
        now = datetime.now(timezone.utc)
        threshold = now - timedelta(hours=self.retention_hours)

        base_dir = storage_manager.base_dir
        if not base_dir.exists():
            return 0

        for item in base_dir.iterdir():
            if item.is_dir():
                try:
                    mtime = datetime.fromtimestamp(item.stat().st_mtime, timezone.utc)
                    if mtime < threshold:
                        shutil.rmtree(item, ignore_errors=True)
                        cleaned_count += 1
                        logger.info(f"Purged expired storage directory: {item.name}")
                except Exception as e:
                    logger.warning(f"Could not purge directory {item.name}: {e}")
        return cleaned_count

    async def run_periodic_cleaner(self, interval_minutes: int = 30):
        """Asynchronous loop for background cleanup."""
        logger.info(f"Storage cleaner started (retention: {self.retention_hours}h, interval: {interval_minutes}m)")
        while True:
            try:
                purged = self.purge_expired_directories()
                if purged > 0:
                    logger.info(f"Cleaned {purged} expired job folders.")
            except Exception as e:
                logger.error(f"Error in storage cleaner task: {e}")
            await asyncio.sleep(interval_minutes * 60)

