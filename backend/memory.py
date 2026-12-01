"""Memory monitoring utilities for tracking RSS memory across pipeline stages."""
import os
import psutil
from backend.logger import logger


def log_memory_usage(stage_name: str) -> float:
    """
    Logs process RSS memory and overall available system memory in MB.
    Returns current RSS in megabytes.
    """
    try:
        proc = psutil.Process(os.getpid())
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        available_mb = psutil.virtual_memory().available / (1024 * 1024)
        logger.info(f"[Memory] {stage_name} -> Process RSS: {rss_mb:.1f} MB | System Available: {available_mb:.1f} MB")
        return rss_mb
    except Exception as e:
        logger.debug(f"Failed to inspect memory metrics: {e}")
        return 0.0


def get_available_memory_mb() -> float:
    """Returns available system memory in megabytes."""
    try:
        return psutil.virtual_memory().available / (1024 * 1024)
    except Exception:
        return 1024.0
