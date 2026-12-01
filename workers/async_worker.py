"""
In-process lightweight asynchronous worker.
Designed for Railway Free Plan and single-container deployments where memory is constrained (<=512MB RAM).
Executes jobs sequentially using an internal asyncio.Queue and concurrency semaphore.
"""
import asyncio
from typing import Any, Callable, Coroutine, Dict, Optional

from backend.config import settings
from backend.logger import logger
from database.models import JobStatus
from database.repository import JobRepository
from pipeline.orchestrator import PipelineOrchestrator
from workers.base_worker import BaseWorker

class AsyncJobWorker(BaseWorker):
    """
    Lightweight in-process worker executing jobs sequentially.
    Ensures that low-resource containers do not run multiple concurrent FFmpeg or Whisper processes.
    """

    def __init__(
        self,
        repo: JobRepository,
        on_progress_update: Optional[Callable[[str, int, str], Coroutine[Any, Any, None]]] = None,
        on_clip_delivery: Optional[Callable[[str, Dict[str, Any]], Coroutine[Any, Any, None]]] = None,
    ):
        self.repo = repo
        self.orchestrator = PipelineOrchestrator(repo)
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.on_progress_update = on_progress_update
        self.on_clip_delivery = on_clip_delivery
        self._running = False
        self._worker_task: Optional[asyncio.Task] = None
        self._semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_JOBS)

    async def start(self):
        """Starts background queue listener."""
        if self._running:
            return
        self._running = True
        self._worker_task = asyncio.create_task(self._worker_loop())
        logger.info(f"In-process AsyncJobWorker started (concurrency={settings.MAX_CONCURRENT_JOBS}).")

    async def stop(self):
        """Stops worker gracefully."""
        self._running = False
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        logger.info("In-process AsyncJobWorker stopped.")

    async def submit_job(self, job_id: str):
        """Pushes job ID to worker queue."""
        await self.queue.put(job_id)
        logger.info(f"Job {job_id} enqueued in async worker.")

    async def _worker_loop(self):
        """Pulls and executes jobs sequentially."""
        while self._running:
            try:
                job_id = await self.queue.get()
                logger.info(f"Async worker picked up job {job_id}")

                async with self._semaphore:
                    await self._process_single_job(job_id)

                self.queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Worker loop encountered unexpected error: {e}", exc_info=True)
                await asyncio.sleep(1)

    async def _process_single_job(self, job_id: str):
        job = await self.repo.get_job(job_id)
        if not job or job.status == JobStatus.CANCELLED:
            logger.info(f"Job {job_id} was cancelled or not found. Skipping.")
            return

        async def _progress(pct: int, stage_text: str):
            if self.on_progress_update:
                try:
                    await self.on_progress_update(job_id, pct, stage_text)
                except Exception as e:
                    logger.warning(f"Failed to send progress update for job {job_id}: {e}")

        async def _clip_ready(clip_data: Dict[str, Any]):
            if self.on_clip_delivery:
                try:
                    await self.on_clip_delivery(job_id, clip_data)
                except Exception as e:
                    logger.error(f"Failed to deliver clip for job {job_id}: {e}")

        try:
            await self.orchestrator.run_pipeline(
                job_id=job_id,
                on_progress=_progress,
                on_clip_ready=_clip_ready,
            )
        except Exception as e:
            logger.error(f"Job execution failed for {job_id}: {e}")
            if self.on_progress_update:
                try:
                    await self.on_progress_update(job_id, 0, f"Error: {str(e)}")
                except Exception:
                    pass

