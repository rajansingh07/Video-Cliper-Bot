"""
Standalone worker process for horizontal scaling.
Can be deployed to an independent worker container on Railway or a VPS.
"""
import asyncio
import signal
import sys
from backend.config import settings
from backend.logger import logger
from database.models import JobStatus
from database.repository import DatabaseManager, JobRepository
from pipeline.orchestrator import PipelineOrchestrator

class StandaloneWorker:
    """Polls database for pending jobs and runs pipeline."""

    def __init__(self):
        self.db_mgr = DatabaseManager()
        self.repo = JobRepository(self.db_mgr)
        self.orchestrator = PipelineOrchestrator(self.repo)
        self._running = False

    async def start(self):
        await self.db_mgr.init_db()
        self._running = True
        logger.info(f"Standalone Clipper Worker started. Polling for pending jobs...")

        while self._running:
            try:
                job = await self.repo.get_next_pending_job()
                if job:
                    logger.info(f"Processing job {job.id} for user {job.user_id}")
                    try:
                        await self.orchestrator.run_pipeline(job.id)
                    except Exception as e:
                        logger.error(f"Standalone worker error on job {job.id}: {e}")
                else:
                    await asyncio.sleep(3)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Standalone worker loop error: {e}")
                await asyncio.sleep(5)

    async def stop(self):
        self._running = False
        await self.db_mgr.close()
        logger.info("Standalone worker stopped.")

async def main():
    worker = StandaloneWorker()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.create_task(worker.stop()))
        except NotImplementedError:
            pass  # Windows signal handling

    try:
        await worker.start()
    except KeyboardInterrupt:
        await worker.stop()

if __name__ == "__main__":
    asyncio.run(main())

