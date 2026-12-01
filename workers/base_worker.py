"""Abstract worker interface for processing clipper jobs."""
from abc import ABC, abstractmethod

class BaseWorker(ABC):
    @abstractmethod
    async def start(self):
        """Starts worker loop."""
        pass

    @abstractmethod
    async def stop(self):
        """Stops worker gracefully."""
        pass

    @abstractmethod
    async def submit_job(self, job_id: str):
        """Enqueues job for execution."""
        pass

