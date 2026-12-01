"""Abstract interface for highlight detection engines."""
from abc import ABC, abstractmethod
from typing import List, Optional
from ai.schemas import HighlightCandidate
from pipeline.segmenter import CandidateWindow

class BaseHighlightDetector(ABC):
    """Base class for AI and deterministic highlight detectors."""

    @abstractmethod
    async def detect_highlights(
        self,
        windows: List[CandidateWindow],
        full_transcript: str,
        target_count: int,
        target_clip_duration: float,
        video_duration: float,
    ) -> List[HighlightCandidate]:
        """
        Analyzes timestamped candidate windows and returns scored highlight candidates.
        """
        pass

