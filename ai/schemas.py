"""Pydantic schemas and dataclasses for highlight candidates and analysis results."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

class HighlightCandidate(BaseModel):
    """Represents a potential viral or engaging short-form clip candidate."""
    start_time: float = Field(..., description="Start timestamp in seconds")
    end_time: float = Field(..., description="End timestamp in seconds")
    duration: float = Field(..., description="Duration in seconds")
    title: str = Field(..., max_length=120, description="Short punchy title for TikTok/Reels")
    hook: str = Field(..., max_length=200, description="First attention-grabbing line")
    reason: str = Field(..., description="Why this moment is engaging or viral")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Quality score from 0.0 to 1.0")
    transcript_snippet: str = Field(default="", description="Text of the candidate window")
    words: List[Dict[str, Any]] = Field(default_factory=list, description="Word-level timestamps")

class HighlightDetectionResult(BaseModel):
    """Aggregate result from highlight detection engine."""
    provider: str
    total_candidates_evaluated: int
    selected_highlights: List[HighlightCandidate]

