"""Candidate clip data structures."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from probe.timeline import WordToken

@dataclass
class CandidateClip:
    candidate_id: str
    start_time: float
    end_time: float
    duration: float
    signal_score: float
    peak_time: float
    text: str
    words: List[WordToken] = field(default_factory=list)
    keyframe_timestamps: List[float] = field(default_factory=list)
    keyframe_paths: List[str] = field(default_factory=list)
    algorithm_source: str = "ensemble"
    per_detector_scores: Dict[str, float] = field(default_factory=dict)

    # LLM rerank fields (populated in stage d)
    title: Optional[str] = None
    llm_score: Optional[float] = None
    final_score: Optional[float] = None
    reason: Optional[str] = None
    rejection: bool = False
    llm_confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.candidate_id,
            "start": round(self.start_time, 2),
            "end": round(self.end_time, 2),
            "duration": round(self.duration, 2),
            "signal_score": round(self.signal_score, 3),
            "final_score": round(self.final_score if self.final_score is not None else self.signal_score, 3),
            "title": self.title or f"Clip ({self.duration:.1f}s)",
            "text": self.text,
            "algorithm": self.algorithm_source,
            "reason": self.reason or "High multi-modal engagement peak",
        }
