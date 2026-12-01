"""Local Ollama LLM highlight detector."""
import json
from typing import List, Optional
import httpx

from ai.base import BaseHighlightDetector
from ai.heuristic_provider import HeuristicHighlightDetector
from ai.schemas import HighlightCandidate
from backend.config import settings
from backend.logger import logger
from pipeline.segmenter import CandidateWindow

class OllamaHighlightDetector(BaseHighlightDetector):
    """Uses a locally hosted Ollama instance for highlight detection."""

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None):
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or settings.OLLAMA_MODEL
        self.fallback = HeuristicHighlightDetector()

    async def detect_highlights(
        self,
        windows: List[CandidateWindow],
        full_transcript: str,
        target_count: int,
        target_clip_duration: float,
        video_duration: float,
    ) -> List[HighlightCandidate]:
        if not windows:
            return await self.fallback.detect_highlights(
                windows, full_transcript, target_count, target_clip_duration, video_duration
            )

        candidate_sample = windows[:25]
        prompt_windows = [
            {"window_id": w.window_id, "start": w.start_time, "end": w.end_time, "text": w.text}
            for w in candidate_sample
        ]

        prompt = (
            f"Analyze these video transcript windows and pick the best short clips:\n{json.dumps(prompt_windows)}\n"
            "Return JSON array of items with keys: window_id, title, hook, reason, confidence_score."
        )

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                res = await client.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "format": "json",
                        "stream": False,
                    },
                )
                res.raise_for_status()
                data = res.json()
                raw_text = data.get("message", {}).get("content", "[]")
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict) and "highlights" in parsed:
                    parsed = parsed["highlights"]

                window_map = {w.window_id: w for w in candidate_sample}
                candidates = []
                for item in parsed:
                    w_id = item.get("window_id")
                    if w_id in window_map:
                        w = window_map[w_id]
                        candidates.append(HighlightCandidate(
                            start_time=w.start_time,
                            end_time=w.end_time,
                            duration=w.duration,
                            title=item.get("title", "Video Moment"),
                            hook=item.get("hook", w.text[:80]),
                            reason=item.get("reason", "Ollama selected moment"),
                            confidence_score=float(item.get("confidence_score", 0.8)),
                            transcript_snippet=w.text,
                            words=w.words,
                        ))
                if candidates:
                    return candidates

        except Exception as e:
            logger.warning(f"Ollama detection unavailable: {e}. Falling back to heuristic.")

        return await self.fallback.detect_highlights(
            windows, full_transcript, target_count, target_clip_duration, video_duration
        )

