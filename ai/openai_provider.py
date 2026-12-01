"""OpenAI and compatible API highlight detector."""
import json
from typing import List, Optional
import httpx

from ai.base import BaseHighlightDetector
from ai.heuristic_provider import HeuristicHighlightDetector
from ai.schemas import HighlightCandidate
from backend.config import settings
from backend.logger import logger
from pipeline.segmenter import CandidateWindow

class OpenAIHighlightDetector(BaseHighlightDetector):
    """Detects highlights using OpenAI or OpenAI-compatible endpoints."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or settings.OPENAI_API_KEY
        self.model = model or settings.OPENAI_MODEL
        self.fallback = HeuristicHighlightDetector()

    async def detect_highlights(
        self,
        windows: List[CandidateWindow],
        full_transcript: str,
        target_count: int,
        target_clip_duration: float,
        video_duration: float,
    ) -> List[HighlightCandidate]:
        if not self.api_key:
            logger.warning("OpenAI API key not set. Falling back to heuristic.")
            return await self.fallback.detect_highlights(
                windows, full_transcript, target_count, target_clip_duration, video_duration
            )

        if not windows:
            return await self.fallback.detect_highlights(
                windows, full_transcript, target_count, target_clip_duration, video_duration
            )

        candidate_sample = windows[:30]
        prompt_windows = [
            {"window_id": w.window_id, "start": w.start_time, "end": w.end_time, "text": w.text}
            for w in candidate_sample
        ]

        messages = [
            {
                "role": "system",
                "content": (
                    "You are an AI video editor selecting viral highlights for TikTok and Reels. "
                    "Analyze transcript windows and pick moments with hooks, emotion, and clear takeaways. "
                    "Respond with a JSON object containing a 'highlights' list."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Select the best candidate windows from this list:\n{json.dumps(prompt_windows)}\n"
                    "Output format: {\"highlights\": [{\"window_id\": int, \"title\": str, \"hook\": str, \"reason\": str, \"confidence_score\": float}]}"
                ),
            },
        ]

        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                res = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.model,
                        "messages": messages,
                        "response_format": {"type": "json_object"},
                        "temperature": 0.2,
                    },
                )
                res.raise_for_status()
                data = res.json()
                content = json.loads(data["choices"][0]["message"]["content"])
                items = content.get("highlights", [])

                window_map = {w.window_id: w for w in candidate_sample}
                candidates = []
                for item in items:
                    w_id = item.get("window_id")
                    if w_id in window_map:
                        w = window_map[w_id]
                        candidates.append(HighlightCandidate(
                            start_time=w.start_time,
                            end_time=w.end_time,
                            duration=w.duration,
                            title=item.get("title", "Key Highlight"),
                            hook=item.get("hook", w.text[:80]),
                            reason=item.get("reason", "AI selected moment"),
                            confidence_score=float(item.get("confidence_score", 0.85)),
                            transcript_snippet=w.text,
                            words=w.words,
                        ))

                if candidates:
                    return candidates

        except Exception as e:
            logger.error(f"OpenAI highlight detection error: {e}")

        return await self.fallback.detect_highlights(
            windows, full_transcript, target_count, target_clip_duration, video_duration
        )

