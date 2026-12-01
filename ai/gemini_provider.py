"""Google Gemini API highlight detector using structured JSON output."""
import json
from typing import List, Optional
import httpx

from ai.base import BaseHighlightDetector
from ai.heuristic_provider import HeuristicHighlightDetector
from ai.schemas import HighlightCandidate
from backend.config import settings
from backend.logger import logger
from pipeline.segmenter import CandidateWindow

class GeminiHighlightDetector(BaseHighlightDetector):
    """Uses Google Gemini 2.0 Flash / 1.5 Flash to detect the most viral moments."""

    GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or settings.GEMINI_API_KEY
        self.model = model or settings.GEMINI_MODEL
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
            logger.warning("Gemini API key is not set. Falling back to heuristic detector.")
            return await self.fallback.detect_highlights(
                windows, full_transcript, target_count, target_clip_duration, video_duration
            )

        if not windows:
            return await self.fallback.detect_highlights(
                windows, full_transcript, target_count, target_clip_duration, video_duration
            )

        # Prepare top 20 candidate windows to fit prompt context cleanly and keep latency low
        candidate_sample = windows[:30]
        prompt_windows = [
            {
                "window_id": w.window_id,
                "start_time": w.start_time,
                "end_time": w.end_time,
                "duration": w.duration,
                "text": w.text,
            }
            for w in candidate_sample
        ]

        system_instruction = (
            "You are an expert viral video editor and content strategist for TikTok, YouTube Shorts, and Instagram Reels. "
            "Analyze the provided candidate transcript windows and select the most engaging moments that work as standalone clips. "
            "Evaluate strong curiosity hooks, clear narrative arc or punchline, emotion, and completeness. "
            "Return valid JSON array matching the requested schema."
        )

        user_content = (
            f"Select up to {target_count * 2} candidate windows from this list:\n"
            f"{json.dumps(prompt_windows, indent=2)}\n\n"
            "Return a JSON array of objects with keys:\n"
            "- window_id (integer from input)\n"
            "- title (catchy 3-6 word title for short-form video)\n"
            "- hook (the opening line or premise that grabs attention)\n"
            "- reason (why this moment works as a viral clip)\n"
            "- confidence_score (float between 0.1 and 1.0)\n"
            "Respond ONLY with raw JSON."
        )

        url = f"{self.GEMINI_API_URL.format(model=self.model)}?key={self.api_key}"
        payload = {
            "contents": [{"parts": [{"text": f"{system_instruction}\n\n{user_content}"}]}],
            "generationConfig": {
                "temperature": 0.2,
                "response_mime_type": "application/json",
            },
        }

        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                res = await client.post(url, json=payload)
                res.raise_for_status()
                data = res.json()
                text_out = data["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(text_out)

                candidates = []
                window_map = {w.window_id: w for w in candidate_sample}

                for item in parsed:
                    w_id = item.get("window_id")
                    if w_id in window_map:
                        w = window_map[w_id]
                        candidates.append(HighlightCandidate(
                            start_time=w.start_time,
                            end_time=w.end_time,
                            duration=w.duration,
                            title=item.get("title", "Top Highlight"),
                            hook=item.get("hook", w.text[:80]),
                            reason=item.get("reason", "Selected by AI for high engagement"),
                            confidence_score=float(item.get("confidence_score", 0.85)),
                            transcript_snippet=w.text,
                            words=w.words,
                        ))

                if candidates:
                    return candidates

        except Exception as e:
            logger.error(f"Gemini API highlight detection failed: {e}. Falling back to heuristic.")

        return await self.fallback.detect_highlights(
            windows, full_transcript, target_count, target_clip_duration, video_duration
        )

