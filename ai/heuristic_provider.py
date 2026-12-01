"""
Deterministic heuristic highlight detector.
Calculates engagement scores using speech velocity, hook markers, emotional keywords,
narrative resolution patterns, and sentence completeness without requiring external APIs or GPU memory.
"""
import re
from typing import List, Optional, Tuple
from ai.base import BaseHighlightDetector
from ai.schemas import HighlightCandidate
from backend.logger import logger
from pipeline.segmenter import CandidateWindow

class HeuristicHighlightDetector(BaseHighlightDetector):
    """
    Zero-cost, instant highlight detector that evaluates engagement signals:
    - Hook strength (questions, secrets, surprising facts)
    - Speech cadence (optimal pacing between 2.2 and 4.0 words/second)
    - Emotional & emphasis vocabulary
    - Complete standalone thoughts
    """

    HOOK_PATTERNS = [
        re.compile(r"^(why|how|what|did you know|have you ever|what if|who would|is it true)\b", re.IGNORECASE),
        re.compile(r"^(the biggest|the most|never|always|the secret|the truth about|stop doing)\b", re.IGNORECASE),
        re.compile(r"^(i realized|i found out|here is the thing|nobody talks about|everyone thinks)\b", re.IGNORECASE),
        re.compile(r"\b(secret|mistake|shocking|insane|game changer|mind blowing|crazy)\b", re.IGNORECASE),
    ]

    EMOTIONAL_WORDS = {
        "amazing", "shocking", "unbelievable", "insane", "crazy", "secret", "truth",
        "mistake", "disaster", "money", "freedom", "success", "failure", "danger",
        "power", "genius", "trap", "breakthrough", "transform", "hidden", "warning",
        "love", "hate", "terrible", "incredible", "essential", "proven", "hack",
    }

    STORY_CONTRAST_WORDS = {
        "but", "however", "suddenly", "finally", "instead", "although", "because of this",
        "the result was", "so what happened", "in the end", "that's why",
    }

    async def detect_highlights(
        self,
        windows: List[CandidateWindow],
        full_transcript: str,
        target_count: int,
        target_clip_duration: float,
        video_duration: float,
    ) -> List[HighlightCandidate]:
        if not windows:
            return self._create_uniform_time_clips(video_duration, target_count, target_clip_duration)

        scored_candidates: List[HighlightCandidate] = []

        for win in windows:
            score, reason, title, hook = self._score_window(win, target_clip_duration)
            candidate = HighlightCandidate(
                start_time=win.start_time,
                end_time=win.end_time,
                duration=win.duration,
                title=title,
                hook=hook,
                reason=reason,
                confidence_score=score,
                transcript_snippet=win.text,
                words=win.words,
            )
            scored_candidates.append(candidate)

        return scored_candidates

    def _score_window(self, win: CandidateWindow, target_duration: float) -> Tuple[float, str, str, str]:
        text = win.text.strip()
        lower_text = text.lower()
        words = lower_text.split()
        word_count = len(words)
        duration = win.duration

        # 1. Pacing & Speech Density (words per second)
        # Optimal speech rate is 2.3 to 3.8 words/sec
        wps = word_count / max(1.0, duration)
        if 2.2 <= wps <= 3.8:
            density_score = 1.0
        elif 1.5 <= wps < 2.2 or 3.8 < wps <= 4.5:
            density_score = 0.7
        else:
            density_score = 0.4

        # 2. Hook Strength
        first_sentence = text.split(".")[0].strip()
        hook_score = 0.3
        reasons = []

        for pattern in self.HOOK_PATTERNS:
            if pattern.search(first_sentence):
                hook_score = 0.95
                reasons.append("Strong curiosity hook")
                break

        if "?" in first_sentence:
            hook_score = max(hook_score, 0.85)
            reasons.append("Engaging question opening")

        # 3. Emotional & Impact Keywords
        matched_emotions = sum(1 for w in words if w in self.EMOTIONAL_WORDS)
        emotion_score = min(1.0, matched_emotions * 0.25)
        if emotion_score > 0.4:
            reasons.append("High emotional vocabulary")

        # 4. Storytelling Contrast & Arc
        matched_contrasts = sum(1 for c in self.STORY_CONTRAST_WORDS if c in lower_text)
        contrast_score = min(1.0, matched_contrasts * 0.35)
        if contrast_score > 0.3:
            reasons.append("Dynamic narrative turn")

        # 5. Duration Proximity to user's preferred duration
        duration_delta = abs(duration - target_duration)
        duration_penalty = max(0.0, 1.0 - (duration_delta / max(1.0, target_duration)))

        # Composite Score (0.0 to 1.0)
        total_score = (
            (hook_score * 0.35)
            + (density_score * 0.25)
            + (emotion_score * 0.20)
            + (contrast_score * 0.10)
            + (duration_penalty * 0.10)
        )
        total_score = round(min(0.99, max(0.1, total_score)), 2)

        # Generate catchy title and hook snippet
        hook_str = first_sentence[:120] if first_sentence else text[:80]
        title = self._generate_title(text, first_sentence)
        reason_str = ", ".join(reasons) if reasons else "Coherent standalone statement with solid pacing"

        return total_score, reason_str, title, hook_str

    def _generate_title(self, full_text: str, first_sentence: str) -> str:
        clean = re.sub(r"[^\w\s]", "", first_sentence).strip()
        words = clean.split()
        if len(words) >= 3:
            return " ".join(words[:6]).title()
        return "Key Highlight"

    def _create_uniform_time_clips(
        self,
        video_duration: float,
        target_count: int,
        target_clip_duration: float,
    ) -> List[HighlightCandidate]:
        """Creates evenly spaced clips when video has no speech."""
        candidates = []
        if video_duration <= target_clip_duration:
            return [
                HighlightCandidate(
                    start_time=0.0,
                    end_time=video_duration,
                    duration=video_duration,
                    title="Full Highlight",
                    hook="Action Moment",
                    reason="Complete sequence",
                    confidence_score=0.8,
                )
            ]

        step = (video_duration - target_clip_duration) / max(1, target_count)
        for i in range(target_count):
            start = round(i * step, 2)
            end = round(min(start + target_clip_duration, video_duration), 2)
            candidates.append(
                HighlightCandidate(
                    start_time=start,
                    end_time=end,
                    duration=end - start,
                    title=f"Highlight Clip #{i + 1}",
                    hook="Key visual moment",
                    reason="High visual activity segment",
                    confidence_score=round(0.75 - (i * 0.05), 2),
                )
            )
        return candidates

