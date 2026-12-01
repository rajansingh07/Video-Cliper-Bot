"""Speech Story algorithm profile (podcasts, interviews, lectures, motivational)."""
import re
from typing import Tuple
import numpy as np

from algos.base import BaseAlgorithm
from probe.sampler import ProbeSummary
from probe.timeline import TimelineFeatures

class SpeechStoryAlgorithm(BaseAlgorithm):
    """Specializes in verbal narrative arc, hooks, questions, and conclusions."""

    HOOK_PATTERNS = [
        re.compile(r"\b(here is why|here's why|the biggest mistake|you need to know)\b", re.IGNORECASE),
        re.compile(r"\b(the secret is|let me explain|nobody tells you|the truth about)\b", re.IGNORECASE),
        re.compile(r"\b(why does|how can|what if|did you know|have you ever)\b", re.IGNORECASE),
        re.compile(r"\b(that is why|the main lesson|in conclusion|remember this)\b", re.IGNORECASE),
    ]

    def __init__(self):
        super().__init__("speech_story")

    def fit(self, timeline: TimelineFeatures, probe: ProbeSummary) -> float:
        # High fit for high speech ratio, high WPM, and low background music
        speech_term = min(1.0, probe.speech_ratio / 0.55)
        wpm_term = min(1.0, probe.words_per_min / 115.0)
        non_music_term = 1.0 - probe.music_ratio

        fit_score = (0.50 * speech_term) + (0.35 * wpm_term) + (0.15 * non_music_term)
        return float(np.clip(fit_score, 0.0, 1.0))

    def score_timeline(self, timeline: TimelineFeatures) -> Tuple[np.ndarray, np.ndarray]:
        n = timeline.duration_seconds
        scores = np.zeros(n, dtype=np.float32)
        confidences = np.zeros(n, dtype=np.float32)

        for t in range(n):
            sec = timeline.seconds[t]
            text = " ".join(w.word for w in sec.words)

            # Text score: hook phrases & density
            text_score = 0.2 if len(sec.words) >= 2 else 0.0
            for p in self.HOOK_PATTERNS:
                if p.search(text):
                    text_score = 1.0
                    break

            # Audio score: speech presence and RMS dynamics
            audio_score = (sec.speech_ratio * 0.6) + (sec.rms * 0.4)

            # Visual score: scene stability (talking head)
            visual_score = 0.5 - (sec.motion * 0.3)

            # Combined score using weights
            s = (
                self.weights.get("text", 0.50) * text_score
                + self.weights.get("audio", 0.30) * audio_score
                + self.weights.get("visual", 0.20) * max(0.0, visual_score)
            )
            scores[t] = float(np.clip(s, 0.0, 1.0))
            # Confidence is high when speech is clearly present
            confidences[t] = float(np.clip(sec.speech_ratio * 0.9 + 0.1, 0.1, 1.0))

        return scores, confidences
