"""Tutorial Steps algorithm profile (tutorials, DIY, coding, educational walkthroughs)."""
import re
from typing import Tuple
import numpy as np

from algos.base import BaseAlgorithm
from probe.sampler import ProbeSummary
from probe.timeline import TimelineFeatures

class TutorialStepsAlgorithm(BaseAlgorithm):
    """Specializes in structured step-by-step instructional transitions."""

    STEP_PATTERNS = [
        re.compile(r"\b(step \d+|first step|next step|final step)\b", re.IGNORECASE),
        re.compile(r"\b(how to|make sure to|click on|open up|select the)\b", re.IGNORECASE),
        re.compile(r"\b(now you can|all you have to do is|let's get started)\b", re.IGNORECASE),
    ]

    def __init__(self):
        super().__init__("tutorial_steps")

    def fit(self, timeline: TimelineFeatures, probe: ProbeSummary) -> float:
        speech_term = min(1.0, probe.speech_ratio / 0.45)

        # Count instructional keywords across full text
        sample_text = " ".join(
            w.word for sec in timeline.seconds[:min(300, timeline.duration_seconds)] for w in sec.words
        )
        step_matches = sum(1 for p in self.STEP_PATTERNS if p.search(sample_text))
        keyword_term = min(1.0, step_matches * 0.4)

        fit_score = (0.45 * speech_term) + (0.40 * keyword_term) + (0.15 * (1.0 - probe.music_ratio))
        return float(np.clip(fit_score, 0.0, 1.0))

    def score_timeline(self, timeline: TimelineFeatures) -> Tuple[np.ndarray, np.ndarray]:
        n = timeline.duration_seconds
        scores = np.zeros(n, dtype=np.float32)
        confidences = np.zeros(n, dtype=np.float32)

        for t in range(n):
            sec = timeline.seconds[t]
            text = " ".join(w.word for w in sec.words)

            text_score = 0.2 if len(sec.words) >= 1 else 0.0
            for p in self.STEP_PATTERNS:
                if p.search(text):
                    text_score = 0.95
                    break

            visual_score = (sec.motion * 0.5) + (0.5 if sec.scene_cut else 0.2)
            audio_score = sec.speech_ratio * 0.8 + sec.rms * 0.2

            s = (
                self.weights.get("text", 0.45) * text_score
                + self.weights.get("visual", 0.35) * visual_score
                + self.weights.get("audio", 0.20) * audio_score
            )
            scores[t] = float(np.clip(s, 0.0, 1.0))
            confidences[t] = float(np.clip(sec.speech_ratio * 0.8 + 0.2, 0.2, 1.0))

        return scores, confidences
