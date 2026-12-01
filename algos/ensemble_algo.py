"""Ensemble algorithm profile providing generalized multi-modal scoring."""
from typing import Tuple
import numpy as np

from algos.base import BaseAlgorithm
from probe.sampler import ProbeSummary
from probe.timeline import TimelineFeatures

class EnsembleAlgorithm(BaseAlgorithm):
    """Balanced multi-modal fusion used as universal baseline and fallback."""

    def __init__(self):
        super().__init__("ensemble")

    def fit(self, timeline: TimelineFeatures, probe: ProbeSummary) -> float:
        # Ensemble is always a viable fallback with baseline 0.50 fit
        return 0.50

    def score_timeline(self, timeline: TimelineFeatures) -> Tuple[np.ndarray, np.ndarray]:
        n = timeline.duration_seconds
        scores = np.zeros(n, dtype=np.float32)
        confidences = np.zeros(n, dtype=np.float32)

        rms_arr = timeline.get_array("rms")
        motion_arr = timeline.get_array("motion")
        speech_arr = timeline.get_array("speech_ratio")
        flux_arr = timeline.get_array("spectral_flux")

        for t in range(n):
            sec = timeline.seconds[t]
            text_score = 0.4 if len(sec.words) >= 2 else (0.1 if len(sec.words) == 1 else 0.0)
            audio_score = (speech_arr[t] * 0.4) + (rms_arr[t] * 0.3) + (flux_arr[t] * 0.3)
            visual_score = (motion_arr[t] * 0.7) + (0.3 if sec.scene_cut else 0.0)

            # Optional retention
            ret_term = sec.retention if sec.retention is not None else 0.0

            s = (
                self.weights.get("text", 0.35) * text_score
                + self.weights.get("audio", 0.30) * audio_score
                + self.weights.get("visual", 0.25) * visual_score
                + self.weights.get("retention", 0.10) * ret_term
            )
            scores[t] = float(np.clip(s, 0.0, 1.0))
            confidences[t] = 0.85

        return scores, confidences
