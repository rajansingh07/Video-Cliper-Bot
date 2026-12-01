"""Visual Music algorithm profile (music videos, rhythmic montages, dance)."""
from typing import Tuple
import numpy as np

from algos.base import BaseAlgorithm
from probe.sampler import ProbeSummary
from probe.timeline import TimelineFeatures

class VisualMusicAlgorithm(BaseAlgorithm):
    """Specializes in rhythm, beat drops, spectral flux peaks, and scene sync."""

    def __init__(self):
        super().__init__("visual_music")

    def fit(self, timeline: TimelineFeatures, probe: ProbeSummary) -> float:
        music_term = probe.music_ratio
        cut_term = min(1.0, probe.scene_cut_rate / 10.0)
        low_speech_term = max(0.0, 1.0 - (probe.speech_ratio / 0.35))

        fit_score = (0.55 * music_term) + (0.30 * cut_term) + (0.15 * low_speech_term)
        return float(np.clip(fit_score, 0.0, 1.0))

    def score_timeline(self, timeline: TimelineFeatures) -> Tuple[np.ndarray, np.ndarray]:
        n = timeline.duration_seconds
        scores = np.zeros(n, dtype=np.float32)
        confidences = np.zeros(n, dtype=np.float32)

        flux_arr = timeline.get_array("spectral_flux")
        rms_arr = timeline.get_array("rms")
        motion_arr = timeline.get_array("motion")

        for t in range(n):
            sec = timeline.seconds[t]
            # Audio: spectral flux & RMS beat envelope
            audio_val = (flux_arr[t] * 0.65) + (rms_arr[t] * 0.35)
            # Visual: motion & cut
            visual_val = (motion_arr[t] * 0.6) + (0.4 if sec.scene_cut else 0.0)
            text_val = 0.1

            s = (
                self.weights.get("audio", 0.50) * audio_val
                + self.weights.get("visual", 0.40) * visual_val
                + self.weights.get("text", 0.10) * text_val
            )
            scores[t] = float(np.clip(s, 0.0, 1.0))
            confidences[t] = float(np.clip((flux_arr[t] + rms_arr[t]) / 2.0 + 0.2, 0.2, 1.0))

        return scores, confidences
