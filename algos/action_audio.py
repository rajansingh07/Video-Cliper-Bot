"""Action Audio algorithm profile (gaming, livestreams, esports, sports)."""
from typing import Tuple
import numpy as np

from algos.base import BaseAlgorithm
from probe.sampler import ProbeSummary
from probe.timeline import TimelineFeatures

class ActionAudioAlgorithm(BaseAlgorithm):
    """Specializes in sudden visual motion, excitement peaks, and shouting/loudness spikes."""

    def __init__(self):
        super().__init__("action_audio")

    def fit(self, timeline: TimelineFeatures, probe: ProbeSummary) -> float:
        # High fit for high visual motion, frequent audio peaks, and scene cut activity
        motion_term = min(1.0, probe.motion_mean / 0.30)
        peaks_term = min(1.0, probe.audio_peak_density / 3.5)
        cuts_term = min(1.0, probe.scene_cut_rate / 6.0)

        fit_score = (0.45 * motion_term) + (0.40 * peaks_term) + (0.15 * cuts_term)
        return float(np.clip(fit_score, 0.0, 1.0))

    def score_timeline(self, timeline: TimelineFeatures) -> Tuple[np.ndarray, np.ndarray]:
        n = timeline.duration_seconds
        scores = np.zeros(n, dtype=np.float32)
        confidences = np.zeros(n, dtype=np.float32)

        rms_arr = timeline.get_array("rms")
        motion_arr = timeline.get_array("motion")
        flux_arr = timeline.get_array("spectral_flux")

        # Rolling local energy baseline to detect sudden explosions / shout peaks
        for t in range(n):
            sec = timeline.seconds[t]
            # Audio intensity: combination of volume and spectral change
            audio_intensity = (rms_arr[t] * 0.6) + (flux_arr[t] * 0.4)

            # Visual intensity: motion and cut presence
            visual_intensity = (motion_arr[t] * 0.7) + (0.3 if sec.scene_cut else 0.0)

            # Text contribution: exclamation or energetic shouting
            text_score = 0.3 if len(sec.words) > 0 else 0.1

            s = (
                self.weights.get("audio", 0.45) * audio_intensity
                + self.weights.get("visual", 0.40) * visual_intensity
                + self.weights.get("text", 0.15) * text_score
            )
            scores[t] = float(np.clip(s, 0.0, 1.0))
            # Confidence is high when motion or audio energy is actively detected
            conf = max(0.2, (motion_arr[t] + rms_arr[t]) / 2.0)
            confidences[t] = float(np.clip(conf, 0.2, 1.0))

        return scores, confidences
