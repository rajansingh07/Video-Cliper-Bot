"""Individual modality detectors (text, audio, visual, retention)."""
import re
from typing import Dict, List, Optional, Tuple
import numpy as np

from probe.timeline import TimelineFeatures

class TextDetector:
    """Evaluates lexical hooks, curiosity questions, and topical density."""

    HOOK_REGEX = re.compile(
        r"\b(here is why|here's why|the biggest mistake|you need to know|the secret is|"
        r"let me explain|nobody tells you|the truth about|stop doing this|\d+ reasons|"
        r"what happens when|why does|how can|what if|did you know|that is why|in conclusion)\b",
        re.IGNORECASE,
    )

    @classmethod
    def evaluate(cls, timeline: TimelineFeatures) -> Tuple[np.ndarray, np.ndarray]:
        n = timeline.duration_seconds
        scores = np.zeros(n, dtype=np.float32)
        confidences = np.zeros(n, dtype=np.float32)

        for t in range(n):
            sec = timeline.seconds[t]
            text = " ".join(w.word for w in sec.words)
            w_count = len(sec.words)

            if w_count == 0:
                scores[t] = 0.0
                confidences[t] = 0.05
            else:
                base = min(0.6, w_count * 0.15)
                if cls.HOOK_REGEX.search(text):
                    base = 1.0
                scores[t] = float(base)
                confidences[t] = float(min(1.0, 0.4 + w_count * 0.15))

        return scores, confidences

class AudioDetector:
    """Evaluates vocal speech presence, RMS loudness peaks, and spectral flux transitions."""

    @classmethod
    def evaluate(cls, timeline: TimelineFeatures) -> Tuple[np.ndarray, np.ndarray]:
        n = timeline.duration_seconds
        rms_arr = timeline.get_array("rms")
        speech_arr = timeline.get_array("speech_ratio")
        flux_arr = timeline.get_array("spectral_flux")

        scores = (speech_arr * 0.45) + (rms_arr * 0.35) + (flux_arr * 0.20)
        # High confidence when audio signals are active
        confidences = np.clip((rms_arr + speech_arr) / 1.5 + 0.15, 0.1, 1.0)
        return np.clip(scores, 0.0, 1.0), confidences

class VisualDetector:
    """Evaluates frame motion dynamic range and scene cut boundaries."""

    @classmethod
    def evaluate(cls, timeline: TimelineFeatures) -> Tuple[np.ndarray, np.ndarray]:
        n = timeline.duration_seconds
        motion_arr = timeline.get_array("motion")
        scores = np.zeros(n, dtype=np.float32)
        confidences = np.zeros(n, dtype=np.float32)

        for t in range(n):
            sec = timeline.seconds[t]
            val = (motion_arr[t] * 0.7) + (0.3 if sec.scene_cut else 0.0)
            scores[t] = float(np.clip(val, 0.0, 1.0))
            confidences[t] = float(np.clip(motion_arr[t] + 0.25, 0.25, 1.0))

        return scores, confidences

class RetentionDetector:
    """Evaluates audience retention timeline if supplied. Returns None if missing."""

    @classmethod
    def evaluate(cls, timeline: TimelineFeatures) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        n = timeline.duration_seconds
        has_any_retention = any(s.retention is not None for s in timeline.seconds)
        if not has_any_retention:
            return None

        scores = np.zeros(n, dtype=np.float32)
        confidences = np.zeros(n, dtype=np.float32)

        for t in range(n):
            val = timeline.seconds[t].retention
            if val is not None:
                scores[t] = float(np.clip(val, 0.0, 1.0))
                confidences[t] = 1.0
            else:
                scores[t] = 0.0
                confidences[t] = 0.0

        return scores, confidences
