"""
Multi-modal fusion combining text, audio, visual, and retention detectors.
Applies confidence-weighted renormalization, missing signal exclusion, and multi-signal support filter.
"""
from typing import Dict, List, Optional, Tuple
import numpy as np

from backend.config_loader import app_config
from backend.logger import logger
from ensemble.detectors import AudioDetector, RetentionDetector, TextDetector, VisualDetector
from probe.timeline import TimelineFeatures

class MultiModalFusion:
    """Fuses multi-modal detectors into a robust 1-second score curve."""

    def __init__(self, base_weights: Optional[Dict[str, float]] = None):
        cfg = app_config.get("ensemble", {})
        self.min_support_signals = int(cfg.get("support_rule_min_signals", 2))
        self.signal_threshold = float(cfg.get("support_rule_signal_threshold", 0.40))
        self.high_score_override = float(cfg.get("high_score_override_threshold", 0.85))

        default_weights = {"text": 0.35, "audio": 0.30, "visual": 0.25, "retention": 0.10}
        self.base_weights = base_weights or default_weights

    def fuse(self, timeline: TimelineFeatures) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Computes fused score curve for the timeline.
        Formula for each second t:
            effective_weight_i = base_weight_i * confidence_i[t]
            renormalized_weight_i = effective_weight_i / sum(effective_weight_all_active)
            fused[t] = sum(renormalized_weight_i * score_i[t])
        Missing signals are excluded (never treated as 0).
        Support rule: requires >= 2 signals exceeding threshold OR one very high score.
        """
        n = timeline.duration_seconds
        fused_scores = np.zeros(n, dtype=np.float32)

        # 1. Run all modality detectors
        text_scores, text_conf = TextDetector.evaluate(timeline)
        audio_scores, audio_conf = AudioDetector.evaluate(timeline)
        visual_scores, visual_conf = VisualDetector.evaluate(timeline)
        retention_res = RetentionDetector.evaluate(timeline)

        available_detectors = {
            "text": (text_scores, text_conf),
            "audio": (audio_scores, audio_conf),
            "visual": (visual_scores, visual_conf),
        }
        if retention_res is not None:
            available_detectors["retention"] = retention_res

        per_detector_curves = {name: pair[0] for name, pair in available_detectors.items()}

        # 2. Compute per-second fused curve
        for t in range(n):
            active_weights = {}
            active_scores = {}

            for name, (scores_arr, conf_arr) in available_detectors.items():
                conf = conf_arr[t]
                if conf > 0.05:  # Signal is present and confident
                    base_w = self.base_weights.get(name, 0.25)
                    eff_w = base_w * conf
                    active_weights[name] = eff_w
                    active_scores[name] = scores_arr[t]

            if not active_weights:
                fused_scores[t] = 0.0
                continue

            # Renormalize weights among present signals
            total_eff_w = sum(active_weights.values())
            if total_eff_w > 0:
                raw_fused = sum(
                    (w / total_eff_w) * active_scores[name]
                    for name, w in active_weights.items()
                )
            else:
                raw_fused = 0.0

            # 3. Apply Multi-Signal Support Rule
            # Require support from at least 2 signals >= signal_threshold OR one very high score >= high_score_override
            signals_above_thresh = sum(
                1 for s in active_scores.values() if s >= self.signal_threshold
            )
            has_single_super_peak = any(
                s >= self.high_score_override for s in active_scores.values()
            )

            if signals_above_thresh >= self.min_support_signals or has_single_super_peak:
                fused_scores[t] = float(np.clip(raw_fused, 0.0, 1.0))
            else:
                # Damped score for single-signal isolated noise
                fused_scores[t] = float(np.clip(raw_fused * 0.4, 0.0, 1.0))

        # Smooth curve slightly with a 3-second moving window to avoid single-frame flickering
        if n >= 3:
            kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
            fused_scores = np.convolve(fused_scores, kernel, mode="same")

        return fused_scores, per_detector_curves
