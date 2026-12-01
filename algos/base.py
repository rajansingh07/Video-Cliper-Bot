"""Base class for video clipping algorithm profiles."""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.signal import find_peaks

from backend.config_loader import app_config
from probe.sampler import ProbeSummary
from probe.timeline import TimelineFeatures

class BaseAlgorithm(ABC):
    """Abstract interface for algorithm profiles."""

    def __init__(self, name: str):
        self.name = name
        algo_cfg = app_config.get("algorithms", {}).get(name, {})
        self.display_name = algo_cfg.get("display_name", name.replace("_", " ").title())
        self.min_duration = float(algo_cfg.get("min_duration", 20.0))
        self.max_duration = float(algo_cfg.get("max_duration", 60.0))
        self.target_duration = float(algo_cfg.get("target_duration", 30.0))
        self.weights = algo_cfg.get("weights", {"text": 0.35, "audio": 0.35, "visual": 0.30})

    @abstractmethod
    def fit(self, timeline: TimelineFeatures, probe: ProbeSummary) -> float:
        """Computes domain suitability score between 0.0 and 1.0."""
        pass

    @abstractmethod
    def score_timeline(self, timeline: TimelineFeatures) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes per-second score (0..1) and confidence (0..1) arrays for the full timeline.
        Returns: (scores, confidences).
        """
        pass

    def evaluate_probe_prominence(self, timeline: TimelineFeatures, sample_indices: List[int]) -> float:
        """
        Self-check: runs scoring on probe sample seconds and evaluates peak prominence.
        Algorithms with pronounced peaks have clearer highlight signals in this content.
        """
        if not sample_indices:
            return 0.0

        scores, _ = self.score_timeline(timeline)
        sampled_curve = scores[sample_indices] if len(scores) > max(sample_indices) else scores
        if len(sampled_curve) < 10 or np.max(sampled_curve) <= 0.05:
            return 0.0

        peaks, properties = find_peaks(sampled_curve, prominence=0.08, distance=5)
        if len(peaks) == 0:
            return 0.0

        prominences = properties.get("prominences", [])
        return float(np.mean(prominences)) if len(prominences) > 0 else 0.0
