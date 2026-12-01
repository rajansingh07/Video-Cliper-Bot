"""
Dynamic algorithm router evaluating video profile, probe peak prominence,
and routing rules to determine optimal algorithm execution strategy.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from algos.base import BaseAlgorithm
from algos.registry import algorithm_registry
from backend.config_loader import app_config
from backend.logger import logger
from probe.sampler import ProbeSummary
from probe.timeline import TimelineFeatures

@dataclass
class RouterDecision:
    primary_algo: str
    selected_algos: List[str]
    fit_scores: Dict[str, float]
    probe_summary: Dict[str, Any]
    routing_reason: str
    is_fallback: bool = False

class VideoRouter:
    """Routes video to the optimal algorithm based on multi-modal probe and peak prominence."""

    def __init__(self):
        router_cfg = app_config.get("router", {})
        self.min_fit_threshold = float(router_cfg.get("min_fit_threshold", 0.50))
        self.top_2_gap_threshold = float(router_cfg.get("top_2_gap_threshold", 0.12))
        self.min_clips_required = int(router_cfg.get("validation", {}).get("min_clips_required", 3))
        self.min_score_spread = float(router_cfg.get("validation", {}).get("min_score_spread", 0.10))

    def route(self, timeline: TimelineFeatures, probe: ProbeSummary) -> RouterDecision:
        """
        Determines the clipping strategy:
        1. Computes initial fit for each specialized algorithm.
        2. Extra self-check: calculates peak prominence on the probe chunks and factors into fit.
        3. Applies routing rules:
           - best fit < 0.50 -> run ensemble
           - top-2 gap < 0.12 -> run top 2 and merge candidates
           - otherwise -> run winner
        """
        specialized = algorithm_registry.get_specialized()

        # Compute sample indices for probe self-check
        total_dur = timeline.duration_seconds
        sample_indices = []
        for pos in [0.10, 0.35, 0.60, 0.85]:
            center = int(pos * total_dur)
            for s in range(max(0, center - 15), min(total_dur, center + 15)):
                sample_indices.append(s)

        fit_scores: Dict[str, float] = {}
        for algo in specialized:
            base_fit = algo.fit(timeline, probe)
            # Extra self-check: peak prominence on probe sample
            prominence = algo.evaluate_probe_prominence(timeline, sample_indices)
            prominence_term = min(1.0, prominence * 3.5)

            # Combined fit term
            combined_fit = (0.75 * base_fit) + (0.25 * prominence_term)
            fit_scores[algo.name] = round(float(combined_fit), 3)

        # Sort by fit descending
        sorted_fits = sorted(fit_scores.items(), key=lambda x: x[1], reverse=True)
        top1_name, top1_score = sorted_fits[0]
        top2_name, top2_score = sorted_fits[1]

        logger.info(f"Router evaluation: {fit_scores} (Top 1: {top1_name}={top1_score}, Top 2: {top2_name}={top2_score})")

        # Routing Rules:
        # Rule 1: Best score < 0.50 -> run ensemble
        if top1_score < self.min_fit_threshold:
            decision = RouterDecision(
                primary_algo="ensemble",
                selected_algos=["ensemble"],
                fit_scores=fit_scores,
                probe_summary=probe.to_dict(),
                routing_reason=f"Best algorithm fit ({top1_score:.2f}) was below threshold {self.min_fit_threshold:.2f}; routed to ensemble.",
            )
        # Rule 2: Top-2 gap < 0.12 -> run top 2 and merge candidates
        elif (top1_score - top2_score) < self.top_2_gap_threshold:
            decision = RouterDecision(
                primary_algo=top1_name,
                selected_algos=[top1_name, top2_name],
                fit_scores=fit_scores,
                probe_summary=probe.to_dict(),
                routing_reason=f"Top 2 algorithms ('{top1_name}'={top1_score:.2f}, '{top2_name}'={top2_score:.2f}) had gap < {self.top_2_gap_threshold:.2f}; running both and merging.",
            )
        # Rule 3: Run the winner
        else:
            decision = RouterDecision(
                primary_algo=top1_name,
                selected_algos=[top1_name],
                fit_scores=fit_scores,
                probe_summary=probe.to_dict(),
                routing_reason=f"Clear winner '{top1_name}' with fit {top1_score:.2f} (gap over top-2: {top1_score - top2_score:.2f}).",
            )

        logger.info(f"Router decision: {decision.selected_algos} - Reason: {decision.routing_reason}")
        return decision

    def validate_output(self, clip_scores: List[float]) -> bool:
        """
        Validates output candidates.
        Requires >= 3 clips and score spread (max - min) > 0.10.
        If invalid, system falls back to ensemble.
        """
        if len(clip_scores) < self.min_clips_required:
            logger.warning(f"Output validation failed: only {len(clip_scores)} clips found (min required: {self.min_clips_required}).")
            return False

        score_spread = max(clip_scores) - min(clip_scores)
        if score_spread < self.min_score_spread:
            logger.warning(f"Output validation failed: score spread {score_spread:.3f} is too flat (must be > {self.min_score_spread}).")
            return False

        return True
