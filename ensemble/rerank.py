"""SLM-based candidate reranker acting as a lightweight junk and quality filter."""
import math
from typing import Any, Dict, List, Optional
import numpy as np

from backend.config_loader import app_config
from backend.logger import logger
from backend.memory import get_available_memory_mb, log_memory_usage
from candidates.models import CandidateClip
from llm.provider import BaseLLMProvider, get_slm_provider
from probe.timeline import TimelineFeatures


def compute_candidate_speech_ratio(
    candidate: CandidateClip,
    timeline: Optional[TimelineFeatures] = None,
) -> float:
    """Calculates speech ratio for candidate window from timeline or word tokens."""
    if timeline is not None:
        speech_arr = timeline.get_array("speech_ratio")
        s_idx = max(0, int(candidate.start_time))
        e_idx = min(len(speech_arr), int(math.ceil(candidate.end_time)))
        if e_idx > s_idx:
            return float(np.mean(speech_arr[s_idx:e_idx]))

    # Fallback estimation based on word presence and duration
    dur = max(1.0, candidate.duration)
    word_count = len(candidate.words) if candidate.words else len(candidate.text.split())
    # 2.5 words per sec corresponds roughly to 1.0 speech ratio
    estimated = min(1.0, (word_count / dur) / 2.5)
    return float(estimated)


def rerank_with_slm(
    candidates: List[CandidateClip],
    cfg: Optional[Dict[str, Any]] = None,
    timeline: Optional[TimelineFeatures] = None,
    provider: Optional[BaseLLMProvider] = None,
) -> List[CandidateClip]:
    """
    Scores candidates with a small local or hosted LLM, normalizing within the video
    and blending into the ranking with a low weight.

    Requirements:
    - Feature flag: if slm_enabled is False, returns candidates unchanged.
    - If free memory is below slm_min_free_mb, skips SLM and logs why.
    - Skips candidates with speech_ratio < 0.3 (unreliable transcript).
    - Only scores top slm_max_candidates (default 10) by signal score.
    - Normalizes SLM scores: z = (s - mean) / std, slm01 = sigmoid(z).
    - If < 3 valid results or std < 1e-6, skips SLM and keeps signal scores.
    - final = (1 - slm_weight) * signal_score + slm_weight * slm01
    - reject = true -> final = signal_score * 0.5 (penalize, do not delete).
    - Failed/skipped candidates keep final = signal_score.
    - Returns candidates sorted by final descending.
    """
    if not candidates:
        return []

    if cfg is None:
        cfg = app_config

    slm_enabled = bool(cfg.get("slm_enabled", True))
    if not slm_enabled:
        logger.info("SLM reranker is disabled (slm_enabled=false). Keeping signal scores.")
        for c in candidates:
            if c.final_score is None:
                c.final_score = c.signal_score
        return sorted(candidates, key=lambda c: (c.final_score or c.signal_score), reverse=True)

    # Check available memory against slm_min_free_mb
    min_free_mb = int(cfg.get("slm_min_free_mb", 700))
    free_mb = get_available_memory_mb()
    if free_mb < min_free_mb:
        logger.warning(
            f"Available memory ({free_mb:.1f} MB) is below slm_min_free_mb ({min_free_mb} MB). "
            "Skipping SLM reranker stage to prevent OOM."
        )
        for c in candidates:
            if c.final_score is None:
                c.final_score = c.signal_score
        return sorted(candidates, key=lambda c: (c.final_score or c.signal_score), reverse=True)

    log_memory_usage("Before SLM Reranking")

    slm_weight = float(cfg.get("slm_weight", 0.25))
    max_cands = int(cfg.get("slm_max_candidates", 10))

    # Initialize all candidates final_score default
    for c in candidates:
        if c.final_score is None:
            c.final_score = c.signal_score

    # Filter out low-speech candidates (< 0.3)
    eligible_candidates = []
    for c in candidates:
        ratio = compute_candidate_speech_ratio(c, timeline)
        if ratio >= 0.30:
            eligible_candidates.append(c)
        else:
            logger.debug(f"Candidate {c.candidate_id} skipped by SLM: speech_ratio {ratio:.2f} < 0.30")

    # Select top `slm_max_candidates` by signal score
    eligible_candidates.sort(key=lambda c: c.signal_score, reverse=True)
    cands_to_score = eligible_candidates[:max_cands]

    if not cands_to_score:
        logger.info("No eligible speech candidates for SLM scoring. Keeping signal scores.")
        return sorted(candidates, key=lambda c: (c.final_score or c.signal_score), reverse=True)

    # Run scoring via provider
    active_provider = provider or get_slm_provider(cfg)
    results = active_provider.score_many(cands_to_score)

    log_memory_usage("After SLM Scoring")

    # Identify valid, non-rejected scores for distribution normalization
    valid_pairs = []
    for cand, res in zip(cands_to_score, results):
        if res.get("ok") and not res.get("reject", False):
            valid_pairs.append((cand, res, res["raw_score"]))

    valid_raw_scores = [p[2] for p in valid_pairs]

    # If fewer than 3 valid results or std < 1e-6, skip SLM normalization entirely
    if len(valid_raw_scores) < 3:
        logger.warning(
            f"Fewer than 3 valid non-rejected SLM results ({len(valid_raw_scores)}). "
            "Skipping SLM blending; keeping signal scores."
        )
        return sorted(candidates, key=lambda c: (c.final_score or c.signal_score), reverse=True)

    std = float(np.std(valid_raw_scores))
    if std < 1e-6:
        logger.warning(f"SLM raw score standard deviation is near zero ({std:.8f}). Skipping SLM blending.")
        return sorted(candidates, key=lambda c: (c.final_score or c.signal_score), reverse=True)

    mean = float(np.mean(valid_raw_scores))

    # Apply blending and rejection penalties
    for cand, res in zip(cands_to_score, results):
        if not res.get("ok"):
            # Failed candidate keeps final = signal_score
            cand.final_score = cand.signal_score
            continue

        if res.get("reject"):
            # Penalize: final = signal_score * 0.5 (do not delete)
            cand.rejection = True
            cand.final_score = round(cand.signal_score * 0.5, 3)
            cand.llm_score = 0.0
            cand.reason = "SLM: flagged as filler/intro/outro/sponsor"
        else:
            raw_s = float(res["raw_score"])
            z = (raw_s - mean) / std
            # Sigmoid normalization to (0, 1)
            slm01 = 1.0 / (1.0 + math.exp(-z))
            final = (1.0 - slm_weight) * cand.signal_score + slm_weight * slm01
            cand.final_score = round(final, 3)
            cand.llm_score = round(slm01, 3)
            cand.reason = f"SLM: scored (raw={raw_s:.2f}, slm01={slm01:.2f})"

    # Return candidates sorted by final score descending
    candidates.sort(key=lambda c: (c.final_score if c.final_score is not None else c.signal_score), reverse=True)
    return candidates
