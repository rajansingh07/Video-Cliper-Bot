"""
Candidate extractor using scipy.signal.find_peaks, sentence & silence boundary snapping,
temporal NMS on overlap, and MMR cosine diversity filtering.
"""
from collections import Counter
import math
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
from scipy.signal import find_peaks

from backend.config_loader import app_config
from backend.logger import logger
from candidates.models import CandidateClip
from probe.timeline import TimelineFeatures, WordToken

class CandidateExtractor:
    """Extracts candidate intervals around peaks, snaps boundaries, applies NMS and MMR."""

    @classmethod
    def extract_candidates(
        cls,
        fused_curve: np.ndarray,
        timeline: TimelineFeatures,
        min_duration: float = 20.0,
        max_duration: float = 60.0,
        target_duration: float = 35.0,
        algorithm_name: str = "ensemble",
    ) -> List[CandidateClip]:
        """
        1. find_peaks on fused_curve.
        2. Expand to full sentence and silence boundaries using word timestamps.
        3. Enforce min/max duration.
        4. NMS on overlap.
        5. MMR cosine diversity filter.
        """
        cand_cfg = app_config.get("candidates", {})
        peak_dist = int(cand_cfg.get("peak_distance_seconds", 12))
        peak_prom = float(cand_cfg.get("peak_prominence", 0.12))
        nms_iou_thresh = float(cand_cfg.get("nms_iou_threshold", 0.30))
        diversity_lambda = float(cand_cfg.get("diversity_lambda", 0.65))
        target_count = int(cand_cfg.get("target_clip_count", 5))

        total_dur = float(timeline.duration_seconds)
        if min_duration >= total_dur:
            min_duration = max(3.0, total_dur * 0.4)
        if max_duration > total_dur:
            max_duration = total_dur
        if target_duration > total_dur:
            target_duration = total_dur

        # 1. find_peaks
        peaks, properties = find_peaks(
            fused_curve,
            distance=peak_dist,
            prominence=peak_prom,
            height=0.20,
        )

        # Fallback if too few peaks: lower prominence
        if len(peaks) < 3:
            peaks, properties = find_peaks(
                fused_curve,
                distance=max(6, peak_dist // 2),
                prominence=max(0.05, peak_prom * 0.5),
            )

        # Still no peaks: fallback to time grid
        if len(peaks) == 0:
            return cls._create_grid_fallback(timeline, target_duration, min_duration, max_duration, algorithm_name)

        # Extract all words from timeline
        all_words: List[WordToken] = []
        for s in timeline.seconds:
            all_words.extend(s.words)

        raw_candidates: List[CandidateClip] = []

        # 2. Expand peaks to natural sentence and silence boundaries
        for p_idx, peak_t in enumerate(peaks):
            p_time = float(peak_t)
            score_at_peak = float(fused_curve[peak_t])

            # Initial rough window around peak
            half_target = target_duration / 2.0
            rough_start = max(0.0, p_time - half_target)
            rough_end = min(total_dur, p_time + half_target)

            # Snap to sentence and silence boundaries
            snap_start, snap_end = cls._snap_boundaries(all_words, rough_start, rough_end, total_dur)

            # Enforce duration constraints
            cand_dur = snap_end - snap_start
            if cand_dur < min_duration:
                # Extend symmetrically
                diff = min_duration - cand_dur
                snap_start = max(0.0, snap_start - diff / 2.0)
                snap_end = min(total_dur, snap_end + diff / 2.0)
                snap_start, snap_end = cls._snap_boundaries(all_words, snap_start, snap_end, total_dur)

            if snap_end - snap_start > max_duration:
                # Trim to max_duration centered on peak
                snap_start = max(0.0, p_time - max_duration / 2.0)
                snap_end = min(total_dur, snap_start + max_duration)
                snap_start, snap_end = cls._snap_boundaries(all_words, snap_start, snap_end, total_dur)

            final_dur = round(snap_end - snap_start, 2)
            if final_dur >= min_duration * 0.7:
                words_in_win = timeline.get_words_in_window(snap_start, snap_end)
                text = " ".join(w.word for w in words_in_win).strip()

                # Calculate average fused score across this candidate window
                int_s, int_e = int(snap_start), min(len(fused_curve), int(math.ceil(snap_end)))
                win_score = float(np.mean(fused_curve[int_s:int_e])) if int_e > int_s else score_at_peak
                combined_score = round(0.6 * score_at_peak + 0.4 * win_score, 3)

                # Keyframe timestamps (3-4 points across candidate)
                kf_times = [
                    round(snap_start + (final_dur * 0.20), 2),
                    round(snap_start + (final_dur * 0.50), 2),
                    round(snap_start + (final_dur * 0.80), 2),
                ]

                raw_candidates.append(CandidateClip(
                    candidate_id=f"candidate_{p_idx + 1}",
                    start_time=round(snap_start, 2),
                    end_time=round(snap_end, 2),
                    duration=final_dur,
                    signal_score=combined_score,
                    peak_time=round(p_time, 2),
                    text=text,
                    words=words_in_win,
                    keyframe_timestamps=kf_times,
                    algorithm_source=algorithm_name,
                ))

        # 3. Optional SLM Reranking (before NMS and diversity filtering)
        slm_enabled = bool(app_config.get("slm_enabled", True))
        if slm_enabled and raw_candidates:
            try:
                from ensemble.rerank import rerank_with_slm
                raw_candidates = rerank_with_slm(raw_candidates, cfg=app_config, timeline=timeline)
            except Exception as e:
                logger.warning(f"SLM reranking stage encountered error, proceeding with signal scores: {e}")

        # 4. Non-Maximum Suppression (NMS) on temporal overlap
        nms_candidates = cls._apply_nms(raw_candidates, nms_iou_thresh)

        # 5. Maximal Marginal Relevance (MMR) Diversity Filter
        diversified = cls._apply_mmr_diversity(nms_candidates, target_count=target_count, lambda_param=diversity_lambda)

        return diversified

    @classmethod
    def _snap_boundaries(
        cls, words: List[WordToken], rough_start: float, rough_end: float, total_dur: float
    ) -> Tuple[float, float]:
        """Snaps start to sentence beginning and end to punctuation / silence."""
        if not words:
            return max(0.0, rough_start), min(total_dur, rough_end)

        best_start = rough_start
        best_end = rough_end
        punct_marks = (".", "!", "?")

        # Find candidate sentence starts within window and choose closest to rough_start
        candidate_starts = []
        for i, w in enumerate(words):
            dist = abs(w.start - rough_start)
            if dist <= 4.0:
                is_sentence_start = False
                if i == 0 or any(words[i - 1].word.endswith(p) for p in punct_marks):
                    is_sentence_start = True
                elif w.word and w.word[0].isupper():
                    is_sentence_start = True

                if is_sentence_start:
                    candidate_starts.append((dist, w.start))

        if candidate_starts:
            candidate_starts.sort(key=lambda x: x[0])
            best_start = candidate_starts[0][1]

        # Find candidate sentence ends within window and choose closest to rough_end
        candidate_ends = []
        for w in words:
            dist = abs(w.end - rough_end)
            if dist <= 4.5:
                if any(w.word.endswith(p) for p in punct_marks):
                    candidate_ends.append((dist, w.end))

        if candidate_ends:
            candidate_ends.sort(key=lambda x: x[0])
            best_end = candidate_ends[0][1]

        return max(0.0, best_start), min(total_dur, best_end)

    @classmethod
    def _apply_nms(cls, candidates: List[CandidateClip], iou_threshold: float) -> List[CandidateClip]:
        """Greedy temporal Non-Maximum Suppression."""
        if not candidates:
            return []

        # Sort by final score (if blended by SLM) or signal score descending
        sorted_cand = sorted(
            candidates,
            key=lambda c: (c.final_score if c.final_score is not None else c.signal_score),
            reverse=True,
        )
        kept: List[CandidateClip] = []

        for candidate in sorted_cand:
            suppress = False
            for existing in kept:
                # Temporal IoU = intersection / union
                inter_start = max(candidate.start_time, existing.start_time)
                inter_end = min(candidate.end_time, existing.end_time)
                intersection = max(0.0, inter_end - inter_start)
                union = (candidate.duration + existing.duration) - intersection
                iou = intersection / max(0.1, union)

                if iou > iou_threshold:
                    suppress = True
                    break

            if not suppress:
                kept.append(candidate)

        return kept

    @classmethod
    def _apply_mmr_diversity(
        cls, candidates: List[CandidateClip], target_count: int = 5, lambda_param: float = 0.65
    ) -> List[CandidateClip]:
        """
        Maximal Marginal Relevance (MMR) filter balancing signal score and text/feature diversity.
        MMR = lambda * score - (1 - lambda) * max_similarity(c, already_selected).
        """
        if len(candidates) <= target_count:
            return candidates

        # Simple Bag-of-Words cosine similarity representation
        bow_vectors = []
        for c in candidates:
            tokens = [t.lower() for t in c.text.split() if len(t) > 3]
            bow_vectors.append(Counter(tokens))

        def _cosine_sim(v1: Counter, v2: Counter) -> float:
            if not v1 or not v2:
                return 0.0
            common = set(v1.keys()) & set(v2.keys())
            dot = sum(v1[k] * v2[k] for k in common)
            norm1 = math.sqrt(sum(v ** 2 for v in v1.values()))
            norm2 = math.sqrt(sum(v ** 2 for v in v2.values()))
            return dot / max(1e-5, (norm1 * norm2))

        selected: List[CandidateClip] = []
        remaining_indices = list(range(len(candidates)))

        # Pick the highest-scoring candidate first
        best_first = max(remaining_indices, key=lambda idx: candidates[idx].signal_score)
        selected.append(candidates[best_first])
        remaining_indices.remove(best_first)

        while remaining_indices and len(selected) < target_count:
            best_mmr_score = -float("inf")
            best_idx = None

            for idx in remaining_indices:
                cand = candidates[idx]
                sim_to_selected = max(
                    _cosine_sim(bow_vectors[idx], bow_vectors[candidates.index(s)])
                    for s in selected
                )
                mmr_val = (lambda_param * cand.signal_score) - ((1.0 - lambda_param) * sim_to_selected)

                if mmr_val > best_mmr_score:
                    best_mmr_score = mmr_val
                    best_idx = idx

            if best_idx is not None:
                selected.append(candidates[best_idx])
                remaining_indices.remove(best_idx)
            else:
                break

        # Re-sort chronologically for user presentation
        selected.sort(key=lambda c: c.start_time)
        return selected

    @classmethod
    def _create_grid_fallback(
        cls,
        timeline: TimelineFeatures,
        target_dur: float,
        min_dur: float,
        max_dur: float,
        algo_name: str,
    ) -> List[CandidateClip]:
        """Creates time-indexed fallback candidates when curve has no prominent peaks."""
        total_dur = float(timeline.duration_seconds)
        eff_min = min(min_dur, max(3.0, total_dur * 0.4))
        eff_target = min(target_dur, total_dur)
        step = max(2.0, min(eff_min, total_dur / 4.0))
        candidates = []
        idx = 1
        t = 0.0

        while t < total_dur and len(candidates) < 5:
            st = round(t, 2)
            et = round(min(total_dur, st + eff_target), 2)
            dur = et - st
            if dur >= min(2.5, total_dur * 0.4) or dur >= eff_min * 0.6:
                words = timeline.get_words_in_window(st, et)
                text = " ".join(w.word for w in words).strip() or f"Segment #{idx}"
                candidates.append(CandidateClip(
                    candidate_id=f"candidate_{idx}",
                    start_time=st,
                    end_time=et,
                    duration=round(dur, 2),
                    signal_score=round(max(0.20, 0.70 - (idx * 0.05)), 3),
                    peak_time=round(st + dur / 2.0, 2),
                    text=text,
                    words=words,
                    algorithm_source=algo_name,
                ))
                idx += 1
            if step <= 0 or (total_dur - t) <= 1.0:
                break
            t += step

        # If still empty because video is short, add at least one candidate spanning the whole video
        if not candidates and total_dur > 0.5:
            words = timeline.get_words_in_window(0.0, total_dur)
            candidates.append(CandidateClip(
                candidate_id="candidate_1",
                start_time=0.0,
                end_time=round(total_dur, 2),
                duration=round(total_dur, 2),
                signal_score=0.65,
                peak_time=round(total_dur / 2.0, 2),
                text=" ".join(w.word for w in words).strip() or "Clip #1",
                words=words,
                algorithm_source=algo_name,
            ))

        return candidates
