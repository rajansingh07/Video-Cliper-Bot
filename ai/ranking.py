"""Ranking, boundary validation, and non-overlapping clip selection."""
from typing import List
from ai.schemas import HighlightCandidate
from backend.logger import logger

class HighlightRanker:
    """
    Deduplicates candidates, removes temporal overlaps, validates source video boundaries,
    and returns top-ranked highlights.
    """

    @staticmethod
    def select_top_highlights(
        candidates: List[HighlightCandidate],
        target_count: int = 3,
        source_duration: float = 0.0,
        max_overlap_seconds: float = 4.0,
    ) -> List[HighlightCandidate]:
        """
        Greedy interval selection prioritized by confidence_score.
        Ensures clips do not significantly overlap each other and stay within video bounds.
        """
        if not candidates:
            return []

        # 1. Filter out invalid intervals
        valid_candidates = []
        for c in candidates:
            start = max(0.0, c.start_time)
            end = c.end_time
            if source_duration > 0:
                end = min(end, source_duration)

            if end - start >= 5.0 and start < end:
                c.start_time = round(start, 2)
                c.end_time = round(end, 2)
                c.duration = round(end - start, 2)
                valid_candidates.append(c)

        if not valid_candidates:
            return []

        # 2. Sort primarily by confidence score descending, secondarily by duration
        valid_candidates.sort(key=lambda x: (x.confidence_score, -abs(x.duration - 30.0)), reverse=True)

        # 3. Greedy non-overlapping selection
        selected: List[HighlightCandidate] = []

        for candidate in valid_candidates:
            if len(selected) >= target_count:
                break

            overlaps = False
            for existing in selected:
                # Calculate overlap between [candidate.start, candidate.end] and [existing.start, existing.end]
                overlap_start = max(candidate.start_time, existing.start_time)
                overlap_end = min(candidate.end_time, existing.end_time)
                overlap_dur = max(0.0, overlap_end - overlap_start)

                if overlap_dur > max_overlap_seconds:
                    overlaps = True
                    break

            if not overlaps:
                selected.append(candidate)

        # 4. Sort selected clips in chronological order for user viewing experience
        selected.sort(key=lambda x: x.start_time)
        logger.info(f"Selected {len(selected)} non-overlapping highlights from {len(candidates)} candidates.")
        return selected

