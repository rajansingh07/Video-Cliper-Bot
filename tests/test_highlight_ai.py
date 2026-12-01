"""Tests for AI highlight detection scoring and ranking deduplication."""
import pytest
from ai.heuristic_provider import HeuristicHighlightDetector
from ai.ranking import HighlightRanker
from ai.schemas import HighlightCandidate
from pipeline.segmenter import TranscriptSegmenter

@pytest.mark.asyncio
async def test_heuristic_highlight_detector(sample_transcript):
    sentences = TranscriptSegmenter.extract_sentence_blocks(sample_transcript)
    windows = TranscriptSegmenter.generate_candidate_windows(
        sentences=sentences,
        target_duration=15.0,
        min_duration=8.0,
        max_duration=25.0,
    )

    detector = HeuristicHighlightDetector()
    candidates = await detector.detect_highlights(
        windows=windows,
        full_transcript=sample_transcript["text"],
        target_count=3,
        target_clip_duration=15.0,
        video_duration=25.0,
    )

    assert len(candidates) > 0
    top = candidates[0]
    assert top.confidence_score >= 0.5
    assert len(top.title) > 0
    assert len(top.hook) > 0
    assert len(top.reason) > 0

def test_highlight_ranker_deduplication():
    candidates = [
        # Candidate 1: High score, starts at 0.0s to 15.0s
        HighlightCandidate(
            start_time=0.0,
            end_time=15.0,
            duration=15.0,
            title="Clip 1",
            hook="Hook 1",
            reason="Reason 1",
            confidence_score=0.95,
        ),
        # Candidate 2: Overlaps significantly with Candidate 1 (starts at 3.0s to 18.0s)
        HighlightCandidate(
            start_time=3.0,
            end_time=18.0,
            duration=15.0,
            title="Clip 2 (Overlapping)",
            hook="Hook 2",
            reason="Reason 2",
            confidence_score=0.85,
        ),
        # Candidate 3: Distinct moment starting at 20.0s to 35.0s
        HighlightCandidate(
            start_time=20.0,
            end_time=35.0,
            duration=15.0,
            title="Clip 3 (Distinct)",
            hook="Hook 3",
            reason="Reason 3",
            confidence_score=0.90,
        ),
    ]

    selected = HighlightRanker.select_top_highlights(
        candidates=candidates,
        target_count=2,
        source_duration=60.0,
        max_overlap_seconds=4.0,
    )

    # Candidate 2 should be rejected due to overlap with higher-scoring Candidate 1
    assert len(selected) == 2
    titles = [c.title for c in selected]
    assert "Clip 1" in titles
    assert "Clip 3 (Distinct)" in titles
    assert "Clip 2 (Overlapping)" not in titles

