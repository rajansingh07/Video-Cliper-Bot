"""Unit tests for sentence boundary snapping, temporal NMS, and MMR diversity filtering."""
import pytest
from candidates.extractor import CandidateExtractor
from candidates.models import CandidateClip
from probe.timeline import WordToken


def test_sentence_boundary_snapping():
    """Verify that rough timestamps snap to preceding sentence starts and concluding punctuation."""
    words = [
        WordToken("Welcome", 0.0, 0.4, 0.99),
        WordToken("to", 0.45, 0.6, 0.99),
        WordToken("this", 0.65, 0.8, 0.99),
        WordToken("channel.", 0.85, 1.2, 0.99),
        # Sentence 2 starts at 1.5
        WordToken("Today", 1.5, 1.8, 0.99),
        WordToken("we", 1.85, 2.0, 0.99),
        WordToken("will", 2.05, 2.2, 0.99),
        WordToken("learn", 2.25, 2.5, 0.99),
        WordToken("the", 2.55, 2.7, 0.99),
        WordToken("secret.", 2.75, 3.2, 0.99),
        # Sentence 3 starts at 3.5
        WordToken("Make", 3.5, 3.7, 0.99),
        WordToken("sure", 3.75, 4.0, 0.99),
        WordToken("to", 4.05, 4.2, 0.99),
        WordToken("subscribe!", 4.25, 4.8, 0.99),
    ]

    # Rough interval 1.3 to 3.0 should snap to Sentence 2: [1.5, 3.2]
    snap_start, snap_end = CandidateExtractor._snap_boundaries(words, rough_start=1.3, rough_end=3.0, total_dur=10.0)
    assert snap_start == 1.5
    assert snap_end == 3.2


def test_temporal_nms_suppression():
    """Verify that overlapping candidates are suppressed by IoU threshold."""
    c1 = CandidateClip(
        candidate_id="c1",
        start_time=10.0,
        end_time=40.0,
        duration=30.0,
        signal_score=0.92,
        peak_time=25.0,
        text="The highest scoring highlight moment",
    )
    # c2 overlaps heavily with c1 (IoU > 0.50), lower score
    c2 = CandidateClip(
        candidate_id="c2",
        start_time=12.0,
        end_time=38.0,
        duration=26.0,
        signal_score=0.75,
        peak_time=24.0,
        text="Overlapping highlight moment",
    )
    # c3 is completely separate in time
    c3 = CandidateClip(
        candidate_id="c3",
        start_time=70.0,
        end_time=100.0,
        duration=30.0,
        signal_score=0.85,
        peak_time=85.0,
        text="A distinct second highlight moment",
    )

    kept = CandidateExtractor._apply_nms([c1, c2, c3], iou_threshold=0.30)
    kept_ids = [c.candidate_id for c in kept]

    assert "c1" in kept_ids
    assert "c3" in kept_ids
    assert "c2" not in kept_ids, "Overlapping lower-scoring c2 must be suppressed"


def test_mmr_diversity_filter():
    """Verify that MMR penalizes redundant / duplicate content."""
    c1 = CandidateClip(
        candidate_id="c1",
        start_time=10.0,
        end_time=30.0,
        duration=20.0,
        signal_score=0.95,
        peak_time=20.0,
        text="how to make passive income online with trading and stocks",
    )
    # c2 has very similar words to c1
    c2 = CandidateClip(
        candidate_id="c2",
        start_time=40.0,
        end_time=60.0,
        duration=20.0,
        signal_score=0.90,
        peak_time=50.0,
        text="how to make passive income online with trading cryptocurrency",
    )
    # c3 has completely different topic/vocabulary
    c3 = CandidateClip(
        candidate_id="c3",
        start_time=70.0,
        end_time=90.0,
        duration=20.0,
        signal_score=0.82,
        peak_time=80.0,
        text="nutrition tips for marathon running and hydration strategies",
    )

    # When target count is 2, MMR with strong lambda should pick c1 and c3 rather than c1 and c2
    diversified = CandidateExtractor._apply_mmr_diversity([c1, c2, c3], target_count=2, lambda_param=0.4)
    div_ids = [c.candidate_id for c in diversified]

    assert "c1" in div_ids
    assert "c3" in div_ids
