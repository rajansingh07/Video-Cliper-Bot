"""Tests for candidate ranking, overlap removal, bounds checking, and fallback."""
from pipeline.candidate_generator import CandidateGenerator, SentenceUnit
from pipeline.candidate_ranker import CandidateRanker, HighlightClip

def test_overlapping_candidate_removal():
    sentences = [
        SentenceUnit(sentence_id=1, start_time=0.0, end_time=10.0, text="Here is why the biggest mistake in investing happens."),
        SentenceUnit(sentence_id=2, start_time=10.2, end_time=20.0, text="People chase past returns and ignore risk."),
        SentenceUnit(sentence_id=3, start_time=20.5, end_time=30.0, text="Did you know that holding low cost indexes outperforms?"),
        SentenceUnit(sentence_id=4, start_time=30.2, end_time=40.0, text="In conclusion patience creates generational wealth."),
    ]

    windows = CandidateGenerator.generate_windows(sentences, target_duration=18.0)
    ranker = CandidateRanker()

    selected = ranker.rank_and_select(windows, target_count=2, source_duration=45.0, min_separation_seconds=3.0)

    assert len(selected) <= 2
    # Ensure selected clips do not overlap significantly
    if len(selected) == 2:
        c1, c2 = selected[0], selected[1]
        assert c1.end_time <= c2.start_time or c2.end_time <= c1.start_time

def test_source_duration_bounds():
    sentences = [
        SentenceUnit(sentence_id=1, start_time=0.0, end_time=15.0, text="Here is why you must pay attention."),
        SentenceUnit(sentence_id=2, start_time=15.0, end_time=45.0, text="This sentence runs past the short video duration limit."),
    ]

    windows = CandidateGenerator.generate_windows(sentences, target_duration=20.0)
    ranker = CandidateRanker()

    # Source duration is 25.0 seconds
    selected = ranker.rank_and_select(windows, target_count=3, source_duration=25.0)

    for clip in selected:
        assert clip.end_time <= 25.0
        assert clip.start_time >= 0.0

def test_video_with_no_speech_fallback():
    ranker = CandidateRanker()
    # Empty windows (e.g. background music / silent video)
    fallback_clips = ranker.rank_and_select(
        windows=[],
        target_count=3,
        source_duration=60.0,
    )

    assert len(fallback_clips) == 3
    assert fallback_clips[0].start_time == 0.0
    assert fallback_clips[-1].end_time <= 60.0
    for c in fallback_clips:
        assert c.score > 0
        assert "fallback" in c.detection_reasons[0].lower() or "segment" in c.detection_reasons[0].lower()
