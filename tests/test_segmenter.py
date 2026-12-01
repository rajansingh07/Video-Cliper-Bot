"""Tests for sentence extraction and rolling window segmenter."""
from pipeline.segmenter import TranscriptSegmenter

def test_sentence_block_extraction(sample_transcript):
    sentences = TranscriptSegmenter.extract_sentence_blocks(sample_transcript)
    assert len(sentences) >= 3

    # First sentence should be the question
    s1 = sentences[0]
    assert "Why do ninety percent of content creators fail on YouTube?" in s1.text
    assert s1.start == 0.0
    assert s1.end == 4.5
    assert len(s1.words) > 0

def test_candidate_window_generation(sample_transcript):
    sentences = TranscriptSegmenter.extract_sentence_blocks(sample_transcript)
    windows = TranscriptSegmenter.generate_candidate_windows(
        sentences=sentences,
        target_duration=15.0,
        min_duration=8.0,
        max_duration=25.0,
    )
    assert len(windows) > 0

    for w in windows:
        assert 8.0 <= w.duration <= 25.0
        assert w.word_count >= 5
        assert len(w.text) > 10
        assert w.start_time < w.end_time

