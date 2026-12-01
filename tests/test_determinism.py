"""Tests for strict algorithmic determinism, idempotency, and repeatability."""
from pipeline.candidate_generator import CandidateGenerator, SentenceUnit
from pipeline.candidate_ranker import CandidateRanker
from pipeline.highlight_rules import HighlightRuleEngine

def test_strict_scoring_determinism():
    """
    Verifies that running scoring rules 20 times on identical input
    yields the exact identical numeric scores, signal breakdown, and reasons.
    """
    engine = HighlightRuleEngine()
    transcript = (
        "Here is why most entrepreneurs fail in their first year. "
        "The problem was not their product, but their customer acquisition. "
        "Have you ever tried selling without a proven message? "
        "Suddenly everything becomes clear when you focus on retention. "
        "That is why you must master distribution."
    )
    audio_metrics = {"silence_ratio": 0.08, "energy_variance": 5.4, "peak_count": 2}

    baseline = engine.evaluate_candidate(
        transcript_text=transcript,
        duration=28.0,
        words_count=len(transcript.split()),
        audio_metrics=audio_metrics,
        starts_at_sentence_boundary=True,
        ends_at_sentence_boundary=True,
    )

    for i in range(20):
        run = engine.evaluate_candidate(
            transcript_text=transcript,
            duration=28.0,
            words_count=len(transcript.split()),
            audio_metrics=audio_metrics,
            starts_at_sentence_boundary=True,
            ends_at_sentence_boundary=True,
        )
        assert run.final_score == baseline.final_score
        assert run.hook_score == baseline.hook_score
        assert run.question_score == baseline.question_score
        assert run.sentence_completeness_score == baseline.sentence_completeness_score
        assert run.reasons == baseline.reasons
        assert run.penalties == baseline.penalties

def test_candidate_ranking_determinism():
    """
    Verifies that candidate ranking and selection produces identical ordered clips.
    """
    sentences = [
        SentenceUnit(sentence_id=1, start_time=0.0, end_time=6.0, text="Here is why ninety percent of content fails on social media."),
        SentenceUnit(sentence_id=2, start_time=6.2, end_time=13.0, text="The secret is understanding the first three seconds."),
        SentenceUnit(sentence_id=3, start_time=13.5, end_time=20.0, text="Did you know that retention drops immediately without a hook?"),
        SentenceUnit(sentence_id=4, start_time=20.5, end_time=27.0, text="The problem was people focus on visual effects instead of message."),
        SentenceUnit(sentence_id=5, start_time=27.5, end_time=35.0, text="That is why storytelling structure is the number one skill."),
    ]

    windows = CandidateGenerator.generate_windows(sentences, target_duration=15.0)
    ranker = CandidateRanker()

    first_selection = ranker.rank_and_select(windows, target_count=2, source_duration=40.0)

    for _ in range(10):
        repeat_selection = ranker.rank_and_select(windows, target_count=2, source_duration=40.0)
        assert len(repeat_selection) == len(first_selection)
        for c1, c2 in zip(first_selection, repeat_selection):
            assert c1.clip_id == c2.clip_id
            assert c1.start_time == c2.start_time
            assert c1.end_time == c2.end_time
            assert c1.score == c2.score
            assert c1.title == c2.title
            assert c1.detection_reasons == c2.detection_reasons
