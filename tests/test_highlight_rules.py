"""Unit tests for every individual deterministic highlight detection rule and penalty."""
import pytest
from pipeline.highlight_rules import HighlightRuleEngine, RuleWeights

@pytest.fixture
def rule_engine():
    return HighlightRuleEngine()

def test_hook_detection_rules(rule_engine: HighlightRuleEngine):
    hook_phrases = [
        "Here is why ninety percent of businesses fail in year one.",
        "The biggest mistake people make with their finances is saving in cash.",
        "You need to know this before buying your first house.",
        "The secret is that compounding happens in the final five years.",
        "Let me explain how the top one percent actually invest.",
        "Nobody tells you about the tax implications of remote work.",
        "The truth about passive income is that it requires upfront sweat equity.",
        "Stop doing this with your morning routine immediately.",
        "Three reasons why your website does not convert visitors.",
        "What happens when you cut sugar for thirty days.",
    ]
    for phrase in hook_phrases:
        res = rule_engine.evaluate_candidate(
            transcript_text=phrase + " This changes everything you do.",
            duration=15.0,
            words_count=len(phrase.split()) + 5,
        )
        assert res.hook_score >= 15.0, f"Failed to detect hook in: {phrase}"
        assert any("hook" in r.lower() for r in res.reasons)

def test_question_detection_rules(rule_engine: HighlightRuleEngine):
    questions = [
        "Why does gravity pull everything toward the center of mass?",
        "How can anyone learn programming without a computer science degree?",
        "What if we have been solving the wrong problem the whole time?",
        "Have you ever noticed how airplanes board passengers?",
        "Did you know that honey never truly spoils in thousands of years?",
        "Is it possible to double your deep work output?",
    ]
    for q in questions:
        res = rule_engine.evaluate_candidate(
            transcript_text=q + " The answer will surprise you.",
            duration=15.0,
            words_count=len(q.split()) + 5,
        )
        assert res.question_score >= 10.0, f"Failed question rule for: {q}"
        assert any("question" in r.lower() for r in res.reasons)

def test_storytelling_and_conclusion_rules(rule_engine: HighlightRuleEngine):
    story_text = (
        "One day we ran completely out of capital. "
        "The problem was our server costs doubled overnight. "
        "Suddenly our primary customer left, but then I realized we had a backup plan. "
        "The result was that we restructured our architecture. "
        "That is why you must always maintain cash reserves. "
        "In conclusion, resilience is the only competitive moat."
    )
    res = rule_engine.evaluate_candidate(
        transcript_text=story_text,
        duration=25.0,
        words_count=len(story_text.split()),
    )
    assert res.story_conclusion_score >= 7.0
    assert any("story" in r.lower() or "narrative" in r.lower() for r in res.reasons)
    assert any("conclusion" in r.lower() for r in res.reasons)

def test_interesting_keywords(rule_engine: HighlightRuleEngine):
    kw_text = "This critical breakthrough is an absolute game changer that reveals the hidden trap in finance."
    res = rule_engine.evaluate_candidate(
        transcript_text=kw_text,
        duration=15.0,
        words_count=len(kw_text.split()),
    )
    assert res.keyword_score >= 9.0
    assert any("keywords" in r.lower() for r in res.reasons)

def test_speech_density_scoring(rule_engine: HighlightRuleEngine):
    # Optimal: 2.8 words/second (42 words in 15 seconds)
    optimal_text = " ".join(["word"] * 42)
    res_opt = rule_engine.evaluate_candidate(optimal_text, duration=15.0, words_count=42)
    assert res_opt.speech_density_score == 10.0

    # Very slow speech: 1.0 words/second (15 words in 15 seconds)
    slow_text = " ".join(["word"] * 15)
    res_slow = rule_engine.evaluate_candidate(slow_text, duration=15.0, words_count=15)
    assert res_slow.speech_density_score <= 5.0

def test_audio_energy_and_silence_signals(rule_engine: HighlightRuleEngine):
    # Good vocal dynamic range with low silence
    good_audio = {"silence_ratio": 0.05, "energy_variance": 6.5, "peak_count": 2}
    res_good = rule_engine.evaluate_candidate("Valid speech text.", duration=15.0, words_count=20, audio_metrics=good_audio)
    assert res_good.audio_energy_score >= 8.0

    # Flat monotone hum
    flat_audio = {"silence_ratio": 0.05, "energy_variance": 1.2, "peak_count": 0}
    res_flat = rule_engine.evaluate_candidate("Valid speech text.", duration=15.0, words_count=20, audio_metrics=flat_audio)
    assert res_flat.audio_energy_score <= 4.0

def test_sentence_completeness(rule_engine: HighlightRuleEngine):
    # Complete start and complete end
    res_complete = rule_engine.evaluate_candidate(
        "Complete thought sentence.", duration=10.0, words_count=15,
        starts_at_sentence_boundary=True, ends_at_sentence_boundary=True,
    )
    assert res_complete.sentence_completeness_score == 15.0

    # Cut mid-sentence
    res_incomplete = rule_engine.evaluate_candidate(
        "incomplete fragment without", duration=10.0, words_count=15,
        starts_at_sentence_boundary=False, ends_at_sentence_boundary=False,
    )
    assert res_incomplete.sentence_completeness_score <= 5.0

def test_penalties(rule_engine: HighlightRuleEngine):
    # 1. Excessive filler words
    filler_text = "Um like you know basically like literally sort of um whatever."
    res_filler = rule_engine.evaluate_candidate(filler_text, duration=15.0, words_count=15)
    assert res_filler.penalty_deduction >= 10.0
    assert any("filler" in p.lower() for p in res_filler.penalties)

    # 2. Dangling conjunction opening
    conjunction_text = "And so we decided to leave early."
    res_conj = rule_engine.evaluate_candidate(conjunction_text, duration=10.0, words_count=12)
    assert any("conjunction" in p.lower() for p in res_conj.penalties)

    # 3. Excessive silence penalty
    silence_audio = {"silence_ratio": 0.45, "energy_variance": 2.0, "peak_count": 0}
    res_silence = rule_engine.evaluate_candidate("Short line.", duration=15.0, words_count=10, audio_metrics=silence_audio)
    assert any("silence" in p.lower() for p in res_silence.penalties)

def test_score_clamping(rule_engine: HighlightRuleEngine):
    # Check that score never exceeds 100 or drops below 0
    res_clamped = rule_engine.evaluate_candidate(
        "Here is why the biggest mistake happens. Why does nobody tell you about this critical secret?",
        duration=15.0,
        words_count=40,
        starts_at_sentence_boundary=True,
        ends_at_sentence_boundary=True,
    )
    assert 0.0 <= res_clamped.final_score <= 100.0

def test_deterministic_title_generation():
    # Hook title
    title1 = HighlightRuleEngine.generate_deterministic_title("Here is why ninety percent of creators fail.")
    assert "Here Is Why" in title1 or "Creators Fail" in title1

    # Question title
    title2 = HighlightRuleEngine.generate_deterministic_title("Why does the economy crash every decade? Let me explain.")
    assert "Why Does" in title2

    # Standard sentence title
    title3 = HighlightRuleEngine.generate_deterministic_title("Software engineering requires deep discipline and continuous learning.")
    assert len(title3.split()) >= 3
