"""Unit tests for LLMReranker:
- Word trims to timestamps conversion (never directly passing or receiving timestamps)
- Blended score calculation: final = (1 - 0.5*conf) * signal + 0.5*conf * llm
- Fallback scoring when LLM is unavailable or disabled
- Prompt format checking (IDs only)
"""
import pytest
from unittest.mock import AsyncMock, MagicMock

from candidates.models import CandidateClip
from llm.client import LLMClient
from llm.reranker import LLMReranker
from probe.timeline import WordToken


def make_dummy_words(count: int = 15) -> list[WordToken]:
    words = []
    for i in range(count):
        words.append(WordToken(
            word=f"word{i}",
            start=float(i * 2),
            end=float(i * 2 + 1.5),
            probability=0.99,
        ))
    return words


def test_llm_reranker_prompt_contains_no_timestamps():
    """Verify that candidates are passed by ID only without start/end timestamps."""
    words = make_dummy_words(10)
    candidate = CandidateClip(
        candidate_id="cand_abc123",
        start_time=12.5,
        end_time=32.5,
        duration=20.0,
        signal_score=0.85,
        peak_time=22.0,
        text="This is a test candidate clip for short form video",
        words=words,
    )
    reranker = LLMReranker()
    prompt = reranker._build_prompt([candidate])

    assert "cand_abc123" in prompt
    assert "DO NOT output any timestamps" in prompt
    # Ensure exact timestamp numbers are not passed
    assert "12.5" not in prompt
    assert "32.5" not in prompt


def test_word_trims_to_timestamps_conversion():
    """Verify that trim_start_words and trim_end_words convert accurately to start_time and end_time."""
    words = make_dummy_words(15)  # 0.0 to 29.5 seconds
    candidate = CandidateClip(
        candidate_id="cand_trim",
        start_time=0.0,
        end_time=29.5,
        duration=29.5,
        signal_score=0.80,
        peak_time=15.0,
        text=" ".join(w.word for w in words),
        words=words,
    )

    reranker = LLMReranker()
    # Trim 2 words from start (word2 starts at 4.0), and 2 words from end (word12 ends at 25.5)
    reranker._apply_word_trims(candidate, trim_start=2, trim_end=2)

    assert candidate.start_time == 4.0
    assert candidate.end_time == 25.5
    assert candidate.duration == 21.5
    assert candidate.words[0].word == "word2"
    assert candidate.words[-1].word == "word12"


def test_blended_score_calculation():
    """Verify formula: final = (1 - 0.5*conf) * signal + (0.5*conf) * llm."""
    words = make_dummy_words(12)
    candidate = CandidateClip(
        candidate_id="cand_score",
        start_time=0.0,
        end_time=24.0,
        duration=24.0,
        signal_score=0.70,
        peak_time=12.0,
        text="Blended scoring formula verification test",
        words=words,
    )

    reranker = LLMReranker()
    # Mock evaluation with conf=0.80 and all component scores = 0.90
    eval_dict = {
        "candidate_id": "cand_score",
        "hook_score": 0.90,
        "standalone_score": 0.90,
        "payoff_score": 0.90,
        "value_score": 0.90,
        "ending_score": 0.90,
        "confidence": 0.80,
        "reject": False,
        "title": "Optimized Short Title",
        "reason": "Strong engagement",
        "trim_start_words": 0,
        "trim_end_words": 0,
    }

    reranker._apply_evaluations([candidate], [eval_dict])

    # Expected:
    # llm_score = 0.90
    # final = (1 - 0.5 * 0.8) * 0.70 + (0.5 * 0.8) * 0.90 = 0.60 * 0.70 + 0.40 * 0.90 = 0.42 + 0.36 = 0.78
    assert candidate.llm_score == 0.90
    assert candidate.llm_confidence == 0.80
    assert candidate.final_score == 0.78
    assert candidate.title == "Optimized Short Title"


@pytest.mark.asyncio
async def test_fallback_when_llm_disabled():
    """Verify that disabled LLM safely falls back to signal scores and deterministic titles."""
    words = make_dummy_words(8)
    candidate = CandidateClip(
        candidate_id="cand_fallback",
        start_time=0.0,
        end_time=16.0,
        duration=16.0,
        signal_score=0.82,
        peak_time=8.0,
        text="Why ninety percent fail in content creation",
        words=words,
    )

    mock_client = MagicMock(spec=LLMClient)
    mock_client.enabled = False
    mock_client.api_key = None

    reranker = LLMReranker(client=mock_client)
    res = await reranker.rerank_candidates([candidate])

    assert len(res) == 1
    assert res[0].final_score == 0.82
    assert res[0].llm_score is None
    assert "Ranked via multi-modal" in res[0].reason
    assert res[0].title != ""
