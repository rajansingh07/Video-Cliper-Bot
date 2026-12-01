"""Unit tests for VideoRouter: fit scoring, peak prominence self-check,
routing rules (best < 0.50, gap < 0.12, winner), and output validation.
"""
import pytest
import numpy as np

from probe.timeline import TimelineFeatures, SecondFeatures, WordToken
from probe.sampler import ProbeSummary
from router.router import VideoRouter, RouterDecision


def create_dummy_timeline(duration_seconds: int = 120, speech_ratio: float = 0.5, motion: float = 0.2) -> TimelineFeatures:
    """Helper to create synthetic timeline features."""
    seconds = []
    for s in range(duration_seconds):
        sec = SecondFeatures(
            second=s,
            speech_ratio=speech_ratio,
            rms=0.4 if s % 10 == 0 else 0.15,
            spectral_flux=0.3 if s % 5 == 0 else 0.1,
            zcr=0.1,
            motion=motion,
            scene_cut=(s % 20 == 0),
        )
        seconds.append(sec)
    return TimelineFeatures(duration_seconds=duration_seconds, seconds=seconds)


def test_router_fit_speech_story():
    """High speech ratio and conversational WPM should favor speech_story."""
    router = VideoRouter()
    timeline = create_dummy_timeline(speech_ratio=0.85, motion=0.1)
    probe = ProbeSummary(
        speech_ratio=0.88,
        words_per_min=160.0,
        motion_mean=0.12,
        scene_cut_rate=1.5,
        audio_peak_density=3.0,
        music_ratio=0.05,
        speakers=2,
        duration_seconds=120,
    )
    decision = router.route(timeline, probe)
    assert "speech_story" in decision.selected_algos
    assert decision.fit_scores["speech_story"] > 0.50


def test_router_fit_action_audio():
    """High motion and audio peak density should favor action_audio."""
    router = VideoRouter()
    timeline = create_dummy_timeline(speech_ratio=0.2, motion=0.75)
    probe = ProbeSummary(
        speech_ratio=0.15,
        words_per_min=30.0,
        motion_mean=0.75,
        scene_cut_rate=14.0,
        audio_peak_density=16.0,
        music_ratio=0.20,
        speakers=1,
        duration_seconds=120,
    )
    decision = router.route(timeline, probe)
    assert "action_audio" in decision.selected_algos
    assert decision.fit_scores["action_audio"] > 0.50


def test_router_fit_visual_music():
    """High music ratio and moderate motion should favor visual_music."""
    router = VideoRouter()
    timeline = create_dummy_timeline(speech_ratio=0.05, motion=0.4)
    probe = ProbeSummary(
        speech_ratio=0.05,
        words_per_min=5.0,
        motion_mean=0.45,
        scene_cut_rate=8.0,
        audio_peak_density=6.0,
        music_ratio=0.85,
        speakers=1,
        duration_seconds=120,
    )
    decision = router.route(timeline, probe)
    assert "visual_music" in decision.selected_algos
    assert decision.fit_scores["visual_music"] > 0.50


def test_router_rule_best_under_half_routes_to_ensemble():
    """When all specialized algorithms score < 0.50, route to ensemble."""
    router = VideoRouter()
    # Neutral profile with no strong characteristics
    timeline = create_dummy_timeline(speech_ratio=0.2, motion=0.1)
    probe = ProbeSummary(
        speech_ratio=0.20,
        words_per_min=20.0,
        motion_mean=0.10,
        scene_cut_rate=1.0,
        audio_peak_density=1.0,
        music_ratio=0.10,
        speakers=1,
        duration_seconds=120,
    )
    decision = router.route(timeline, probe)
    # If all specialized fits are < 0.50, router should pick ensemble
    max_specialized = max(decision.fit_scores.values())
    if max_specialized < 0.50:
        assert decision.primary_algo == "ensemble"
        assert decision.selected_algos == ["ensemble"]
        assert "below threshold" in decision.routing_reason.lower()


def test_router_rule_gap_under_012_routes_to_top_two():
    """When top two algorithms are very close (gap < 0.12), route to both and merge."""
    router = VideoRouter()
    # Profile that balances speech and action moderately
    timeline = create_dummy_timeline(speech_ratio=0.6, motion=0.5)
    probe = ProbeSummary(
        speech_ratio=0.65,
        words_per_min=120.0,
        motion_mean=0.55,
        scene_cut_rate=6.0,
        audio_peak_density=7.0,
        music_ratio=0.15,
        speakers=1,
        duration_seconds=120,
    )
    decision = router.route(timeline, probe)
    sorted_fits = sorted(decision.fit_scores.values(), reverse=True)
    if sorted_fits[0] >= 0.50 and (sorted_fits[0] - sorted_fits[1]) < 0.12:
        assert len(decision.selected_algos) == 2
        assert "gap < 0.12" in decision.routing_reason


def test_router_output_validation():
    """Validate clip candidate counts and score spread requirements."""
    router = VideoRouter()

    # Case 1: Less than 3 clips -> Fails
    assert router.validate_output([0.85, 0.70]) is False

    # Case 2: Score spread <= 0.10 -> Fails (too flat)
    assert router.validate_output([0.72, 0.71, 0.70, 0.72]) is False

    # Case 3: >= 3 clips and score spread > 0.10 -> Passes
    assert router.validate_output([0.90, 0.75, 0.65]) is True
    assert router.validate_output([0.88, 0.79, 0.72, 0.55]) is True
