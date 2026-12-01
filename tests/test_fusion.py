"""Unit tests for MultiModalFusion:
- Confidence-weighted renormalization
- Missing signal exclusion (never treated as zero)
- Multi-signal support rule (>= 2 signals >= 0.40 or super-peak >= 0.85)
- Weak single signal damping
"""
import pytest
import numpy as np

from ensemble.fusion import MultiModalFusion
from probe.timeline import TimelineFeatures, SecondFeatures, WordToken


def create_mock_timeline_for_fusion(duration_seconds: int = 20) -> TimelineFeatures:
    """Creates synthetic timeline for testing fusion dynamics."""
    seconds = []
    for s in range(duration_seconds):
        words = []
        if s == 5:
            words = [
                WordToken(word="The", start=5.0, end=5.2, probability=0.99),
                WordToken(word="secret", start=5.25, end=5.6, probability=0.99),
                WordToken(word="is", start=5.65, end=5.9, probability=0.99),
            ]
        sec = SecondFeatures(
            second=s,
            words=words,
            speech_ratio=0.85 if s == 5 else 0.0,
            rms=0.75 if s == 5 else 0.1,
            spectral_flux=0.6 if s in [5, 10] else 0.1,
            zcr=0.1,
            motion=0.85 if s == 10 else 0.1,
            scene_cut=(s == 10),
            retention=None,  # Missing retention
        )
        seconds.append(sec)
    return TimelineFeatures(duration_seconds=duration_seconds, seconds=seconds)


def test_fusion_missing_signal_exclusion():
    """Verify that when retention is missing (None), it is excluded and weights renormalize."""
    timeline = create_mock_timeline_for_fusion(duration_seconds=15)
    fusion = MultiModalFusion(base_weights={"text": 0.40, "audio": 0.40, "visual": 0.20, "retention": 0.20})

    fused_scores, per_detector = fusion.fuse(timeline)
    assert len(fused_scores) == 15
    assert "retention" not in per_detector
    assert "text" in per_detector
    assert "audio" in per_detector
    assert "visual" in per_detector

    # Scores should be normalized within [0, 1]
    assert np.all(fused_scores >= 0.0)
    assert np.all(fused_scores <= 1.0)


def test_fusion_with_retention_signal():
    """When retention timeline is provided, it should be included and factored in."""
    timeline = create_mock_timeline_for_fusion(duration_seconds=15)
    for s in timeline.seconds:
        s.retention = 0.85

    fusion = MultiModalFusion()
    fused_scores, per_detector = fusion.fuse(timeline)
    assert "retention" in per_detector
    assert np.all(per_detector["retention"] > 0.0)


def test_fusion_support_rule_multi_signal():
    """Second 5 has high audio and high speech/text -> passes support rule without damping."""
    timeline = create_mock_timeline_for_fusion(duration_seconds=15)
    fusion = MultiModalFusion()
    fused_scores, per_detector = fusion.fuse(timeline)

    # At second 5, audio score and text score are both active and high
    score_at_5 = fused_scores[5]
    assert score_at_5 > 0.30


def test_fusion_support_rule_damping_weak_signals():
    """Seconds with only a single weak signal should be damped by * 0.35."""
    duration = 10
    seconds = []
    for s in range(duration):
        sec = SecondFeatures(
            second=s,
            words=[],
            speech_ratio=0.0,
            rms=0.45 if s == 3 else 0.05,  # Only audio is slightly above 0.40, visual and text are 0
            spectral_flux=0.1,
            zcr=0.05,
            motion=0.05,
            scene_cut=False,
            retention=None,
        )
        seconds.append(sec)

    timeline = TimelineFeatures(duration_seconds=duration, seconds=seconds)
    fusion = MultiModalFusion()
    fused_scores, _ = fusion.fuse(timeline)

    # Because only 1 signal is above 0.40 and below 0.85, it is damped
    assert fused_scores[3] < 0.40
