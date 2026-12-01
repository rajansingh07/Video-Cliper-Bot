"""Ranks highlight candidates deterministically, deduplicates overlaps, and enforces bounds."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backend.logger import logger
from pipeline.candidate_generator import CandidateWindow
from pipeline.highlight_rules import HighlightRuleEngine, SignalBreakdown

@dataclass
class HighlightClip:
    clip_id: int
    start_time: float
    end_time: float
    duration: float
    title: str
    transcript: str
    score: float
    detection_reasons: List[str] = field(default_factory=list)
    penalties: List[str] = field(default_factory=list)
    signal_breakdown: Optional[SignalBreakdown] = None
    words: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration,
            "title": self.title,
            "transcript": self.transcript,
            "score": self.score,
            "detection_reasons": self.detection_reasons,
            "penalties": self.penalties,
            "words": self.words,
        }

class CandidateRanker:
    """Scores candidate windows with deterministic rules and removes overlaps."""

    def __init__(self, rule_engine: Optional[HighlightRuleEngine] = None):
        self.engine = rule_engine or HighlightRuleEngine()

    def rank_and_select(
        self,
        windows: List[CandidateWindow],
        target_count: int = 3,
        source_duration: float = 0.0,
        min_separation_seconds: float = 3.0,
    ) -> List[HighlightClip]:
        """
        1. Evaluates all candidates deterministically.
        2. Sorts by score descending.
        3. Removes overlapping clips using greedy interval selection.
        4. Returns top clips within target_count.
        """
        if not windows:
            return self._create_fallback_clips(source_duration, target_count)

        scored: List[Tuple[float, CandidateWindow, SignalBreakdown]] = []

        for w in windows:
            eval_res = self.engine.evaluate_candidate(
                transcript_text=w.text,
                duration=w.duration,
                words_count=w.words_count,
                audio_metrics=w.audio_metrics,
                starts_at_sentence_boundary=w.starts_at_boundary,
                ends_at_sentence_boundary=w.ends_at_boundary,
            )
            scored.append((eval_res.final_score, w, eval_res))

        # Sort primarily by final_score descending, secondarily by duration proximity
        scored.sort(key=lambda item: (item[0], item[1].words_count), reverse=True)

        selected_clips: List[HighlightClip] = []
        clip_counter = 1

        for score, w, breakdown in scored:
            if len(selected_clips) >= target_count:
                break

            # Boundary validation
            st = max(0.0, w.start_time)
            et = w.end_time
            if source_duration > 0:
                et = min(et, source_duration)
            if et - st < 5.0 or st >= et:
                continue

            # Overlap check
            has_overlap = False
            for existing in selected_clips:
                overlap_start = max(st, existing.start_time)
                overlap_end = min(et, existing.end_time)
                overlap_dur = max(0.0, overlap_end - overlap_start)
                if overlap_dur > min_separation_seconds:
                    has_overlap = True
                    break

            if not has_overlap:
                title = HighlightRuleEngine.generate_deterministic_title(w.text, clip_counter)
                word_dicts = [
                    {
                        "word": wd.word,
                        "start": wd.start,
                        "end": wd.end,
                        "probability": wd.probability,
                    }
                    for wd in w.words
                ]
                selected_clips.append(HighlightClip(
                    clip_id=clip_counter,
                    start_time=st,
                    end_time=et,
                    duration=round(et - st, 2),
                    title=title,
                    transcript=w.text,
                    score=score,
                    detection_reasons=breakdown.reasons,
                    penalties=breakdown.penalties,
                    signal_breakdown=breakdown,
                    words=word_dicts,
                ))
                clip_counter += 1

        # Fallback if no candidate met minimum threshold
        if not selected_clips:
            return self._create_fallback_clips(source_duration, target_count)

        # Sort in chronological order for logical viewing
        selected_clips.sort(key=lambda c: c.start_time)
        return selected_clips

    def _create_fallback_clips(self, duration: float, target_count: int) -> List[HighlightClip]:
        """Creates evenly spaced interval clips when transcript contains zero speech."""
        clips = []
        if duration <= 10.0:
            return [
                HighlightClip(
                    clip_id=1,
                    start_time=0.0,
                    end_time=duration,
                    duration=duration,
                    title="Video Highlight",
                    transcript="Video action clip",
                    score=50.0,
                    detection_reasons=["Time-based sequence segment"],
                )
            ]

        clip_len = min(30.0, duration / max(1, target_count))
        step = (duration - clip_len) / max(1, target_count)

        for i in range(target_count):
            st = round(i * step, 2)
            et = round(min(st + clip_len, duration), 2)
            clips.append(HighlightClip(
                clip_id=i + 1,
                start_time=st,
                end_time=et,
                duration=round(et - st, 2),
                title=f"Highlight Clip #{i + 1}",
                transcript=f"Segment {i + 1}",
                score=round(50.0 - (i * 2.0), 2),
                detection_reasons=["Evenly paced fallback window"],
            ))
        return clips
