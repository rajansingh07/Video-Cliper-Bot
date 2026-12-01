"""Generates candidate highlight windows aligned to grammatical sentence boundaries."""
from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional

from pipeline.audio import AudioAnalysisResult
from pipeline.transcription import TranscriptResult, TranscriptSegment, WordTimestamp

@dataclass
class SentenceUnit:
    sentence_id: int
    start_time: float
    end_time: float
    text: str
    words: List[WordTimestamp] = field(default_factory=list)

@dataclass
class CandidateWindow:
    window_id: int
    start_time: float
    end_time: float
    duration: float
    text: str
    words_count: int
    words: List[WordTimestamp] = field(default_factory=list)
    audio_metrics: Dict[str, float] = field(default_factory=dict)
    starts_at_boundary: bool = True
    ends_at_boundary: bool = True

class CandidateGenerator:
    """Extracts sentence units and constructs sliding candidate windows."""

    PUNCT_ENDINGS = (".", "!", "?", "...")

    @classmethod
    def extract_sentence_units(cls, transcript: TranscriptResult) -> List[SentenceUnit]:
        """Groups words or segments into complete sentences based on punctuation and pauses."""
        units: List[SentenceUnit] = []
        cur_words: List[WordTimestamp] = []
        cur_text_tokens: List[str] = []
        sent_start: Optional[float] = None
        sent_id = 0

        # 1. Process from word-level timestamps if available
        all_words: List[WordTimestamp] = []
        for s in transcript.segments:
            all_words.extend(s.words)

        if all_words:
            for w in all_words:
                w_str = w.word.strip()
                if not w_str:
                    continue

                if sent_start is None:
                    sent_start = w.start

                cur_words.append(w)
                cur_text_tokens.append(w_str)

                # Termination check
                has_punct = any(w_str.endswith(p) for p in cls.PUNCT_ENDINGS)
                if has_punct and len(cur_text_tokens) >= 3:
                    sent_end = w.end
                    units.append(SentenceUnit(
                        sentence_id=sent_id,
                        start_time=round(sent_start, 2),
                        end_time=round(sent_end, 2),
                        text=" ".join(cur_text_tokens),
                        words=list(cur_words),
                    ))
                    cur_words = []
                    cur_text_tokens = []
                    sent_start = None
                    sent_id += 1

            # Trailing sentence
            if cur_text_tokens and sent_start is not None:
                units.append(SentenceUnit(
                    sentence_id=sent_id,
                    start_time=round(sent_start, 2),
                    end_time=round(cur_words[-1].end, 2),
                    text=" ".join(cur_text_tokens),
                    words=list(cur_words),
                ))

        else:
            # Fallback to segment timestamps
            for s in transcript.segments:
                units.append(SentenceUnit(
                    sentence_id=sent_id,
                    start_time=s.start,
                    end_time=s.end,
                    text=s.text,
                    words=[],
                ))
                sent_id += 1

        return units

    @classmethod
    def generate_windows(
        cls,
        sentences: List[SentenceUnit],
        target_duration: float = 30.0,
        audio_analysis: Optional[AudioAnalysisResult] = None,
        step_sentences: int = 1,
    ) -> List[CandidateWindow]:
        """
        Creates rolling candidate windows around target_duration (e.g. 15s, 30s, 45s, 60s, 90s).
        Allows duration variation of ±35% to strictly respect sentence boundaries.
        """
        if not sentences:
            return []

        min_dur = max(8.0, target_duration * 0.65)
        max_dur = target_duration * 1.35

        windows: List[CandidateWindow] = []
        n = len(sentences)
        win_id = 0

        for i in range(0, n, max(1, step_sentences)):
            start_t = sentences[i].start_time
            acc_tokens: List[str] = []
            acc_words: List[WordTimestamp] = []

            for j in range(i, n):
                s = sentences[j]
                candidate_dur = s.end_time - start_t
                acc_tokens.append(s.text)
                acc_words.extend(s.words)

                if min_dur <= candidate_dur <= max_dur:
                    full_str = " ".join(acc_tokens).strip()
                    word_count = len(full_str.split())

                    # Fetch audio acoustic features if available
                    metrics = {}
                    if audio_analysis:
                        metrics = audio_analysis.get_window_features(start_t, s.end_time)

                    windows.append(CandidateWindow(
                        window_id=win_id,
                        start_time=round(start_t, 2),
                        end_time=round(s.end_time, 2),
                        duration=round(candidate_dur, 2),
                        text=full_str,
                        words_count=word_count,
                        words=list(acc_words),
                        audio_metrics=metrics,
                        starts_at_boundary=True,
                        ends_at_boundary=True,
                    ))
                    win_id += 1

                if candidate_dur > max_dur:
                    break

        return windows
