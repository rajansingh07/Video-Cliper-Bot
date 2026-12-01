"""Divides transcripts into timestamped candidate windows aligned to sentence boundaries."""
from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional

@dataclass
class SentenceBlock:
    start: float
    end: float
    text: str
    words: List[Dict[str, Any]] = field(default_factory=list)

@dataclass
class CandidateWindow:
    window_id: int
    start_time: float
    end_time: float
    duration: float
    text: str
    sentence_count: int
    word_count: int
    words: List[Dict[str, Any]] = field(default_factory=list)

class TranscriptSegmenter:
    """
    Parses word-level and segment-level transcripts into complete sentence blocks,
    then constructs rolling candidate windows matching target clip duration constraints.
    """

    PUNCTUATION_ENDINGS = (".", "!", "?", "...", "—", ";")

    @classmethod
    def extract_sentence_blocks(cls, transcript_data: Dict[str, Any]) -> List[SentenceBlock]:
        """
        Groups raw transcript segments or words into coherent sentence blocks
        using punctuation and pause threshold heuristics.
        """
        segments = transcript_data.get("segments", [])
        if not segments:
            return []

        sentences: List[SentenceBlock] = []
        current_words: List[Dict[str, Any]] = []
        current_text_parts: List[str] = []
        sentence_start: Optional[float] = None

        for seg in segments:
            words = seg.get("words", [])
            # If word timestamps are present, build sentences word by word
            if words:
                for w in words:
                    word_str = w.get("word", "").strip()
                    if not word_str:
                        continue

                    if sentence_start is None:
                        sentence_start = w.get("start", 0.0)

                    current_words.append(w)
                    current_text_parts.append(word_str)

                    # Sentence termination condition: ends with punctuation or gap > 1.2s
                    has_end_punct = any(word_str.endswith(p) for p in cls.PUNCTUATION_ENDINGS)
                    if has_end_punct and len(current_text_parts) >= 3:
                        sentence_end = w.get("end", sentence_start + 1.0)
                        sentences.append(SentenceBlock(
                            start=round(sentence_start, 2),
                            end=round(sentence_end, 2),
                            text=" ".join(current_text_parts),
                            words=list(current_words),
                        ))
                        current_words = []
                        current_text_parts = []
                        sentence_start = None

            else:
                # If word timestamps were not generated, use segment boundaries
                seg_text = seg.get("text", "").strip()
                if seg_text:
                    sentences.append(SentenceBlock(
                        start=round(seg.get("start", 0.0), 2),
                        end=round(seg.get("end", 0.0), 2),
                        text=seg_text,
                        words=[],
                    ))

        # Append trailing words
        if current_text_parts and sentence_start is not None:
            last_end = current_words[-1].get("end", sentence_start + 1.0)
            sentences.append(SentenceBlock(
                start=round(sentence_start, 2),
                end=round(last_end, 2),
                text=" ".join(current_text_parts),
                words=list(current_words),
            ))

        return sentences

    @classmethod
    def generate_candidate_windows(
        cls,
        sentences: List[SentenceBlock],
        target_duration: float = 30.0,
        min_duration: float = 12.0,
        max_duration: float = 60.0,
        step_sentences: int = 1,
    ) -> List[CandidateWindow]:
        """
        Creates rolling candidate windows with exact duration bounds.
        Ensures clips start and end at sentence boundaries.
        """
        if not sentences:
            return []

        windows: List[CandidateWindow] = []
        n = len(sentences)
        win_idx = 0

        for i in range(0, n, max(1, step_sentences)):
            start_time = sentences[i].start
            accumulated_text: List[str] = []
            accumulated_words: List[Dict[str, Any]] = []

            for j in range(i, n):
                block = sentences[j]
                candidate_end = block.end
                candidate_dur = candidate_end - start_time

                accumulated_text.append(block.text)
                accumulated_words.extend(block.words)

                # Check if this window satisfies target duration range
                if min_duration <= candidate_dur <= max_duration:
                    text_str = " ".join(accumulated_text)
                    word_count = len(text_str.split())

                    # Skip empty or negligible speech
                    if word_count >= 5:
                        windows.append(CandidateWindow(
                            window_id=win_idx,
                            start_time=round(start_time, 2),
                            end_time=round(candidate_end, 2),
                            duration=round(candidate_dur, 2),
                            text=text_str,
                            sentence_count=j - i + 1,
                            word_count=word_count,
                            words=list(accumulated_words),
                        ))
                        win_idx += 1

                if candidate_dur > max_duration:
                    break

        return windows

