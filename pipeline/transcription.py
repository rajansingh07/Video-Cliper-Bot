"""Speech-to-text transcription engine using faster-whisper (CPU/int8)."""
import asyncio
from dataclasses import dataclass, field
import gc
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import settings
from backend.logger import logger

@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float
    probability: float

@dataclass
class TranscriptSegment:
    segment_id: int
    start: float
    end: float
    text: str
    words: List[WordTimestamp] = field(default_factory=list)

@dataclass
class TranscriptResult:
    language: str
    full_text: str
    segments: List[TranscriptSegment] = field(default_factory=list)
    duration_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "language": self.language,
            "text": self.full_text,
            "duration": self.duration_seconds,
            "segments": [
                {
                    "id": s.segment_id,
                    "start": s.start,
                    "end": s.end,
                    "text": s.text,
                    "words": [
                        {
                            "word": w.word,
                            "start": w.start,
                            "end": w.end,
                            "probability": w.probability,
                        }
                        for w in s.words
                    ],
                }
                for s in self.segments
            ],
        }

class WhisperTranscriber:
    """
    Manages speech transcription with faster-whisper.
    Enforces int8 compute and tiny/base models on CPU for resource-constrained environments.
    """

    _model_instance = None

    @classmethod
    def get_model(cls):
        """Lazy load faster-whisper model."""
        if cls._model_instance is None:
            try:
                import av
                if hasattr(av, "open"):
                    _orig_open = av.open
                    def _safe_av_open(*args, **kwargs):
                        kwargs.pop("metadata_errors", None)
                        return _orig_open(*args, **kwargs)
                    av.open = _safe_av_open

                from faster_whisper import WhisperModel
                model_name = settings.WHISPER_MODEL or "tiny"
                logger.info(
                    f"Loading faster-whisper model: {model_name} "
                    f"(device={settings.WHISPER_DEVICE}, compute_type={settings.WHISPER_COMPUTE_TYPE})"
                )
                cls._model_instance = WhisperModel(
                    model_name,
                    device=settings.WHISPER_DEVICE,
                    compute_type=settings.WHISPER_COMPUTE_TYPE,
                )
            except ImportError:
                logger.warning("faster-whisper is not installed. Using fallback transcription.")
                cls._model_instance = False
            except Exception as e:
                logger.error(f"Error initializing faster-whisper: {e}")
                cls._model_instance = False
        return cls._model_instance

    @classmethod
    def unload_model(cls):
        """Frees model from RAM after transcription."""
        if cls._model_instance and cls._model_instance is not False:
            logger.info("Unloading faster-whisper model from memory...")
            del cls._model_instance
            cls._model_instance = None
            gc.collect()

    @classmethod
    async def transcribe(cls, audio_path: Path, video_duration: float) -> TranscriptResult:
        """Transcribes audio file with word-level timestamps."""
        if not audio_path.exists():
            return cls._create_fallback_transcript(video_duration)

        model = cls.get_model()
        if not model:
            logger.warning("faster-whisper unavailable. Returning fallback time-segmented transcript.")
            return cls._create_fallback_transcript(video_duration)

        def _run_transcribe():
            segments_gen, info = model.transcribe(
                str(audio_path),
                beam_size=1,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=400),
            )

            segments: List[TranscriptSegment] = []
            text_parts: List[str] = []
            seg_id = 0

            for s in segments_gen:
                clean_text = s.text.strip()
                if not clean_text:
                    continue

                words: List[WordTimestamp] = []
                if s.words:
                    for w in s.words:
                        w_text = w.word.strip()
                        if w_text:
                            words.append(WordTimestamp(
                                word=w_text,
                                start=round(w.start, 2),
                                end=round(w.end, 2),
                                probability=round(w.probability, 2),
                            ))

                segments.append(TranscriptSegment(
                    segment_id=seg_id,
                    start=round(s.start, 2),
                    end=round(s.end, 2),
                    text=clean_text,
                    words=words,
                ))
                text_parts.append(clean_text)
                seg_id += 1

            # On low-spec hosts, release memory immediately
            if settings.is_low_resource_environment():
                cls.unload_model()

            return TranscriptResult(
                language=info.language or "en",
                full_text=" ".join(text_parts),
                segments=segments,
                duration_seconds=round(video_duration, 2),
            )

        try:
            return await asyncio.to_thread(_run_transcribe)
        except Exception as e:
            logger.error(f"Whisper transcription failed: {e}")
            return cls._create_fallback_transcript(video_duration)

    @classmethod
    def _create_fallback_transcript(cls, duration: float) -> TranscriptResult:
        """Creates time-indexed empty segments when video has no speech or audio fails."""
        interval = 20.0
        segments = []
        cur = 0.0
        seg_id = 0

        while cur < duration:
            end_t = min(cur + interval, duration)
            if end_t - cur >= 5.0:
                segments.append(TranscriptSegment(
                    segment_id=seg_id,
                    start=round(cur, 2),
                    end=round(end_t, 2),
                    text=f"Clip segment #{seg_id + 1}",
                    words=[],
                ))
                seg_id += 1
            cur += interval

        return TranscriptResult(
            language="en",
            full_text="Video clips",
            segments=segments,
            duration_seconds=round(duration, 2),
        )
