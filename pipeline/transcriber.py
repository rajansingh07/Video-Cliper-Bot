"""Speech-to-text transcription with word-level timestamps and resource-aware fallbacks."""
import asyncio
import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from backend.config import settings
from backend.logger import logger

class Transcriber:
    """
    Manages speech transcription.
    Supports faster-whisper (CPU int8/tiny), OpenAI Whisper API, and deterministic fallback.
    """

    _whisper_model = None

    @classmethod
    def get_whisper_model(cls):
        """Lazy load faster-whisper model only when requested."""
        if cls._whisper_model is None:
            try:
                import av
                if hasattr(av, "open"):
                    _orig_open = av.open
                    def _safe_av_open(*args, **kwargs):
                        kwargs.pop("metadata_errors", None)
                        return _orig_open(*args, **kwargs)
                    av.open = _safe_av_open

                from faster_whisper import WhisperModel
                logger.info(
                    f"Loading faster-whisper model: {settings.WHISPER_MODEL} "
                    f"(device={settings.WHISPER_DEVICE}, compute_type={settings.WHISPER_COMPUTE_TYPE})"
                )
                cls._whisper_model = WhisperModel(
                    settings.WHISPER_MODEL,
                    device=settings.WHISPER_DEVICE,
                    compute_type=settings.WHISPER_COMPUTE_TYPE,
                )
            except ImportError:
                logger.warning("faster-whisper is not installed. Will use fallback or API.")
                cls._whisper_model = False
            except Exception as e:
                logger.error(f"Error loading faster-whisper: {e}")
                cls._whisper_model = False
        return cls._whisper_model

    @classmethod
    def release_model(cls):
        """Releases whisper model from memory to free up RAM on low-spec systems."""
        if cls._whisper_model and cls._whisper_model is not False:
            logger.info("Unloading faster-whisper model from memory...")
            del cls._whisper_model
            cls._whisper_model = None
            gc.collect()

    @classmethod
    async def transcribe(
        cls,
        audio_path: Path,
        video_duration: float,
    ) -> Dict[str, Any]:
        """
        Transcribes the given audio file and returns structured segments with word timestamps.
        Output format:
        {
            "language": "en",
            "text": "Full text...",
            "segments": [
                {
                    "id": 0,
                    "start": 0.0,
                    "end": 4.5,
                    "text": "Hello everyone welcome to...",
                    "words": [{"word": "Hello", "start": 0.0, "end": 0.5, "probability": 0.98}, ...]
                }
            ]
        }
        """
        if not audio_path.exists():
            logger.warning(f"Audio file {audio_path} does not exist. Generating fallback segments.")
            return cls._generate_fallback_transcript(video_duration)

        # 1. Try remote OpenAI Whisper API if configured
        if settings.TRANSCRIPTION_ENGINE == "openai_api" and settings.OPENAI_API_KEY:
            try:
                logger.info("Transcribing via OpenAI Whisper API...")
                return await cls._transcribe_remote_api(audio_path)
            except Exception as e:
                logger.error(f"Remote transcription API failed: {e}. Falling back...")

        # 2. Try local faster-whisper if available and resource constraints permit
        if settings.TRANSCRIPTION_ENGINE == "local":
            avail_mb = settings.get_available_memory_mb()
            # If system has < 200MB free RAM, faster-whisper might crash
            if avail_mb < 200 and settings.WHISPER_MODEL not in ["tiny", "tiny.en"]:
                logger.warning(
                    f"Critically low RAM ({avail_mb}MB free). Switching to lightweight transcript fallback."
                )
                return cls._generate_fallback_transcript(video_duration)

            try:
                model = cls.get_whisper_model()
                if model:
                    return await asyncio.to_thread(cls._transcribe_local, model, audio_path)
            except Exception as e:
                logger.error(f"Local transcription failed: {e}")

        # 3. Fallback: generate time-based segments if audio has no speech or engines unavailable
        logger.info("Using time-aligned fallback transcript structure.")
        return cls._generate_fallback_transcript(video_duration)

    @classmethod
    def _transcribe_local(cls, model, audio_path: Path) -> Dict[str, Any]:
        """Executes faster-whisper in synchronous worker thread with word timestamps."""
        segments_gen, info = model.transcribe(
            str(audio_path),
            beam_size=1,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
        )

        all_segments = []
        full_text_parts = []
        seg_id = 0

        for seg in segments_gen:
            words = []
            if seg.words:
                for w in seg.words:
                    words.append({
                        "word": w.word.strip(),
                        "start": round(w.start, 2),
                        "end": round(w.end, 2),
                        "probability": round(w.probability, 2),
                    })

            text = seg.text.strip()
            if text:
                all_segments.append({
                    "id": seg_id,
                    "start": round(seg.start, 2),
                    "end": round(seg.end, 2),
                    "text": text,
                    "words": words,
                })
                full_text_parts.append(text)
                seg_id += 1

        # Release model immediately if running in low-resource mode
        if settings.is_low_resource_environment():
            cls.release_model()

        return {
            "language": info.language,
            "text": " ".join(full_text_parts),
            "segments": all_segments,
        }

    @classmethod
    async def _transcribe_remote_api(cls, audio_path: Path) -> Dict[str, Any]:
        """Transcribes using OpenAI Whisper API endpoint with verbose JSON."""
        async with httpx.AsyncClient(timeout=120.0) as client:
            with open(audio_path, "rb") as f:
                files = {"file": (audio_path.name, f, "audio/wav")}
                data = {
                    "model": "whisper-1",
                    "response_format": "verbose_json",
                    "timestamp_granularities[]": "word",
                }
                headers = {"Authorization": f"Bearer {settings.OPENAI_API_KEY}"}

                response = await client.post(
                    settings.OPENAI_WHISPER_URL,
                    files=files,
                    data=data,
                    headers=headers,
                )
                response.raise_for_status()
                res_json = response.json()

                segments = []
                for idx, s in enumerate(res_json.get("segments", [])):
                    segments.append({
                        "id": idx,
                        "start": round(s.get("start", 0.0), 2),
                        "end": round(s.get("end", 0.0), 2),
                        "text": s.get("text", "").strip(),
                        "words": [
                            {
                                "word": w.get("word", "").strip(),
                                "start": round(w.get("start", 0.0), 2),
                                "end": round(w.get("end", 0.0), 2),
                                "probability": 1.0,
                            }
                            for w in s.get("words", [])
                        ],
                    })

                return {
                    "language": res_json.get("language", "en"),
                    "text": res_json.get("text", ""),
                    "segments": segments,
                }

    @classmethod
    def _generate_fallback_transcript(cls, duration: float) -> Dict[str, Any]:
        """
        Creates synthetic timestamp intervals when no spoken words are detected
        or when transcription is unavailable.
        """
        interval = 15.0
        segments = []
        current = 0.0
        seg_id = 0

        while current < duration:
            end_t = min(current + interval, duration)
            if end_t - current >= 3.0:
                segments.append({
                    "id": seg_id,
                    "start": round(current, 2),
                    "end": round(end_t, 2),
                    "text": f"Moment {seg_id + 1}",
                    "words": [],
                })
                seg_id += 1
            current += interval

        return {
            "language": "en",
            "text": "Video Highlights",
            "segments": segments,
        }

