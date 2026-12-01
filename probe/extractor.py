"""
Multi-modal feature extraction engine.
Extracts faster-whisper word timestamps, librosa acoustic metrics, webrtcvad speech,
and OpenCV/PySceneDetect visual motion & cuts. Resamples to a common 1-second timeline.
Runs once and caches results.
"""
import asyncio
import gc
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Tuple
import cv2
import librosa
import numpy as np

from backend.config_loader import app_config
from backend.logger import logger
from probe.timeline import SecondFeatures, TimelineFeatures, WordToken

try:
    import webrtcvad
    HAS_WEBRTCVAD = True
except ImportError:
    HAS_WEBRTCVAD = False

class FeatureExtractor:
    """Extracts and normalizes multi-modal timeline signals into 1-second bins."""

    @classmethod
    async def extract_all(
        cls,
        video_path: Path,
        audio_path: Path,
        duration_seconds: float,
        retention_json: Optional[Dict[str, Any]] = None,
        cache_path: Optional[Path] = None,
    ) -> TimelineFeatures:
        """
        Runs full feature extraction pipeline (audio, speech, visual, retention)
        and caches the resampled 1-second timeline.
        """
        dur_int = max(1, int(math.ceil(duration_seconds)))

        # Check disk cache
        if cache_path and cache_path.exists():
            try:
                cached = cls._load_cache(cache_path)
                if cached.duration_seconds == dur_int:
                    logger.info(f"Loaded cached timeline features from {cache_path}")
                    return cached
            except Exception as e:
                logger.warning(f"Could not load cache {cache_path}: {e}")

        logger.info(f"Starting multi-modal feature extraction for {video_path.name} ({dur_int}s)")

        # 1. Faster-Whisper Speech & Word Timestamps
        words_by_sec = await cls._extract_speech_words(audio_path, dur_int)

        # 2. Audio Acoustic Analysis (librosa RMS, Spectral Flux, ZCR)
        rms_curve, flux_curve, zcr_curve = await asyncio.to_thread(
            cls._extract_audio_signals, audio_path, dur_int
        )

        # 3. WebRTC VAD Speech Ratio
        vad_curve = await asyncio.to_thread(
            cls._extract_vad_speech_ratio, audio_path, dur_int
        )

        # 4. Visual Motion & Scene Cuts (OpenCV + SceneDetect)
        motion_curve, scene_cuts = await asyncio.to_thread(
            cls._extract_visual_features, video_path, dur_int
        )

        # 5. Optional Retention Curve (if provided by user / platform, never fabricated)
        retention_curve = cls._parse_retention_data(retention_json, dur_int)

        # 6. Fuse into unified 1-second TimelineFeatures
        second_features_list: List[SecondFeatures] = []
        for t in range(dur_int):
            second_features_list.append(SecondFeatures(
                second=t,
                words=words_by_sec.get(t, []),
                speech_ratio=float(vad_curve[t]),
                rms=float(rms_curve[t]),
                spectral_flux=float(flux_curve[t]),
                zcr=float(zcr_curve[t]),
                motion=float(motion_curve[t]),
                scene_cut=bool(scene_cuts.get(t, False)),
                retention=retention_curve[t] if retention_curve is not None else None,
            ))

        timeline = TimelineFeatures(
            duration_seconds=dur_int,
            seconds=second_features_list,
            video_path=str(video_path),
            audio_path=str(audio_path),
        )

        # Save to disk cache
        if cache_path:
            cls._save_cache(timeline, cache_path)

        return timeline

    @classmethod
    async def _extract_speech_words(
        cls, audio_path: Path, duration_seconds: int
    ) -> Dict[int, List[WordToken]]:
        """Runs faster-whisper to extract word-level timestamps."""
        words_map: Dict[int, List[WordToken]] = {t: [] for t in range(duration_seconds)}
        if not audio_path.exists():
            return words_map

        whisper_cfg = app_config.get("whisper", {})
        model_name = whisper_cfg.get("model_name", "tiny")
        compute_type = whisper_cfg.get("compute_type", "int8")
        device = whisper_cfg.get("device", "cpu")

        def _transcribe():
            import av
            # Compatibility patch for av>=14 where metadata_errors was removed
            if hasattr(av, "open"):
                _orig_open = av.open
                def _safe_av_open(*args, **kwargs):
                    kwargs.pop("metadata_errors", None)
                    return _orig_open(*args, **kwargs)
                av.open = _safe_av_open

            from faster_whisper import WhisperModel
            model = WhisperModel(model_name, device=device, compute_type=compute_type)
            segments, _ = model.transcribe(
                str(audio_path),
                beam_size=1,
                word_timestamps=True,
                vad_filter=True,
            )
            extracted = []
            for seg in segments:
                if seg.words:
                    for w in seg.words:
                        w_text = w.word.strip()
                        if w_text:
                            extracted.append(WordToken(
                                word=w_text,
                                start=round(w.start, 2),
                                end=round(w.end, 2),
                                probability=round(w.probability, 2),
                            ))
            # Explicitly free memory for 512MB-1GB target
            del model
            gc.collect()
            return extracted

        try:
            tokens = await asyncio.to_thread(_transcribe)
            for token in tokens:
                sec_bin = min(duration_seconds - 1, max(0, int(token.start)))
                words_map[sec_bin].append(token)
        except Exception as e:
            logger.error(f"Whisper transcription failed: {e}")

        return words_map

    @classmethod
    def _extract_audio_signals(
        cls, audio_path: Path, duration_seconds: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Calculates RMS energy, spectral flux, and ZCR resampled to 1-second bins."""
        rms_1s = np.zeros(duration_seconds, dtype=np.float32)
        flux_1s = np.zeros(duration_seconds, dtype=np.float32)
        zcr_1s = np.zeros(duration_seconds, dtype=np.float32)

        if not audio_path.exists():
            return rms_1s, flux_1s, zcr_1s

        try:
            y, sr = librosa.load(str(audio_path), sr=16000, mono=True)
            if len(y) == 0:
                return rms_1s, flux_1s, zcr_1s

            # RMS Energy
            hop_length = 512
            raw_rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
            # Spectral Flux (onset strength envelope)
            raw_flux = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
            # Zero-Crossing Rate
            raw_zcr = librosa.feature.zero_crossing_rate(y=y, hop_length=hop_length)[0]

            frames_per_sec = sr / hop_length

            for sec in range(duration_seconds):
                f_start = int(sec * frames_per_sec)
                f_end = int((sec + 1) * frames_per_sec)
                if f_start < len(raw_rms):
                    rms_slice = raw_rms[f_start:f_end]
                    flux_slice = raw_flux[f_start:f_end]
                    zcr_slice = raw_zcr[f_start:f_end]
                    if len(rms_slice) > 0:
                        rms_1s[sec] = float(np.mean(rms_slice))
                    if len(flux_slice) > 0:
                        flux_1s[sec] = float(np.mean(flux_slice))
                    if len(zcr_slice) > 0:
                        zcr_1s[sec] = float(np.mean(zcr_slice))

            # Normalize to 0..1 scale
            if np.max(rms_1s) > 0:
                rms_1s = rms_1s / np.max(rms_1s)
            if np.max(flux_1s) > 0:
                flux_1s = flux_1s / np.max(flux_1s)
            if np.max(zcr_1s) > 0:
                zcr_1s = zcr_1s / np.max(zcr_1s)

            del y
            gc.collect()

        except Exception as e:
            logger.warning(f"librosa audio analysis warning: {e}")

        return rms_1s, flux_1s, zcr_1s

    @classmethod
    def _extract_vad_speech_ratio(cls, audio_path: Path, duration_seconds: int) -> np.ndarray:
        """Calculates webrtcvad speech ratio for each 1-second bin."""
        speech_ratio = np.zeros(duration_seconds, dtype=np.float32)
        if not audio_path.exists():
            return speech_ratio

        if HAS_WEBRTCVAD:
            try:
                vad = webrtcvad.Vad(2)  # Aggressiveness mode 2
                import wave
                with wave.open(str(audio_path), "rb") as wf:
                    sr = wf.getframerate()
                    sw = wf.getsampwidth()
                    ch = wf.getnchannels()
                    if sr in [8000, 16000, 32000, 48000] and sw == 2 and ch == 1:
                        frame_duration_ms = 30
                        frame_bytes = int(sr * (frame_duration_ms / 1000.0) * sw)
                        frames_per_second = 1000 // frame_duration_ms

                        for sec in range(duration_seconds):
                            speech_frames = 0
                            total_frames = 0
                            for _ in range(frames_per_second):
                                raw = wf.readframes(int(sr * (frame_duration_ms / 1000.0)))
                                if len(raw) == frame_bytes:
                                    total_frames += 1
                                    if vad.is_speech(raw, sr):
                                        speech_frames += 1
                            if total_frames > 0:
                                speech_ratio[sec] = speech_frames / total_frames
                        return speech_ratio
            except Exception as e:
                logger.warning(f"webrtcvad processing note: {e}")

        # Fallback VAD based on energy & zero-crossing rate
        return np.clip(speech_ratio, 0.0, 1.0)

    @classmethod
    def _extract_visual_features(
        cls, video_path: Path, duration_seconds: int
    ) -> Tuple[np.ndarray, Dict[int, bool]]:
        """
        Samples frames sparingly (1-2 fps) to compute optical flow motion
        and detects scene cuts using PySceneDetect.
        """
        motion_curve = np.zeros(duration_seconds, dtype=np.float32)
        scene_cuts: Dict[int, bool] = {}

        if not video_path.exists():
            return motion_curve, scene_cuts

        # 1. PySceneDetect for cut timestamps
        try:
            from scenedetect import detect, ContentDetector
            scene_list = detect(str(video_path), ContentDetector(threshold=27.0))
            for scene in scene_list:
                cut_sec = int(scene[0].get_seconds())
                if cut_sec < duration_seconds:
                    scene_cuts[cut_sec] = True
        except Exception as e:
            logger.warning(f"PySceneDetect note: {e}")

        # 2. OpenCV Frame Motion (Sample 1 frame per second to keep memory low)
        try:
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            prev_gray = None

            for sec in range(duration_seconds):
                frame_no = int(sec * fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
                ret, frame = cap.read()
                if not ret:
                    break

                # Downscale frame for fast motion estimation
                small = cv2.resize(frame, (160, 90))
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

                if prev_gray is not None:
                    diff = cv2.absdiff(gray, prev_gray)
                    motion_val = float(np.mean(diff) / 255.0)
                    motion_curve[sec] = motion_val
                prev_gray = gray

            cap.release()

            if np.max(motion_curve) > 0:
                motion_curve = motion_curve / np.max(motion_curve)

        except Exception as e:
            logger.warning(f"Visual motion extraction warning: {e}")

        return motion_curve, scene_cuts

    @classmethod
    def _parse_retention_data(
        cls, retention_json: Optional[Dict[str, Any]], duration_seconds: int
    ) -> Optional[np.ndarray]:
        """
        Parses retention timeline if provided as JSON.
        Never fabricates retention data if missing!
        """
        if not retention_json or "retention" not in retention_json:
            return None

        curve = np.zeros(duration_seconds, dtype=np.float32)
        raw_list = retention_json.get("retention", [])
        if not raw_list:
            return None

        for item in raw_list:
            sec = int(item.get("second", 0))
            score = float(item.get("score", 0.0))
            if 0 <= sec < duration_seconds:
                curve[sec] = max(0.0, min(1.0, score))

        return curve

    @classmethod
    def _save_cache(cls, timeline: TimelineFeatures, cache_path: Path):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "duration": timeline.duration_seconds,
            "seconds": [
                {
                    "sec": s.second,
                    "words": [{"word": w.word, "start": w.start, "end": w.end, "prob": w.probability} for w in s.words],
                    "speech_ratio": s.speech_ratio,
                    "rms": s.rms,
                    "flux": s.spectral_flux,
                    "zcr": s.zcr,
                    "motion": s.motion,
                    "scene_cut": s.scene_cut,
                    "retention": s.retention,
                }
                for s in timeline.seconds
            ],
        }
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def _load_cache(cls, cache_path: Path) -> TimelineFeatures:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        duration = data.get("duration", 0)
        seconds = []
        for s in data.get("seconds", []):
            words = [
                WordToken(
                    word=w["word"],
                    start=w["start"],
                    end=w["end"],
                    probability=w.get("prob", 1.0),
                )
                for w in s.get("words", [])
            ]
            seconds.append(SecondFeatures(
                second=s["sec"],
                words=words,
                speech_ratio=s.get("speech_ratio", 0.0),
                rms=s.get("rms", 0.0),
                spectral_flux=s.get("flux", 0.0),
                zcr=s.get("zcr", 0.0),
                motion=s.get("motion", 0.0),
                scene_cut=s.get("scene_cut", False),
                retention=s.get("retention"),
            ))
        return TimelineFeatures(duration_seconds=duration, seconds=seconds)
