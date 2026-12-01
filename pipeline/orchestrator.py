"""
End-to-End Multi-Modal Video Clipper Pipeline Orchestrator.
Connects Feature Extraction, Probe, Router, Ensemble Fusion, Boundary Snapping,
NMS, MMR Diversity, LLM Reranking (ID-only), FFmpeg 9:16 Rendering, and Feedback Logging.
"""
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional

from algos.registry import algorithm_registry
from backend.config_loader import app_config
from backend.logger import logger
from backend.memory import log_memory_usage
from candidates.extractor import CandidateExtractor
from candidates.models import CandidateClip
from database.models import JobStatus
from database.repository import JobRepository
from ensemble.fusion import MultiModalFusion
from feedback.db import feedback_db
from llm.reranker import LLMReranker
from pipeline.audio import AudioAnalyzer
from pipeline.downloader import Downloader
from pipeline.validator import MediaValidator
from probe.extractor import FeatureExtractor
from probe.sampler import ProbeSampler
from probe.timeline import TimelineFeatures
from render.video_renderer import ClipRenderer
from storage.local_storage import storage_manager

ProgressCallback = Callable[[int, str], Coroutine[Any, Any, None]]
ClipReadyCallback = Callable[[Dict[str, Any]], Coroutine[Any, Any, None]]

class MultiModalPipelineOrchestrator:
    """Orchestrates multi-modal extraction, probing, dynamic routing, fusion, rerank, and rendering."""

    def __init__(self, repo: JobRepository):
        self.repo = repo
        from router.router import VideoRouter
        self.router = VideoRouter()
        self.reranker = LLMReranker()
        self.fusion = MultiModalFusion()

    async def run_pipeline(
        self,
        job_id: str,
        retention_json: Optional[Dict[str, Any]] = None,
        override_algorithm: Optional[str] = None,
        on_progress: Optional[ProgressCallback] = None,
        on_clip_ready: Optional[ClipReadyCallback] = None,
    ) -> List[Dict[str, Any]]:
        job = await self.repo.get_job(job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found in database.")

        job_settings = job.settings or {}
        aspect_ratio = job_settings.get("aspect_ratio", "9:16")
        crop_mode = job_settings.get("crop_mode", "blurred_background")
        resolution = int(job_settings.get("resolution", 720))
        subtitles_enabled = bool(job_settings.get("subtitles_enabled", True))
        subtitle_style = job_settings.get("subtitle_style", "yellow_highlight")

        job_dir = storage_manager.get_job_dir(job_id)

        async def _update_progress(pct: int, stage_text: str, status: str = JobStatus.RENDERING_CLIPS):
            await self.repo.update_job_progress(job_id, status, pct, stage_text)
            if on_progress:
                try:
                    await on_progress(pct, stage_text)
                except Exception as e:
                    logger.warning(f"Error calling progress callback for job {job_id}: {e}")

        try:
            # ----------------------------------------------------
            # 1. Download or locate source video
            # ----------------------------------------------------
            source_file = job_dir / "source.mp4"
            if not source_file.exists():
                if job.source_type == "url" and job.source_url:
                    await _update_progress(8, "Downloading video from URL...", JobStatus.DOWNLOADING)
                    dl_info = await Downloader.download_from_url(job.source_url, job_id)
                    source_file = dl_info["file_path"]
                    await self.repo.update_job_source_metadata(
                        job_id,
                        title=dl_info.get("title"),
                        duration_seconds=dl_info.get("duration"),
                        file_size_bytes=dl_info.get("size_bytes"),
                    )
                else:
                    raise FileNotFoundError(f"Source video file not found in {job_dir}")
            else:
                is_valid, err_msg, meta = MediaValidator.validate_video_file(source_file)
                if not is_valid:
                    raise ValueError(f"Uploaded video invalid: {err_msg}")
                await self.repo.update_job_source_metadata(
                    job_id,
                    title=job.source_title or "Uploaded Video",
                    duration_seconds=meta.get("duration"),
                    file_size_bytes=meta.get("size_bytes"),
                )

            meta = MediaValidator.inspect_video(source_file)
            video_duration = meta.get("duration", 0.0)

            # ----------------------------------------------------
            # 2. Extract 16kHz mono audio
            # ----------------------------------------------------
            await _update_progress(18, "Extracting audio with FFmpeg...", JobStatus.EXTRACTING_AUDIO)
            audio_path = storage_manager.get_audio_file_path(job_id)
            await AudioAnalyzer.extract_audio_wav(source_file, audio_path)

            # ----------------------------------------------------
            # 3. Feature Extraction (faster-whisper, librosa, webrtcvad, opencv, scenedetect)
            # ----------------------------------------------------
            if not retention_json and (job_dir / "retention.json").exists():
                try:
                    with open(job_dir / "retention.json", "r", encoding="utf-8") as rf:
                        retention_json = json.load(rf)
                        logger.info(f"Loaded retention timeline from {job_dir / 'retention.json'}")
                except Exception as e:
                    logger.warning(f"Error loading retention JSON: {e}")

            log_memory_usage("Stage 3: Before Feature Extraction")
            await _update_progress(35, "Extracting multi-modal features onto 1-second timeline...", JobStatus.TRANSCRIBING)
            features_cache = job_dir / "features.json"
            timeline = await FeatureExtractor.extract_all(
                video_path=source_file,
                audio_path=audio_path,
                duration_seconds=video_duration,
                retention_json=retention_json,
                cache_path=features_cache,
            )
            log_memory_usage("Stage 3: After Feature Extraction (Whisper freed)")

            # ----------------------------------------------------
            # 4. Probe sampling (10%, 35%, 60%, 85%)
            # ----------------------------------------------------
            await _update_progress(50, "Sampling 4-chunk probe & profiling content...", JobStatus.DETECTING_HIGHLIGHTS)
            probe_summary = ProbeSampler.compute_probe(timeline)

            # ----------------------------------------------------
            # 5. Algorithm Router (or manual override)
            # ----------------------------------------------------
            if override_algorithm:
                chosen_algos = [override_algorithm]
                primary_algo = override_algorithm
                routing_reason = f"Manually overridden by user to '{override_algorithm}'"
                logger.info(f"Using manual algorithm override: {override_algorithm}")
            else:
                decision = self.router.route(timeline, probe_summary)
                chosen_algos = decision.selected_algos
                primary_algo = decision.primary_algo
                routing_reason = decision.routing_reason

            await _update_progress(60, f"Router selected: {primary_algo.replace('_', ' ').title()}...", JobStatus.DETECTING_HIGHLIGHTS)

            # ----------------------------------------------------
            # 6. Candidate Extraction & Fusion
            # ----------------------------------------------------
            log_memory_usage("Stage 6: Before Candidate Extraction & SLM Reranking")
            all_candidates: List[CandidateClip] = []
            for algo_name in chosen_algos:
                algo_instance = algorithm_registry.get(algo_name) or algorithm_registry.get("ensemble")
                if algo_name == "ensemble":
                    fused_curve, per_det = self.fusion.fuse(timeline)
                else:
                    fused_curve, _ = algo_instance.score_timeline(timeline)

                cands = CandidateExtractor.extract_candidates(
                    fused_curve=fused_curve,
                    timeline=timeline,
                    min_duration=algo_instance.min_duration,
                    max_duration=algo_instance.max_duration,
                    target_duration=algo_instance.target_duration,
                    algorithm_name=algo_name,
                )
                all_candidates.extend(cands)

            # If multiple algorithms were run (top-2 gap < 0.12), merge and apply NMS across combined candidates
            if len(chosen_algos) > 1:
                all_candidates = CandidateExtractor._apply_nms(all_candidates, iou_threshold=0.30)

            # Validate output quality (>= 3 clips and score spread > 0.10)
            candidate_scores = [c.signal_score for c in all_candidates]
            is_valid = self.router.validate_output(candidate_scores)
            if not is_valid and primary_algo != "ensemble":
                logger.warning(f"Candidate output failed validation for '{primary_algo}'. Falling back to ensemble.")
                fused_curve, _ = self.fusion.fuse(timeline)
                ens_algo = algorithm_registry.get("ensemble")
                all_candidates = CandidateExtractor.extract_candidates(
                    fused_curve=fused_curve,
                    timeline=timeline,
                    min_duration=ens_algo.min_duration,
                    max_duration=ens_algo.max_duration,
                    target_duration=ens_algo.target_duration,
                    algorithm_name="ensemble",
                )
                primary_algo = "ensemble (fallback)"

            # ----------------------------------------------------
            # 7. LLM Reranking (ID-only, word trims to timestamps)
            # ----------------------------------------------------
            await _update_progress(72, "Reranking candidates with LLM & optimizing trims...", JobStatus.DETECTING_HIGHLIGHTS)
            reranked_candidates = await self.reranker.rerank_candidates(
                candidates=all_candidates,
                video_path=source_file,
                speech_ratio=probe_summary.speech_ratio,
            )

            # Top clips to render (user-requested clip_count, up to 5)
            clip_count = int(job_settings.get("clip_count", 3))
            target_clips = reranked_candidates[:clip_count] if reranked_candidates else all_candidates[:clip_count]

            # ----------------------------------------------------
            # 8. Render clips sequentially with 9:16 layout & subtitles
            # ----------------------------------------------------
            log_memory_usage("Stage 8: Before FFmpeg Video Rendering")
            clips_dir = storage_manager.get_clips_dir(job_id)
            generated_clips = []
            total_clips = len(target_clips)

            for idx, cand in enumerate(target_clips, start=1):
                pct = 78 + int((idx - 1) * (20 / total_clips))
                await _update_progress(
                    pct,
                    f"Rendering clip {idx}/{total_clips} (9:16 vertical)...",
                    JobStatus.RENDERING_CLIPS,
                )

                output_clip_path = clips_dir / f"clip_{idx}.mp4"
                ok, thumb_path = await ClipRenderer.render(
                    source_video=source_file,
                    candidate=cand,
                    output_path=output_clip_path,
                    aspect_ratio=aspect_ratio,
                    crop_mode=crop_mode,
                    resolution=resolution,
                    subtitles_enabled=subtitles_enabled,
                    subtitle_style=subtitle_style,
                )

                if not ok or not output_clip_path.exists():
                    logger.error(f"Failed to render clip #{idx}")
                    continue

                clip_dict = {
                    "clip_index": idx,
                    "clip_id": cand.candidate_id,
                    "title": cand.title or f"Clip #{idx}",
                    "text": cand.text,
                    "start_time": cand.start_time,
                    "end_time": cand.end_time,
                    "duration": cand.duration,
                    "signal_score": cand.signal_score,
                    "llm_score": cand.llm_score,
                    "final_score": cand.final_score or cand.signal_score,
                    "detected_mode": primary_algo,
                    "algorithm_source": cand.algorithm_source,
                    "routing_reason": routing_reason,
                    "reason": cand.reason or "Multi-modal highlight peak",
                    "file_path": str(output_clip_path),
                    "thumbnail_path": str(thumb_path) if thumb_path and thumb_path.exists() else None,
                    "file_size_bytes": output_clip_path.stat().st_size,
                }
                generated_clips.append(clip_dict)

                # Log delivery event in SQLite feedback table
                feedback_db.log_clip_delivery(
                    video_id=job_id,
                    clip_id=cand.candidate_id,
                    algorithm=cand.algorithm_source,
                    start_time=cand.start_time,
                    end_time=cand.end_time,
                    duration=cand.duration,
                    signal_score=cand.signal_score,
                    final_score=cand.final_score or cand.signal_score,
                    per_detector_scores=cand.per_detector_scores,
                    llm_score=cand.llm_score,
                    router_decision=primary_algo,
                )

                # Real-time delivery hook
                if on_clip_ready:
                    try:
                        await on_clip_ready(clip_dict)
                    except Exception as e:
                        logger.error(f"Error in on_clip_ready delivery callback: {e}")

            if not generated_clips:
                raise RuntimeError("Failed to render any video clips.")

            # Save in database and mark completed
            await self.repo.save_job_clips(job_id, generated_clips)
            await _update_progress(100, f"Completed! Delivered {len(generated_clips)} clips.", JobStatus.COMPLETED)
            log_memory_usage("Stage 8: After Video Rendering Completed")

            # Cleanup temporary source audio
            try:
                if audio_path.exists():
                    audio_path.unlink()
                if source_file.exists():
                    source_file.unlink()
            except Exception as e:
                logger.warning(f"Cleanup warning for job {job_id}: {e}")

            return generated_clips

        except Exception as e:
            logger.error(f"Pipeline error for job {job_id}: {e}", exc_info=True)
            await self.repo.update_job_progress(
                job_id,
                JobStatus.FAILED,
                0,
                f"Processing error: {str(e)}",
                error_message=str(e),
            )
            raise


# Alias for backward compatibility
PipelineOrchestrator = MultiModalPipelineOrchestrator

