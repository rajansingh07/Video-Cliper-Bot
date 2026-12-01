"""End-to-end pipeline integration test with real FFmpeg video generation."""
import asyncio
from pathlib import Path
import subprocess
import pytest
from database.models import JobStatus
from database.repository import DatabaseManager, JobRepository
from pipeline.orchestrator import PipelineOrchestrator
from storage.local_storage import storage_manager

def generate_synthetic_test_video(output_path: Path, duration_sec: int = 12) -> bool:
    """Uses ffmpeg testsrc and sine wave to create a clean, real MP4 test file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "lavfi",
        "-i", f"testsrc=duration={duration_sec}:size=640x360:rate=25",
        "-f", "lavfi",
        "-i", f"sine=frequency=1000:duration={duration_sec}",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-c:a", "aac",
        "-shortest",
        str(output_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    return proc.returncode == 0 and output_path.exists()

@pytest.mark.asyncio
async def test_full_pipeline_run():
    # 1. Setup in-memory DB and repo
    db_mgr = DatabaseManager("sqlite+aiosqlite:///:memory:")
    await db_mgr.init_db()
    repo = JobRepository(db_mgr)

    # 2. Create job
    job = await repo.create_job(
        user_id=777,
        chat_id=888,
        source_type="telegram_file",
        source_title="Synthetic Test Video",
        settings_override={
            "clip_duration": 5,
            "clip_count": 1,
            "aspect_ratio": "9:16",
            "crop_mode": "blurred_background",
            "subtitles_enabled": False, # disable whisper transcription requirement for fast test
        },
    )

    # 3. Create synthetic test video file in job directory
    job_dir = storage_manager.get_job_dir(job.id)
    source_mp4 = job_dir / "source.mp4"
    created = generate_synthetic_test_video(source_mp4, duration_sec=10)
    assert created, "FFmpeg failed to generate synthetic test video"

    progress_events = []
    delivered_clips = []

    async def on_progress(pct: int, stage: str):
        progress_events.append((pct, stage))

    async def on_clip(clip_data):
        delivered_clips.append(clip_data)

    orchestrator = PipelineOrchestrator(repo)
    clips = await orchestrator.run_pipeline(
        job_id=job.id,
        on_progress=on_progress,
        on_clip_ready=on_clip,
    )

    # 4. Verify results
    assert len(clips) >= 1
    clip = clips[0]
    clip_file = Path(clip["file_path"])
    assert clip_file.exists()
    assert clip_file.stat().st_size > 1000

    thumb_file = Path(clip["thumbnail_path"])
    assert thumb_file.exists()

    # Verify job status in database is completed
    reloaded_job = await repo.get_job(job.id)
    assert reloaded_job.status == JobStatus.COMPLETED
    assert reloaded_job.progress_percent == 100

    # Cleanup test job
    storage_manager.cleanup_job(job.id)
    await db_mgr.close()

