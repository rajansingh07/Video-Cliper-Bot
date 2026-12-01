"""Tests for database user settings, job state transitions, quotas, and cancellation."""
import pytest
from database.models import JobStatus
from database.repository import JobRepository

@pytest.mark.asyncio
async def test_user_creation_and_settings(test_repo: JobRepository):
    user = await test_repo.get_or_create_user(user_id=12345, username="testuser", first_name="Tester")
    assert user.user_id == 12345
    assert user.username == "testuser"
    assert user.clip_duration == 30

    # Update preferences
    updated = await test_repo.update_user_settings(
        user_id=12345,
        new_settings={"clip_duration": 45, "crop_mode": "center_crop", "subtitles_enabled": False},
    )
    assert updated.clip_duration == 45
    assert updated.crop_mode == "center_crop"
    assert updated.subtitles_enabled is False

@pytest.mark.asyncio
async def test_job_lifecycle_and_cancellation(test_repo: JobRepository):
    # 1. Create Job
    job = await test_repo.create_job(
        user_id=12345,
        chat_id=99999,
        source_type="url",
        source_url="https://youtube.com/watch?v=12345",
        source_title="Test Video",
    )
    assert job.id is not None
    assert job.status == JobStatus.PENDING

    # 2. Progress update
    await test_repo.update_job_progress(job.id, JobStatus.TRANSCRIBING, 45, "Transcribing speech...")
    reloaded = await test_repo.get_job(job.id)
    assert reloaded.status == JobStatus.TRANSCRIBING
    assert reloaded.progress_percent == 45

    # 3. Active job check
    active = await test_repo.get_active_job_for_user(12345)
    assert active is not None
    assert active.id == job.id

    # 4. User cannot submit duplicate concurrent job
    can_submit, reason = await test_repo.check_user_can_submit_job(12345)
    assert not can_submit
    assert "already have an active job" in reason

    # 5. Cancel Job
    cancelled = await test_repo.cancel_job(job.id)
    assert cancelled is True
    reloaded2 = await test_repo.get_job(job.id)
    assert reloaded2.status == JobStatus.CANCELLED

