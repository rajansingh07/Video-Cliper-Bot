"""Unit tests for Admin detection and elevated limit privileges (@lf081)."""
import pytest
from datetime import datetime, timezone

from backend.config import Settings
from database.models import Job, JobStatus, User
from database.repository import DatabaseManager, JobRepository


def test_admin_username_detection():
    """Verify that @lf081 is recognized as admin in various formats."""
    s = Settings(ADMIN_USER_IDS="@lf081, 123456789")

    # Username with @ and without @
    assert s.is_admin(user_id=999, username="lf081") is True
    assert s.is_admin(user_id=999, username="@lf081") is True
    assert s.is_admin(user_id=999, username="LF081") is True

    # Numeric ID match
    assert s.is_admin(user_id=123456789, username="someone_else") is True

    # Non-admin
    assert s.is_admin(user_id=555, username="regular_user") is False


def test_admin_elevated_limits():
    """Verify that admin accounts receive elevated / unlimited guardrail limits."""
    s = Settings(
        ADMIN_USER_IDS="@lf081",
        MAX_USER_DAILY_JOBS=50,
        RATE_LIMIT_SECONDS=10,
        ADMIN_MAX_DAILY_JOBS=9999,
        ADMIN_RATE_LIMIT_SECONDS=0,
        ADMIN_MAX_VIDEO_DURATION_SECONDS=7200,
        ADMIN_MAX_FILE_SIZE_MB=2000,
    )

    admin_limits = s.get_user_limits(user_id=111, username="lf081")
    assert admin_limits["is_admin"] is True
    assert admin_limits["max_daily_jobs"] == 9999
    assert admin_limits["rate_limit_seconds"] == 0
    assert admin_limits["max_video_duration_seconds"] == 7200
    assert admin_limits["max_file_size_mb"] == 2000

    regular_limits = s.get_user_limits(user_id=222, username="regular_user")
    assert regular_limits["is_admin"] is False
    assert regular_limits["max_daily_jobs"] == 50
    assert regular_limits["rate_limit_seconds"] == 10


@pytest.mark.asyncio
async def test_admin_bypasses_daily_quota_and_cooldown():
    """Admin users bypass daily limits and cooldown periods completely in repository checks."""
    db_mgr = DatabaseManager("sqlite+aiosqlite:///:memory:")
    await db_mgr.init_db()
    repo = JobRepository(db_mgr)

    admin_user_id = 888111
    # Create user with maxed out daily quota and recent submission
    async with db_mgr.session_factory() as session:
        now = datetime.now(timezone.utc)
        user = User(
            user_id=admin_user_id,
            username="lf081",
            daily_job_count=100,
            last_job_date=now.strftime("%Y-%m-%d"),
            last_job_timestamp=now.timestamp() - 1.0,  # 1 second ago
        )
        session.add(user)
        await session.commit()

    # Admin check returns True even with exhausted quota and 1s elapsed
    can_submit, reason = await repo.check_user_can_submit_job(
        user_id=admin_user_id,
        username="lf081",
        is_admin=True,
    )
    assert can_submit is True
    assert reason == ""

    # Regular user with same stats is blocked
    reg_user_id = 999222
    async with db_mgr.session_factory() as session:
        now = datetime.now(timezone.utc)
        reg_user = User(
            user_id=reg_user_id,
            username="normal_user",
            daily_job_count=100,
            last_job_date=now.strftime("%Y-%m-%d"),
            last_job_timestamp=now.timestamp() - 1.0,
        )
        session.add(reg_user)
        await session.commit()

    can_submit_reg, reason_reg = await repo.check_user_can_submit_job(
        user_id=reg_user_id,
        username="normal_user",
        max_daily_jobs=50,
        rate_limit_seconds=10,
        is_admin=False,
    )
    assert can_submit_reg is False
    assert "Daily limit" in reason_reg

    await db_mgr.close()
