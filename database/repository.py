"""Database repository handling user profiles, preferences, and job lifecycle."""
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from backend.config import settings
from backend.logger import logger
from database.models import Base, Job, JobStatus, User

class DatabaseManager:
    def __init__(self, db_url: Optional[str] = None):
        self.db_url = db_url or settings.DATABASE_URL
        # Ensure SQLite path directory exists if using sqlite
        if "sqlite" in self.db_url:
            db_path = self.db_url.split("///")[-1]
            if db_path and not db_path.startswith(":memory:"):
                p = Path(db_path).resolve()
                p.parent.mkdir(parents=True, exist_ok=True)

        self.engine = create_async_engine(
            self.db_url,
            echo=False,
            future=True,
        )
        self.session_factory = async_sessionmaker(
            self.engine,
            expire_on_commit=False,
            class_=AsyncSession,
        )

    async def init_db(self):
        """Create tables if they do not exist."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Database initialized successfully.")

    async def close(self):
        """Close engine connections."""
        await self.engine.dispose()

class JobRepository:
    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager

    async def get_or_create_user(
        self,
        user_id: int,
        username: Optional[str] = None,
        first_name: Optional[str] = None,
    ) -> User:
        async with self.db.session_factory() as session:
            stmt = select(User).where(User.user_id == user_id)
            res = await session.execute(stmt)
            user = res.scalar_one_or_none()
            now = datetime.now(timezone.utc)
            today_str = now.strftime("%Y-%m-%d")

            if not user:
                user = User(
                    user_id=user_id,
                    username=username,
                    first_name=first_name,
                    created_at=now,
                    last_active_at=now,
                    daily_job_count=0,
                    last_job_date=today_str,
                    clip_duration=settings.DEFAULT_CLIP_DURATION,
                    clip_count=settings.DEFAULT_CLIP_COUNT,
                    aspect_ratio=settings.DEFAULT_ASPECT_RATIO,
                    resolution=settings.DEFAULT_MAX_RESOLUTION,
                    crop_mode=settings.DEFAULT_CROP_MODE,
                    subtitles_enabled=settings.SUBTITLES_ENABLED_BY_DEFAULT,
                )
                session.add(user)
                await session.commit()
                await session.refresh(user)
            else:
                user.last_active_at = now
                if username:
                    user.username = username
                if first_name:
                    user.first_name = first_name
                # Reset daily quota if new day
                if user.last_job_date != today_str:
                    user.last_job_date = today_str
                    user.daily_job_count = 0
                await session.commit()
                await session.refresh(user)
            return user

    async def update_user_settings(self, user_id: int, new_settings: Dict[str, Any]) -> User:
        async with self.db.session_factory() as session:
            stmt = select(User).where(User.user_id == user_id)
            res = await session.execute(stmt)
            user = res.scalar_one_or_none()
            if not user:
                user = await self.get_or_create_user(user_id)

            allowed_keys = {
                "clip_duration",
                "clip_count",
                "aspect_ratio",
                "resolution",
                "crop_mode",
                "subtitles_enabled",
                "subtitle_style",
            }
            for k, v in new_settings.items():
                if k in allowed_keys and hasattr(user, k):
                    setattr(user, k, v)

            await session.commit()
            await session.refresh(user)
            return user

    async def check_user_can_submit_job(
        self,
        user_id: int,
        username: Optional[str] = None,
        max_daily_jobs: Optional[int] = None,
        rate_limit_seconds: Optional[int] = None,
        is_admin: Optional[bool] = None,
    ) -> tuple[bool, str]:
        """Check rate limits and daily job quotas. Admins bypass quotas, rate limits, and concurrent limits."""
        admin_flag = is_admin if is_admin is not None else settings.is_admin(user_id, username)
        if admin_flag:
            return True, ""

        eff_max_daily = max_daily_jobs if max_daily_jobs is not None else settings.MAX_USER_DAILY_JOBS
        eff_rate_limit = rate_limit_seconds if rate_limit_seconds is not None else settings.RATE_LIMIT_SECONDS

        async with self.db.session_factory() as session:
            stmt = select(User).where(User.user_id == user_id)
            res = await session.execute(stmt)
            user = res.scalar_one_or_none()
            if not user:
                return True, ""

            now = datetime.now(timezone.utc)
            today_str = now.strftime("%Y-%m-%d")
            if user.last_job_date == today_str and user.daily_job_count >= eff_max_daily:
                return False, f"Daily limit of {eff_max_daily} video jobs reached. Resets at midnight UTC."

            now_ts = now.timestamp()
            elapsed = now_ts - (user.last_job_timestamp or 0.0)
            if elapsed < eff_rate_limit:
                wait_sec = int(eff_rate_limit - elapsed)
                return False, f"Please wait {wait_sec}s before submitting another video."

            # Check if user already has an active job running
            active_stmt = select(Job).where(
                Job.user_id == user_id,
                Job.status.in_([
                    JobStatus.PENDING,
                    JobStatus.DOWNLOADING,
                    JobStatus.EXTRACTING_AUDIO,
                    JobStatus.TRANSCRIBING,
                    JobStatus.DETECTING_HIGHLIGHTS,
                    JobStatus.RENDERING_CLIPS,
                    JobStatus.DELIVERING,
                ]),
            )
            active_res = await session.execute(active_stmt)
            active_job = active_res.scalar_one_or_none()
            if active_job:
                return False, f"You already have an active job running (`{active_job.id[:8]}`). Please wait or /cancel it."

            return True, ""

    async def create_job(
        self,
        user_id: int,
        chat_id: int,
        source_type: str,
        source_url: Optional[str] = None,
        source_title: Optional[str] = None,
        settings_override: Optional[Dict[str, Any]] = None,
        message_id: Optional[int] = None,
    ) -> Job:
        async with self.db.session_factory() as session:
            user = await self.get_or_create_user(user_id)
            user_settings = user.to_settings_dict()
            if settings_override:
                user_settings.update(settings_override)

            job_id = str(uuid.uuid4())
            now = datetime.now(timezone.utc)

            job = Job(
                id=job_id,
                user_id=user_id,
                telegram_chat_id=chat_id,
                telegram_message_id=message_id,
                source_type=source_type,
                source_url=source_url,
                source_title=source_title,
                status=JobStatus.PENDING,
                progress_percent=0,
                current_stage="Job queued",
                settings_json=json.dumps(user_settings),
                created_at=now,
                updated_at=now,
            )
            session.add(job)

            # Update user quota count
            today_str = now.strftime("%Y-%m-%d")
            if user.last_job_date != today_str:
                user.last_job_date = today_str
                user.daily_job_count = 1
            else:
                user.daily_job_count += 1
            user.last_job_timestamp = now.timestamp()

            await session.commit()
            await session.refresh(job)
            return job

    async def get_job(self, job_id: str) -> Optional[Job]:
        async with self.db.session_factory() as session:
            stmt = select(Job).where(Job.id == job_id)
            res = await session.execute(stmt)
            return res.scalar_one_or_none()

    async def get_active_job_for_user(self, user_id: int) -> Optional[Job]:
        async with self.db.session_factory() as session:
            stmt = select(Job).where(
                Job.user_id == user_id,
                Job.status.in_([
                    JobStatus.PENDING,
                    JobStatus.DOWNLOADING,
                    JobStatus.EXTRACTING_AUDIO,
                    JobStatus.TRANSCRIBING,
                    JobStatus.DETECTING_HIGHLIGHTS,
                    JobStatus.RENDERING_CLIPS,
                    JobStatus.DELIVERING,
                ]),
            ).order_by(Job.created_at.desc())
            res = await session.execute(stmt)
            return res.scalar_one_or_none()

    async def update_job_progress(
        self,
        job_id: str,
        status: str,
        progress_percent: int,
        current_stage: str,
        error_message: Optional[str] = None,
    ):
        async with self.db.session_factory() as session:
            now = datetime.now(timezone.utc)
            values: Dict[str, Any] = {
                "status": status,
                "progress_percent": progress_percent,
                "current_stage": current_stage,
                "updated_at": now,
            }
            if error_message:
                values["error_message"] = error_message
            if status in [JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED]:
                values["completed_at"] = now

            stmt = update(Job).where(Job.id == job_id).values(**values)
            await session.execute(stmt)
            await session.commit()

    async def update_job_source_metadata(
        self,
        job_id: str,
        title: Optional[str],
        duration_seconds: Optional[float],
        file_size_bytes: Optional[int],
    ):
        async with self.db.session_factory() as session:
            values: Dict[str, Any] = {}
            if title is not None:
                values["source_title"] = title
            if duration_seconds is not None:
                values["duration_seconds"] = duration_seconds
            if file_size_bytes is not None:
                values["file_size_bytes"] = file_size_bytes

            if values:
                stmt = update(Job).where(Job.id == job_id).values(**values)
                await session.execute(stmt)
                await session.commit()

    async def save_job_clips(self, job_id: str, clips: List[Dict[str, Any]]):
        async with self.db.session_factory() as session:
            stmt = update(Job).where(Job.id == job_id).values(
                clips_json=json.dumps(clips),
                updated_at=datetime.now(timezone.utc),
            )
            await session.execute(stmt)
            await session.commit()

    async def cancel_job(self, job_id: str) -> bool:
        async with self.db.session_factory() as session:
            stmt = select(Job).where(Job.id == job_id)
            res = await session.execute(stmt)
            job = res.scalar_one_or_none()
            if not job:
                return False
            if job.status in [JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED]:
                return False
            job.status = JobStatus.CANCELLED
            job.current_stage = "Job cancelled by user"
            job.completed_at = datetime.now(timezone.utc)
            await session.commit()
            return True

    async def get_next_pending_job(self) -> Optional[Job]:
        async with self.db.session_factory() as session:
            stmt = select(Job).where(
                Job.status == JobStatus.PENDING
            ).order_by(Job.created_at.asc()).limit(1)
            res = await session.execute(stmt)
            return res.scalar_one_or_none()

