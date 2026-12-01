"""SQLAlchemy ORM models for Users, Jobs, and Clips."""
from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional
from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

class JobStatus:
    PENDING = "pending"
    DOWNLOADING = "downloading"
    EXTRACTING_AUDIO = "extracting_audio"
    TRANSCRIBING = "transcribing"
    DETECTING_HIGHLIGHTS = "detecting_highlights"
    RENDERING_CLIPS = "rendering_clips"
    DELIVERING = "delivering"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

class User(Base):
    __tablename__ = "users"

    user_id = Column(BigInteger, primary_key=True)  # Telegram user ID
    username = Column(String(255), nullable=True)
    first_name = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    last_active_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # User Preferences (defaults)
    clip_duration = Column(Integer, default=30)  # 15, 30, 45, 60, 90
    clip_count = Column(Integer, default=3)      # 3, 5, 10
    aspect_ratio = Column(String(16), default="9:16")  # 9:16, 1:1, 16:9
    resolution = Column(Integer, default=720)    # 720, 1080
    crop_mode = Column(String(32), default="blurred_background") # blurred_background, center_crop
    subtitles_enabled = Column(Boolean, default=True)
    subtitle_style = Column(String(32), default="yellow_highlight") # yellow_highlight, clean_white, bold_box

    # Quota & Rate limit tracking
    daily_job_count = Column(Integer, default=0)
    last_job_date = Column(String(10), default="")  # YYYY-MM-DD
    last_job_timestamp = Column(Float, default=0.0)

    jobs = relationship("Job", back_populates="user", cascade="all, delete-orphan")

    def to_settings_dict(self) -> Dict[str, Any]:
        return {
            "clip_duration": self.clip_duration,
            "clip_count": self.clip_count,
            "aspect_ratio": self.aspect_ratio,
            "resolution": self.resolution,
            "crop_mode": self.crop_mode,
            "subtitles_enabled": self.subtitles_enabled,
            "subtitle_style": self.subtitle_style,
        }

class Job(Base):
    __tablename__ = "jobs"

    id = Column(String(36), primary_key=True)  # UUID string
    user_id = Column(BigInteger, ForeignKey("users.user_id"), nullable=False, index=True)
    status = Column(String(32), default=JobStatus.PENDING, index=True)
    progress_percent = Column(Integer, default=0)
    current_stage = Column(String(64), default="Job queued")
    source_type = Column(String(32), default="telegram_file")  # telegram_file, url
    source_url = Column(Text, nullable=True)
    source_title = Column(String(512), nullable=True)
    duration_seconds = Column(Float, nullable=True)
    file_size_bytes = Column(BigInteger, nullable=True)
    error_message = Column(Text, nullable=True)

    # Serialized JSON fields
    settings_json = Column(Text, default="{}")
    transcript_json = Column(Text, nullable=True)
    clips_json = Column(Text, default="[]")  # List of generated clip descriptors

    telegram_chat_id = Column(BigInteger, nullable=False)
    telegram_message_id = Column(BigInteger, nullable=True)  # For editing status in place

    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))
    completed_at = Column(DateTime, nullable=True)

    user = relationship("User", back_populates="jobs")

    @property
    def settings(self) -> Dict[str, Any]:
        try:
            return json.loads(self.settings_json or "{}")
        except Exception:
            return {}

    @settings.setter
    def settings(self, val: Dict[str, Any]):
        self.settings_json = json.dumps(val or {})

    @property
    def clips(self) -> List[Dict[str, Any]]:
        try:
            return json.loads(self.clips_json or "[]")
        except Exception:
            return []

    @clips.setter
    def clips(self, val: List[Dict[str, Any]]):
        self.clips_json = json.dumps(val or [])
