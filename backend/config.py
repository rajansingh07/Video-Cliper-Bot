"""Application settings and resource limit definitions (100% deterministic, zero LLMs)."""
from pathlib import Path
from typing import List, Literal, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import psutil

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Telegram Bot ---
    TELEGRAM_BOT_TOKEN: str = Field(default="", description="Telegram Bot API Token")
    ADMIN_USER_IDS: str = Field(default="@lf081", description="Comma-separated admin IDs or @usernames")
    TELEGRAM_REQUEST_TIMEOUT: int = Field(default=300, description="Telegram HTTP upload timeout in seconds")

    # --- Server & Deployment ---
    ENVIRONMENT: str = Field(default="development")
    HOST: str = Field(default="0.0.0.0")
    PORT: int = Field(default=8000)
    WEBHOOK_URL: Optional[str] = Field(default=None)
    WEBHOOK_SECRET: Optional[str] = Field(default=None)

    # --- Worker Architecture ---
    WORKER_MODE: Literal["in_process", "standalone", "celery"] = Field(
        default="in_process",
        description="Worker execution mode"
    )
    MAX_CONCURRENT_JOBS: int = Field(default=1, ge=1, le=10)

    # --- Database & Storage ---
    DATABASE_URL: str = Field(default="sqlite+aiosqlite:///storage/clipper.db")
    STORAGE_DIR: str = Field(default="storage/temp")
    CLEANUP_INTERVAL_MINUTES: int = Field(default=30)
    FILE_RETENTION_HOURS: int = Field(default=2)

    # --- Video Limits & Guardrails ---
    MAX_VIDEO_DURATION_SECONDS: int = Field(default=3600)  # 60 minutes
    MAX_FILE_SIZE_MB: int = Field(default=1000)            # 1000 MB (1 GB)
    MAX_USER_DAILY_JOBS: int = Field(default=50)           # 50 daily jobs for normal users
    RATE_LIMIT_SECONDS: int = Field(default=10)            # 10s cooldown
    DOWNLOAD_TIMEOUT_SECONDS: int = Field(default=600)
    PROCESSING_TIMEOUT_SECONDS: int = Field(default=1200)

    # --- Admin Elevated Limits (Unlimited / 2 Hours / 2 GB) ---
    ADMIN_MAX_VIDEO_DURATION_SECONDS: int = Field(default=7200)  # 120 minutes (2 hours)
    ADMIN_MAX_FILE_SIZE_MB: int = Field(default=2000)            # 2000 MB (2 GB)
    ADMIN_MAX_DAILY_JOBS: int = Field(default=9999)              # Unlimited
    ADMIN_RATE_LIMIT_SECONDS: int = Field(default=0)             # Zero cooldown

    # --- Speech-to-Text (Transcription) ---
    WHISPER_MODEL: str = Field(default="tiny")
    WHISPER_DEVICE: Literal["cpu", "cuda", "auto"] = Field(default="cpu")
    WHISPER_COMPUTE_TYPE: Literal["int8", "float16", "float32"] = Field(default="int8")

    # --- Highlight Rules Weights (Out of 100) ---
    WEIGHT_HOOK: float = Field(default=25.0)
    WEIGHT_KEYWORD: float = Field(default=15.0)
    WEIGHT_QUESTION: float = Field(default=15.0)
    WEIGHT_SENTENCE_COMPLETENESS: float = Field(default=15.0)
    WEIGHT_SPEECH_DENSITY: float = Field(default=10.0)
    WEIGHT_AUDIO_ENERGY: float = Field(default=10.0)
    WEIGHT_STORY_CONCLUSION: float = Field(default=10.0)

    # --- FFmpeg & Encoding Presets ---
    FFMPEG_PRESET: Literal["ultrafast", "superfast", "veryfast", "faster", "fast", "medium"] = Field(default="ultrafast")
    FFMPEG_THREADS: int = Field(default=2)
    DEFAULT_MAX_RESOLUTION: int = Field(default=720)
    DEFAULT_ASPECT_RATIO: str = Field(default="9:16")
    DEFAULT_CLIP_DURATION: int = Field(default=30)
    DEFAULT_CLIP_COUNT: int = Field(default=3)
    DEFAULT_CROP_MODE: Literal["blurred_background", "center_crop"] = Field(default="blurred_background")
    SUBTITLES_ENABLED_BY_DEFAULT: bool = Field(default=True)

    @property
    def storage_path(self) -> Path:
        p = Path(self.STORAGE_DIR).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_system_memory_mb(self) -> int:
        try:
            return int(psutil.virtual_memory().total / (1024 * 1024))
        except Exception:
            return 512

    def get_available_memory_mb(self) -> int:
        try:
            return int(psutil.virtual_memory().available / (1024 * 1024))
        except Exception:
            return 256

    def is_low_resource_environment(self) -> bool:
        return self.get_system_memory_mb() <= 1024

    def is_admin(self, user_id: int | str, username: Optional[str] = None) -> bool:
        """
        Determines whether a user is an administrator based on numeric Telegram user ID or @username.
        Supports comma-separated IDs, e.g., '@lf081, 123456789, lf081'.
        """
        if not self.ADMIN_USER_IDS:
            return False

        admin_tokens = {
            t.strip().lstrip("@").lower()
            for t in self.ADMIN_USER_IDS.split(",")
            if t.strip()
        }

        # Check numeric or string user_id
        if str(user_id).strip().lstrip("@").lower() in admin_tokens:
            return True

        # Check Telegram @username
        if username and username.strip().lstrip("@").lower() in admin_tokens:
            return True

        return False

    def get_user_limits(self, user_id: int | str, username: Optional[str] = None) -> dict:
        """
        Returns active guardrail limits for the user.
        Administrators receive elevated/unlimited quotas, instant rate limits, and 2GB/2hr bounds.
        """
        if self.is_admin(user_id, username):
            return {
                "is_admin": True,
                "max_daily_jobs": self.ADMIN_MAX_DAILY_JOBS,
                "rate_limit_seconds": self.ADMIN_RATE_LIMIT_SECONDS,
                "max_video_duration_seconds": self.ADMIN_MAX_VIDEO_DURATION_SECONDS,
                "max_file_size_mb": self.ADMIN_MAX_FILE_SIZE_MB,
            }

        return {
            "is_admin": False,
            "max_daily_jobs": self.MAX_USER_DAILY_JOBS,
            "rate_limit_seconds": self.RATE_LIMIT_SECONDS,
            "max_video_duration_seconds": self.MAX_VIDEO_DURATION_SECONDS,
            "max_file_size_mb": self.MAX_FILE_SIZE_MB,
        }

settings = Settings()
