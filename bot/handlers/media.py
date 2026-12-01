"""Media upload and video URL submission handlers."""
from pathlib import Path
import re
from typing import Optional
from aiogram import Bot, F, Router
from aiogram.types import Document, Message, Video

from backend.config import settings
from backend.logger import logger
from bot.keyboards.inline import get_job_cancel_keyboard
from bot.messages import format_job_status
from database.models import User
from database.repository import JobRepository
from pipeline.validator import SecurityValidator
from storage.local_storage import storage_manager
from workers.base_worker import BaseWorker

router = Router(name="media")

URL_REGEX = re.compile(r"https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+[^\s]*", re.IGNORECASE)

@router.message(F.video)
async def handle_video_message(
    message: Message,
    repo: JobRepository,
    bot: Bot,
    worker: BaseWorker,
):
    """Handles direct Telegram video upload."""
    video = message.video
    await _process_media_upload(
        message=message,
        file_id=video.file_id,
        file_name=video.file_name or "video.mp4",
        file_size=video.file_size,
        duration=video.duration,
        repo=repo,
        bot=bot,
        worker=worker,
    )

@router.message(F.document)
async def handle_document_message(
    message: Message,
    repo: JobRepository,
    bot: Bot,
    worker: BaseWorker,
):
    """Handles video file uploaded as Telegram document."""
    doc = message.document
    mime = (doc.mime_type or "").lower()
    name = (doc.file_name or "").lower()

    # Check if this document is an optional retention timeline JSON
    if name.endswith(".json") or mime == "application/json":
        active_job = await repo.get_active_job_for_user(message.from_user.id)
        if active_job:
            try:
                job_dir = storage_manager.get_job_dir(active_job.id)
                retention_path = job_dir / "retention.json"
                file_obj = await bot.get_file(doc.file_id)
                await bot.download_file(file_obj.file_path, destination=retention_path)
                await message.reply("📊 <b>Retention timeline attached to active job!</b>", parse_mode="HTML")
                return
            except Exception as e:
                logger.warning(f"Could not save retention JSON: {e}")

    if not mime.startswith("video/") and not any(name.endswith(ext) for ext in [".mp4", ".mov", ".mkv", ".webm"]):
        return  # Ignore non-video documents

    await _process_media_upload(
        message=message,
        file_id=doc.file_id,
        file_name=doc.file_name or "video.mp4",
        file_size=doc.file_size,
        duration=0,
        repo=repo,
        bot=bot,
        worker=worker,
    )

async def _process_media_upload(
    message: Message,
    file_id: str,
    file_name: str,
    file_size: Optional[int],
    duration: Optional[int],
    repo: JobRepository,
    bot: Bot,
    worker: BaseWorker,
):
    user_id = message.from_user.id
    username = message.from_user.username
    user_limits = settings.get_user_limits(user_id, username)

    # Check quotas and rate limits (automatically lifted for admins like @lf081)
    can_submit, reason = await repo.check_user_can_submit_job(
        user_id=user_id,
        username=username,
        max_daily_jobs=user_limits["max_daily_jobs"],
        rate_limit_seconds=user_limits["rate_limit_seconds"],
        is_admin=user_limits["is_admin"],
    )
    if not can_submit:
        await message.reply(f"⚠️ {reason}")
        return

    # Check file size limit (increased to 2,000 MB for admins)
    max_size_mb = user_limits["max_file_size_mb"]
    if file_size and (file_size / (1024 * 1024)) > max_size_mb:
        await message.reply(
            f"❌ File size ({file_size / (1024*1024):.1f} MB) exceeds maximum allowed {max_size_mb} MB."
        )
        return

    status_msg = await message.reply("⏳ <i>Initializing video job...</i>", parse_mode="HTML")

    # Create job in database
    job = await repo.create_job(
        user_id=user_id,
        chat_id=message.chat.id,
        source_type="telegram_file",
        source_title=file_name,
        message_id=status_msg.message_id,
    )

    # Update status card
    await status_msg.edit_text(
        format_job_status(job.id, "downloading", 5, "Downloading video from Telegram...", file_name),
        parse_mode="HTML",
        reply_markup=get_job_cancel_keyboard(job.id),
    )

    # Download from Telegram in background
    try:
        job_dir = storage_manager.get_job_dir(job.id)
        source_target = job_dir / "source.mp4"

        file_obj = await bot.get_file(file_id)
        await bot.download_file(file_obj.file_path, destination=source_target)

        # Enqueue job to worker
        await worker.submit_job(job.id)

    except Exception as e:
        logger.error(f"Failed to receive Telegram video file: {e}")
        await repo.update_job_progress(job.id, "failed", 0, f"Download failed: {e}", str(e))
        await status_msg.edit_text(f"❌ Failed to download file from Telegram: {e}")

@router.message(F.text)
async def handle_url_message(
    message: Message,
    repo: JobRepository,
    worker: BaseWorker,
):
    """Detects video URLs in text messages."""
    text = message.text.strip()
    match = URL_REGEX.search(text)
    if not match:
        return

    url = match.group(0)

    # Security & SSRF check
    is_safe, error_msg = SecurityValidator.validate_url(url)
    if not is_safe:
        await message.reply(f"⚠️ {error_msg}")
        return

    # Quota check (automatically lifted for admins)
    user_id = message.from_user.id
    username = message.from_user.username
    user_limits = settings.get_user_limits(user_id, username)

    can_submit, reason = await repo.check_user_can_submit_job(
        user_id=user_id,
        username=username,
        max_daily_jobs=user_limits["max_daily_jobs"],
        rate_limit_seconds=user_limits["rate_limit_seconds"],
        is_admin=user_limits["is_admin"],
    )
    if not can_submit:
        await message.reply(f"⚠️ {reason}")
        return

    status_msg = await message.reply("⏳ <i>Validating link and queuing job...</i>", parse_mode="HTML")

    job = await repo.create_job(
        user_id=message.from_user.id,
        chat_id=message.chat.id,
        source_type="url",
        source_url=url,
        source_title="Online Video",
        message_id=status_msg.message_id,
    )

    await status_msg.edit_text(
        format_job_status(job.id, "pending", 0, "Job queued in processing worker...", "Online Video"),
        parse_mode="HTML",
        reply_markup=get_job_cancel_keyboard(job.id),
    )

    await worker.submit_job(job.id)

