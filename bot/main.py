"""Main Telegram bot service integrating handlers, background worker, and delivery logic."""
import asyncio
from pathlib import Path
from typing import Any, Dict, Optional
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.enums import ParseMode
from aiogram.types import BotCommand, FSInputFile

from backend.config import settings
from backend.logger import logger
from bot.handlers.commands import router as commands_router
from bot.handlers.media import router as media_router
from bot.handlers.settings import router as settings_router
from bot.keyboards.inline import get_clip_feedback_keyboard
from bot.messages import format_clip_caption, format_job_status
from bot.middlewares.auth import AuthMiddleware
from bot.middlewares.rate_limit import RateLimitMiddleware
from database.repository import DatabaseManager, JobRepository
from storage.cleaner import StorageCleaner
from storage.local_storage import storage_manager
from workers.async_worker import AsyncJobWorker

class ClipperBotService:
    """Manages bot lifecycle, progress dispatching, and clip delivery."""

    def __init__(self, token: Optional[str] = None):
        self.token = token or settings.TELEGRAM_BOT_TOKEN
        session = AiohttpSession(timeout=float(settings.TELEGRAM_REQUEST_TIMEOUT))
        self.bot = Bot(
            token=self.token,
            session=session,
            default=DefaultBotProperties(parse_mode=ParseMode.HTML),
        )
        self.dp = Dispatcher()
        self.db_mgr = DatabaseManager()
        self.repo = JobRepository(self.db_mgr)
        self.cleaner = StorageCleaner(retention_hours=settings.FILE_RETENTION_HOURS)

        # Worker with callback hooks
        self.worker = AsyncJobWorker(
            repo=self.repo,
            on_progress_update=self.on_progress_update,
            on_clip_delivery=self.on_clip_delivery,
        )

        self._setup_pipeline()

    def _setup_pipeline(self):
        # Detach routers if previously attached (e.g. in test suites)
        for r in (commands_router, settings_router, media_router):
            r._parent_router = None

        # Register middlewares
        self.dp.message.middleware(AuthMiddleware(self.repo))
        self.dp.callback_query.middleware(AuthMiddleware(self.repo))
        self.dp.message.middleware(RateLimitMiddleware(cooldown_seconds=0.5))

        # Register routers
        self.dp.include_router(commands_router)
        self.dp.include_router(settings_router)
        self.dp.include_router(media_router)

        # Inject worker into handler context
        self.dp["worker"] = self.worker

    async def on_progress_update(self, job_id: str, percent: int, stage_text: str):
        """Updates progress message in Telegram chat."""
        try:
            job = await self.repo.get_job(job_id)
            if not job or not job.telegram_message_id:
                return

            text = format_job_status(
                job_id=job.id,
                status=job.status,
                percent=percent,
                stage_text=stage_text,
                source_title=job.source_title or "Video",
            )
            await self.bot.edit_message_text(
                chat_id=job.telegram_chat_id,
                message_id=job.telegram_message_id,
                text=text,
                parse_mode="HTML",
            )
        except Exception as e:
            # Telegram FloodWait or message not modified are normal, ignore or log lightly
            logger.debug(f"Progress message update ignored: {e}")

    async def on_clip_delivery(self, job_id: str, clip: Dict[str, Any]):
        """Sends newly rendered clip to the user in Telegram with robust retry and timeout guardrails."""
        job = await self.repo.get_job(job_id)
        if not job:
            return

        clip_path = Path(clip["file_path"])
        if not clip_path.exists():
            logger.error(f"Clip file not found for delivery: {clip_path}")
            return

        chat_id = job.telegram_chat_id
        clip_index = clip["clip_index"]
        total_clips = len(job.clips) or 3

        caption = format_clip_caption(
            clip_index=clip_index,
            total_clips=total_clips,
            title=clip.get("title", f"Clip #{clip_index}"),
            start_time=clip.get("start_time", 0.0),
            end_time=clip.get("end_time", 0.0),
            duration=clip.get("duration", 0.0),
            score=clip.get("final_score", clip.get("score", 75.0)),
            detected_mode=clip.get("detected_mode", "ensemble"),
            reason=clip.get("reason", "Multi-modal highlight peak"),
        )

        feedback_kb = get_clip_feedback_keyboard(
            video_id=job_id,
            clip_id=clip.get("clip_id", f"candidate_{clip_index}"),
            detected_mode=clip.get("detected_mode", "ensemble"),
        )

        thumb_path = clip.get("thumbnail_path")
        file_size_mb = clip_path.stat().st_size / (1024 * 1024)
        timeout_sec = float(settings.TELEGRAM_REQUEST_TIMEOUT)

        logger.info(f"Delivering clip {clip_index} ({file_size_mb:.1f} MB) to chat {chat_id} (timeout={timeout_sec}s)")

        max_retries = 3
        last_error = None

        for attempt in range(1, max_retries + 1):
            try:
                # Indicate uploading status in chat UI to keep connection active
                try:
                    await self.bot.send_chat_action(
                        chat_id=chat_id,
                        action="upload_video" if file_size_mb < 49.0 else "upload_document",
                    )
                except Exception:
                    pass

                # Recreate FSInputFile handles on each attempt to reset stream pointers
                video_file = FSInputFile(str(clip_path))
                thumb_file = FSInputFile(thumb_path) if thumb_path and Path(thumb_path).exists() else None

                # On attempts 1 and 2, prefer send_video if under 49MB; on attempt 3 or if >49MB, fallback to send_document
                use_video_stream = (file_size_mb < 49.0 and attempt < 3)

                if use_video_stream:
                    await self.bot.send_video(
                        chat_id=chat_id,
                        video=video_file,
                        thumbnail=thumb_file,
                        caption=caption,
                        parse_mode="HTML",
                        supports_streaming=True,
                        reply_markup=feedback_kb,
                        request_timeout=timeout_sec,
                    )
                else:
                    await self.bot.send_document(
                        chat_id=chat_id,
                        document=video_file,
                        thumbnail=thumb_file,
                        caption=caption,
                        parse_mode="HTML",
                        reply_markup=feedback_kb,
                        request_timeout=timeout_sec,
                    )

                logger.info(f"Successfully delivered clip {clip_index} to chat {chat_id} on attempt {attempt}")
                return

            except Exception as e:
                last_error = e
                logger.warning(
                    f"Attempt {attempt}/{max_retries} failed sending clip {clip_index} ({file_size_mb:.1f} MB): {e}"
                )
                if attempt < max_retries:
                    backoff = attempt * 3
                    logger.info(f"Retrying delivery for clip {clip_index} in {backoff} seconds...")
                    await asyncio.sleep(backoff)

        # All retries failed
        logger.error(f"Failed to deliver clip #{clip_index} after {max_retries} attempts: {last_error}")
        try:
            await self.bot.send_message(
                chat_id=chat_id,
                text=(
                    f"⚠️ <b>Delivery notice for clip #{clip_index}:</b>\n"
                    f"The video upload timed out after {max_retries} attempts ({last_error}).\n\n"
                    f"<i>Tip: Check your Telegram connection or adjust output resolution to 720p with /quality for smaller file sizes.</i>"
                ),
                parse_mode="HTML",
            )
        except Exception as notify_err:
            logger.error(f"Failed to send failure notification to user: {notify_err}")

    async def start(self):
        """Initializes database, background cleaner, worker, and starts polling."""
        logger.info("Starting Clipper Bot Service...")
        await self.db_mgr.init_db()
        await self.worker.start()

        # Register bot commands menu in Telegram UI
        try:
            await self.bot.set_my_commands([
                BotCommand(command="start", description="🚀 Welcome & instructions"),
                BotCommand(command="help", description="📖 Help manual & supported sources"),
                BotCommand(command="settings", description="⚙️ Configure clip duration, ratio & subs"),
                BotCommand(command="status", description="📊 Check active job progress"),
                BotCommand(command="cancel", description="🛑 Cancel running processing job"),
                BotCommand(command="quality", description="📺 Select 720p HD or 1080p resolution"),
                BotCommand(command="admin", description="👑 Admin dashboard & elevated limits"),
            ])
            logger.info("Registered Telegram command menu successfully.")
        except Exception as e:
            logger.warning(f"Could not auto-register command menu: {e}")

        # Start periodic storage cleaner in background
        asyncio.create_task(
            self.cleaner.run_periodic_cleaner(interval_minutes=settings.CLEANUP_INTERVAL_MINUTES)
        )

        logger.info("Bot starting Telegram polling mode...")
        await self.dp.start_polling(self.bot)

    async def stop(self):
        """Shuts down worker, bot session, and database."""
        logger.info("Stopping Clipper Bot Service...")
        await self.worker.stop()
        await self.bot.session.close()
        await self.db_mgr.close()
        logger.info("Clipper Bot Service stopped successfully.")
