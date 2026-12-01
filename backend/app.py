"""FastAPI application providing health checks, monitoring, and optional webhook handling."""
import asyncio
from contextlib import asynccontextmanager
from typing import Any, Dict
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
import psutil

from backend.config import settings
from backend.logger import logger
from database.repository import DatabaseManager, JobRepository
from storage.local_storage import storage_manager

# Optional bot service instance when running unified server
bot_service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown hooks."""
    global bot_service
    logger.info("FastAPI service initializing...")

    # Ensure database is reachable
    db_mgr = DatabaseManager()
    await db_mgr.init_db()

    # If running bot polling in background alongside FastAPI on Railway
    bot_task = None
    if settings.TELEGRAM_BOT_TOKEN and not settings.WEBHOOK_URL:
        from bot.main import ClipperBotService
        bot_service = ClipperBotService()
        bot_task = asyncio.create_task(bot_service.start())
        logger.info("Unified bot polling background task launched.")

    yield

    logger.info("FastAPI service shutting down...")
    if bot_service:
        await bot_service.stop()
    if bot_task:
        bot_task.cancel()
    await db_mgr.close()

app = FastAPI(
    title="Telegram AI Video Clipper",
    description="Resource-efficient AI video highlight and vertical clip generator",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/")
async def root():
    return {
        "service": "telegram-video-clipper",
        "status": "online",
        "engine": "deterministic-rule-based",
        "llm_enabled": False,
        "environment": settings.ENVIRONMENT,
        "worker_mode": settings.WORKER_MODE,
        "is_low_resource": settings.is_low_resource_environment(),
    }

@app.get("/health", status_code=status.HTTP_200_OK)
@app.get("/healthz", status_code=status.HTTP_200_OK)
async def health_check():
    """
    Railway & Docker health check probe.
    Verifies disk space and database connectivity.
    """
    free_mb = storage_manager.get_free_disk_space_mb()
    if free_mb < 100:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unhealthy", "reason": f"Low disk space: {free_mb} MB available"},
        )

    try:
        db_mgr = DatabaseManager()
        async with db_mgr.session_factory() as session:
            await session.execute("SELECT 1")
    except Exception as e:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unhealthy", "reason": f"Database error: {str(e)}"},
        )

    return {
        "status": "healthy",
        "disk_free_mb": free_mb,
        "memory_mb": settings.get_system_memory_mb(),
        "available_memory_mb": settings.get_available_memory_mb(),
    }

@app.get("/status")
async def system_status():
    """Provides detailed operational metrics."""
    mem = psutil.virtual_memory()
    return {
        "system": {
            "total_ram_mb": int(mem.total / (1024 * 1024)),
            "available_ram_mb": int(mem.available / (1024 * 1024)),
            "used_ram_percent": mem.percent,
            "cpu_percent": psutil.cpu_percent(interval=None),
        },
        "limits": {
            "max_video_duration_seconds": settings.MAX_VIDEO_DURATION_SECONDS,
            "max_file_size_mb": settings.MAX_FILE_SIZE_MB,
            "max_concurrent_jobs": settings.MAX_CONCURRENT_JOBS,
        },
        "storage": {
            "free_disk_mb": storage_manager.get_free_disk_space_mb(),
            "directory": str(storage_manager.base_dir),
        },
    }

@app.post("/webhook")
async def telegram_webhook(request: Request):
    """Webhook receiver endpoint when using Telegram webhooks instead of long polling."""
    if not settings.WEBHOOK_URL:
        raise HTTPException(status_code=400, detail="Webhook mode is not configured.")

    if settings.WEBHOOK_SECRET:
        secret_header = request.headers.get("X-Telegram-Bot-Api-Secret-Token")
        if secret_header != settings.WEBHOOK_SECRET:
            raise HTTPException(status_code=403, detail="Invalid webhook secret token.")

    data = await request.json()
    if bot_service:
        from aiogram.types import Update
        update = Update.model_validate(data, context={"bot": bot_service.bot})
        await bot_service.dp.feed_update(bot_service.bot, update)

    return {"ok": True}
