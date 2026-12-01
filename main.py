"""Unified CLI entrypoint for Telegram AI Video Clipper."""
import argparse
import asyncio
import os
import sys
import uvicorn

from backend.config import settings
from backend.logger import logger

def run_server():
    """Runs FastAPI web server with optional integrated bot polling."""
    logger.info(f"Starting server on {settings.HOST}:{settings.PORT}...")
    uvicorn.run(
        "backend.app:app",
        host=settings.HOST,
        port=settings.PORT,
        log_level="info",
        reload=False,
    )

def run_bot():
    """Runs Telegram bot polling service standalone."""
    from bot.main import ClipperBotService
    service = ClipperBotService()
    try:
        asyncio.run(service.start())
    except (KeyboardInterrupt, SystemExit):
        asyncio.run(service.stop())

def run_worker():
    """Runs background processing worker standalone."""
    from workers.standalone_worker import main as worker_main
    asyncio.run(worker_main())

def main():
    parser = argparse.ArgumentParser(description="Telegram AI Video Clipper")
    parser.add_argument(
        "mode",
        nargs="?",
        default="server",
        choices=["server", "bot", "worker"],
        help="Execution mode (default: server)",
    )
    args = parser.parse_args()

    if args.mode == "server":
        run_server()
    elif args.mode == "bot":
        run_bot()
    elif args.mode == "worker":
        run_worker()

if __name__ == "__main__":
    main()

