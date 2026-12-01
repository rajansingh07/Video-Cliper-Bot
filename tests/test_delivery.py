"""Unit tests for Telegram clip delivery retry, timeout handling, and document fallback."""
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from bot.main import ClipperBotService
from database.models import Job, JobStatus


@pytest.mark.asyncio
async def test_bot_session_timeout_configuration():
    """Verify Bot is initialized with the extended HTTP request timeout (300s)."""
    service = ClipperBotService(token="123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11")
    assert service.bot.session.timeout >= 300.0
    await service.bot.session.close()


@pytest.mark.asyncio
async def test_clip_delivery_retries_on_timeout(tmp_path):
    """Verify that a Request timeout error triggers retries and succeeds on next attempt."""
    service = ClipperBotService(token="123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11")

    # Mock job in repo
    mock_job = Job(
        id="test-job-uuid",
        telegram_chat_id=123456,
        status=JobStatus.COMPLETED,
    )
    service.repo.get_job = AsyncMock(return_value=mock_job)

    # Create dummy clip file
    clip_file = tmp_path / "clip_4.mp4"
    clip_file.write_bytes(b"dummy video content" * 100)

    clip_dict = {
        "clip_index": 4,
        "clip_id": "cand_4",
        "file_path": str(clip_file),
        "title": "Highlight Clip #4",
    }

    # Simulate first attempt failing with 'HTTP Client says - Request timeout error', second attempt succeeding
    attempt_count = 0

    async def mock_send_video(*args, **kwargs):
        nonlocal attempt_count
        attempt_count += 1
        if attempt_count == 1:
            raise Exception("HTTP Client says - Request timeout error")
        return MagicMock()

    service.bot.send_video = AsyncMock(side_effect=mock_send_video)
    service.bot.send_chat_action = AsyncMock()

    with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        await service.on_clip_delivery("test-job-uuid", clip_dict)

    assert attempt_count == 2
    assert service.bot.send_chat_action.called
    assert mock_sleep.called
    await service.bot.session.close()


@pytest.mark.asyncio
async def test_clip_delivery_falls_back_to_document_on_repeated_video_timeout(tmp_path):
    """Verify that if send_video times out repeatedly, delivery falls back to send_document."""
    service = ClipperBotService(token="123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11")

    mock_job = Job(
        id="test-job-uuid-2",
        telegram_chat_id=123456,
        status=JobStatus.COMPLETED,
    )
    service.repo.get_job = AsyncMock(return_value=mock_job)

    clip_file = tmp_path / "clip_4.mp4"
    clip_file.write_bytes(b"dummy video content" * 100)

    clip_dict = {
        "clip_index": 4,
        "clip_id": "cand_4",
        "file_path": str(clip_file),
        "title": "Highlight Clip #4",
    }

    # send_video fails every time
    service.bot.send_video = AsyncMock(side_effect=Exception("HTTP Client says - Request timeout error"))
    # send_document succeeds
    service.bot.send_document = AsyncMock(return_value=MagicMock())
    service.bot.send_chat_action = AsyncMock()

    with patch("asyncio.sleep", new_callable=AsyncMock):
        await service.on_clip_delivery("test-job-uuid-2", clip_dict)

    # Attempt 3 falls back to send_document
    assert service.bot.send_document.called
    await service.bot.session.close()
