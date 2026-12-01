"""Shared fixtures for testing database, transcripts, and storage."""
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List
import pytest
import pytest_asyncio

from database.repository import DatabaseManager, JobRepository
from storage.local_storage import LocalStorage

@pytest_asyncio.fixture
async def test_repo():
    """Provides a fresh in-memory SQLite database repository."""
    db_mgr = DatabaseManager("sqlite+aiosqlite:///:memory:")
    await db_mgr.init_db()
    repo = JobRepository(db_mgr)
    yield repo
    await db_mgr.close()

@pytest.fixture
def temp_storage():
    """Creates a temporary storage directory for file tests."""
    temp_dir = Path(tempfile.mkdtemp(prefix="clipper_test_"))
    storage = LocalStorage(base_dir=temp_dir)
    yield storage
    shutil.rmtree(temp_dir, ignore_errors=True)

@pytest.fixture
def sample_transcript() -> Dict[str, Any]:
    """Sample speech transcript with word-level timestamps."""
    return {
        "language": "en",
        "text": (
            "Why do ninety percent of content creators fail on YouTube? "
            "The secret is that they ignore the first three seconds. "
            "If you do not hook your audience immediately, your retention drops to zero. "
            "However, when you apply this proven storytelling framework, your views explode. "
            "Let me break down the exact three step formula you need today."
        ),
        "segments": [
            {
                "id": 0,
                "start": 0.0,
                "end": 4.5,
                "text": "Why do ninety percent of content creators fail on YouTube?",
                "words": [
                    {"word": "Why", "start": 0.0, "end": 0.3, "probability": 0.99},
                    {"word": "do", "start": 0.35, "end": 0.5, "probability": 0.99},
                    {"word": "ninety", "start": 0.55, "end": 1.0, "probability": 0.98},
                    {"word": "percent", "start": 1.05, "end": 1.5, "probability": 0.99},
                    {"word": "of", "start": 1.55, "end": 1.7, "probability": 0.99},
                    {"word": "content", "start": 1.75, "end": 2.2, "probability": 0.99},
                    {"word": "creators", "start": 2.25, "end": 2.8, "probability": 0.98},
                    {"word": "fail", "start": 2.85, "end": 3.4, "probability": 0.99},
                    {"word": "on", "start": 3.45, "end": 3.7, "probability": 0.99},
                    {"word": "YouTube?", "start": 3.75, "end": 4.5, "probability": 0.99},
                ],
            },
            {
                "id": 1,
                "start": 4.8,
                "end": 8.5,
                "text": "The secret is that they ignore the first three seconds.",
                "words": [
                    {"word": "The", "start": 4.8, "end": 5.0, "probability": 0.99},
                    {"word": "secret", "start": 5.05, "end": 5.6, "probability": 0.99},
                    {"word": "is", "start": 5.65, "end": 5.8, "probability": 0.99},
                    {"word": "that", "start": 5.85, "end": 6.1, "probability": 0.99},
                    {"word": "they", "start": 6.15, "end": 6.3, "probability": 0.99},
                    {"word": "ignore", "start": 6.35, "end": 6.9, "probability": 0.98},
                    {"word": "the", "start": 6.95, "end": 7.1, "probability": 0.99},
                    {"word": "first", "start": 7.15, "end": 7.5, "probability": 0.99},
                    {"word": "three", "start": 7.55, "end": 7.9, "probability": 0.99},
                    {"word": "seconds.", "start": 7.95, "end": 8.5, "probability": 0.99},
                ],
            },
            {
                "id": 2,
                "start": 8.8,
                "end": 14.0,
                "text": "If you do not hook your audience immediately, your retention drops to zero.",
                "words": [
                    {"word": "If", "start": 8.8, "end": 9.0, "probability": 0.99},
                    {"word": "you", "start": 9.05, "end": 9.2, "probability": 0.99},
                    {"word": "do", "start": 9.25, "end": 9.4, "probability": 0.99},
                    {"word": "not", "start": 9.45, "end": 9.7, "probability": 0.99},
                    {"word": "hook", "start": 9.75, "end": 10.1, "probability": 0.99},
                    {"word": "your", "start": 10.15, "end": 10.3, "probability": 0.99},
                    {"word": "audience", "start": 10.35, "end": 10.9, "probability": 0.99},
                    {"word": "immediately,", "start": 10.95, "end": 11.8, "probability": 0.98},
                    {"word": "your", "start": 12.0, "end": 12.2, "probability": 0.99},
                    {"word": "retention", "start": 12.25, "end": 12.9, "probability": 0.99},
                    {"word": "drops", "start": 12.95, "end": 13.4, "probability": 0.99},
                    {"word": "to", "start": 13.45, "end": 13.6, "probability": 0.99},
                    {"word": "zero.", "start": 13.65, "end": 14.0, "probability": 0.99},
                ],
            },
            {
                "id": 3,
                "start": 14.5,
                "end": 20.0,
                "text": "However, when you apply this proven storytelling framework, your views explode.",
                "words": [
                    {"word": "However,", "start": 14.5, "end": 15.1, "probability": 0.99},
                    {"word": "when", "start": 15.2, "end": 15.4, "probability": 0.99},
                    {"word": "you", "start": 15.45, "end": 15.6, "probability": 0.99},
                    {"word": "apply", "start": 15.65, "end": 16.0, "probability": 0.99},
                    {"word": "this", "start": 16.05, "end": 16.2, "probability": 0.99},
                    {"word": "proven", "start": 16.25, "end": 16.7, "probability": 0.99},
                    {"word": "storytelling", "start": 16.75, "end": 17.5, "probability": 0.99},
                    {"word": "framework,", "start": 17.55, "end": 18.2, "probability": 0.99},
                    {"word": "your", "start": 18.3, "end": 18.5, "probability": 0.99},
                    {"word": "views", "start": 18.55, "end": 19.1, "probability": 0.99},
                    {"word": "explode.", "start": 19.15, "end": 20.0, "probability": 0.99},
                ],
            },
        ],
    }

