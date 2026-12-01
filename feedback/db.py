"""
SQLite persistence for candidate feedback (keep, reject, trim).
Logs features, scores, router decision, and user actions for future LightGBM model training.
"""
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional

DB_PATH = Path("storage/feedback.db")

class FeedbackDatabase:
    """Manages SQLite storage for candidate ratings and training data."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS feedback_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id TEXT NOT NULL,
                    clip_id TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    start_time REAL NOT NULL,
                    end_time REAL NOT NULL,
                    duration REAL NOT NULL,
                    text_score REAL,
                    audio_score REAL,
                    visual_score REAL,
                    retention_score REAL,
                    signal_score REAL NOT NULL,
                    llm_score REAL,
                    final_score REAL NOT NULL,
                    router_decision TEXT,
                    user_action TEXT DEFAULT 'delivered', -- delivered, keep, reject, trim
                    trim_adjusted_start REAL,
                    trim_adjusted_end REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(video_id, clip_id)
                )
            """)
            conn.commit()

    def log_clip_delivery(
        self,
        video_id: str,
        clip_id: str,
        algorithm: str,
        start_time: float,
        end_time: float,
        duration: float,
        signal_score: float,
        final_score: float,
        per_detector_scores: Dict[str, float],
        llm_score: Optional[float] = None,
        router_decision: str = "ensemble",
    ):
        """Records initial delivered candidate clip."""
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO feedback_events (
                    video_id, clip_id, algorithm, start_time, end_time, duration,
                    text_score, audio_score, visual_score, retention_score,
                    signal_score, llm_score, final_score, router_decision, user_action
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'delivered')
            """, (
                video_id,
                clip_id,
                algorithm,
                start_time,
                end_time,
                duration,
                per_detector_scores.get("text", 0.0),
                per_detector_scores.get("audio", 0.0),
                per_detector_scores.get("visual", 0.0),
                per_detector_scores.get("retention"),
                signal_score,
                llm_score,
                final_score,
                router_decision,
            ))
            conn.commit()

    def update_user_feedback(
        self,
        video_id: str,
        clip_id: str,
        action: str,  # "keep" | "reject" | "trim"
        trim_adjusted_start: Optional[float] = None,
        trim_adjusted_end: Optional[float] = None,
    ) -> bool:
        """Updates user feedback action for a specific clip."""
        with sqlite3.connect(str(self.db_path)) as conn:
            cur = conn.execute("""
                UPDATE feedback_events
                SET user_action = ?, trim_adjusted_start = ?, trim_adjusted_end = ?
                WHERE video_id = ? AND clip_id = ?
            """, (action, trim_adjusted_start, trim_adjusted_end, video_id, clip_id))
            conn.commit()
            return cur.rowcount > 0

    def get_all_events(self) -> List[Dict[str, Any]]:
        """Retrieves all feedback records."""
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM feedback_events ORDER BY id ASC").fetchall()
            return [dict(r) for r in rows]

feedback_db = FeedbackDatabase()
