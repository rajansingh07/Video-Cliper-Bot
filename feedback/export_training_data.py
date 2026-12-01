"""
Export script formatting feedback logs into CSV / JSON training dataset
ready for future LightGBM ranking and router classification models.
"""
import argparse
import csv
import json
from pathlib import Path
from typing import List

from feedback.db import feedback_db

def export_training_data(output_file: Path):
    """Exports SQLite feedback table into machine learning training format."""
    events = feedback_db.get_all_events()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if not events:
        print("No feedback events found in database to export.")
        return

    # Filter into labeled records: keep=1, reject=0
    rows = []
    for ev in events:
        action = ev.get("user_action", "delivered")
        if action == "keep":
            label = 1
        elif action == "reject":
            label = 0
        else:
            continue  # Exclude unrated delivered clips from supervised training

        rows.append({
            "video_id": ev["video_id"],
            "clip_id": ev["clip_id"],
            "algorithm": ev["algorithm"],
            "duration": ev["duration"],
            "text_score": ev.get("text_score", 0.0),
            "audio_score": ev.get("audio_score", 0.0),
            "visual_score": ev.get("visual_score", 0.0),
            "signal_score": ev["signal_score"],
            "llm_score": ev.get("llm_score", 0.0),
            "final_score": ev["final_score"],
            "label": label,
        })

    if not rows:
        print("No labeled ('keep' or 'reject') user interactions found yet.")
        return

    fieldnames = list(rows[0].keys())
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Exported {len(rows)} training samples to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export clipper feedback training data for LightGBM")
    parser.add_argument("--output", "-o", default="storage/training_data.csv", help="Output CSV path")
    args = parser.parse_args()
    export_training_data(Path(args.output))
