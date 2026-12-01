"""Generates styled ASS and SRT subtitle files with relative clip timestamps."""
from datetime import timedelta
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

class SubtitleStyler:
    """
    Builds styled subtitles (.ass / .srt) with correct timing offsets
    and modern short-form TikTok/Reels typography.
    """

    STYLES = {
        "yellow_highlight": {
            "name": "YellowHighlight",
            "fontname": "Arial",
            "fontsize": 24,
            "primary_color": "&H0000FFFF",  # Bright Yellow (ABGR format)
            "secondary_color": "&H000000FF",
            "outline_color": "&H00000000",  # Black border
            "back_color": "&H80000000",     # Semi-transparent shadow
            "bold": 1,
            "italic": 0,
            "outline": 2.5,
            "shadow": 1.0,
            "alignment": 2,                  # Bottom center
            "margin_v": 160,                 # Keep clear of TikTok/Reels UI buttons
        },
        "clean_white": {
            "name": "CleanWhite",
            "fontname": "Arial",
            "fontsize": 22,
            "primary_color": "&H00FFFFFF",  # Pure White
            "secondary_color": "&H000000FF",
            "outline_color": "&H00000000",
            "back_color": "&H80000000",
            "bold": 1,
            "italic": 0,
            "outline": 2.0,
            "shadow": 1.0,
            "alignment": 2,
            "margin_v": 160,
        },
        "bold_box": {
            "name": "BoldBox",
            "fontname": "Arial",
            "fontsize": 22,
            "primary_color": "&H0000FFFF",
            "secondary_color": "&H000000FF",
            "outline_color": "&H00000000",
            "back_color": "&HCC000000",     # Dark bounding box
            "bold": 1,
            "italic": 0,
            "outline": 0,
            "shadow": 0,
            "alignment": 2,
            "margin_v": 160,
        },
    }

    @classmethod
    def format_ass_timestamp(cls, seconds: float) -> str:
        """Converts float seconds to ASS format: H:MM:SS.cs"""
        sec = max(0.0, seconds)
        hours = int(sec // 3600)
        minutes = int((sec % 3600) // 60)
        remaining_sec = sec % 60
        whole_sec = int(remaining_sec)
        centisec = int(round((remaining_sec - whole_sec) * 100))
        if centisec >= 100:
            centisec = 99
        return f"{hours}:{minutes:02d}:{whole_sec:02d}.{centisec:02d}"

    @classmethod
    def format_srt_timestamp(cls, seconds: float) -> str:
        """Converts float seconds to SRT format: HH:MM:SS,mmm"""
        sec = max(0.0, seconds)
        hours = int(sec // 3600)
        minutes = int((sec % 3600) // 60)
        remaining_sec = sec % 60
        whole_sec = int(remaining_sec)
        millisec = int(round((remaining_sec - whole_sec) * 1000))
        if millisec >= 1000:
            millisec = 999
        return f"{hours:02d}:{minutes:02d}:{whole_sec:02d},{millisec:03d}"

    @classmethod
    def generate_ass_subtitles(
        cls,
        words: List[Dict[str, Any]],
        clip_start_time: float,
        clip_end_time: float,
        output_file: Path,
        style_key: str = "yellow_highlight",
        words_per_group: int = 4,
    ) -> Path:
        """
        Creates ASS subtitle file with relative timing (clip_start_time becomes 0.0s).
        Groups words into readable 3-5 word chunks.
        """
        style = cls.STYLES.get(style_key, cls.STYLES["yellow_highlight"])
        output_file.parent.mkdir(parents=True, exist_ok=True)

        header = f"""[Script Info]
Title: Clipper Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
PlayResX: 720
PlayResY: 1280

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: {style['name']},{style['fontname']},{style['fontsize']},{style['primary_color']},{style['secondary_color']},{style['outline_color']},{style['back_color']},{style['bold']},{style['italic']},0,0,100,100,0,0,1,{style['outline']},{style['shadow']},{style['alignment']},30,30,{style['margin_v']},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

        events = []
        # Filter words belonging to this clip
        clip_words = [
            w for w in words
            if w.get("start", 0.0) >= clip_start_time - 0.2 and w.get("end", 0.0) <= clip_end_time + 0.5
        ]

        # If word list is empty, generate single synthetic entry
        if not clip_words:
            start_str = cls.format_ass_timestamp(0.0)
            end_str = cls.format_ass_timestamp(clip_end_time - clip_start_time)
            events.append(f"Dialogue: 0,{start_str},{end_str},{style['name']},,0,0,0,,")
        else:
            # Group into chunks
            for i in range(0, len(clip_words), words_per_group):
                chunk = clip_words[i : i + words_per_group]
                chunk_start = max(0.0, chunk[0]["start"] - clip_start_time)
                chunk_end = min(clip_end_time - clip_start_time, chunk[-1]["end"] - clip_start_time)
                if chunk_end <= chunk_start:
                    chunk_end = chunk_start + 1.0

                text = " ".join(w.get("word", "") for w in chunk).strip()
                # Uppercase for modern energetic subtitle vibe
                text = text.upper()

                start_str = cls.format_ass_timestamp(chunk_start)
                end_str = cls.format_ass_timestamp(chunk_end)
                events.append(f"Dialogue: 0,{start_str},{end_str},{style['name']},,0,0,0,,{text}")

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(header + "\n".join(events) + "\n")

        return output_file

    @classmethod
    def generate_srt_subtitles(
        cls,
        words: List[Dict[str, Any]],
        clip_start_time: float,
        clip_end_time: float,
        output_file: Path,
        words_per_group: int = 4,
    ) -> Path:
        """Creates standard SRT subtitle file with relative timing."""
        output_file.parent.mkdir(parents=True, exist_ok=True)
        clip_words = [
            w for w in words
            if w.get("start", 0.0) >= clip_start_time - 0.2 and w.get("end", 0.0) <= clip_end_time + 0.5
        ]

        lines = []
        idx = 1
        for i in range(0, len(clip_words), words_per_group):
            chunk = clip_words[i : i + words_per_group]
            chunk_start = max(0.0, chunk[0]["start"] - clip_start_time)
            chunk_end = min(clip_end_time - clip_start_time, chunk[-1]["end"] - clip_start_time)
            if chunk_end <= chunk_start:
                chunk_end = chunk_start + 1.0

            text = " ".join(w.get("word", "") for w in chunk).strip()
            lines.append(f"{idx}")
            lines.append(f"{cls.format_srt_timestamp(chunk_start)} --> {cls.format_srt_timestamp(chunk_end)}")
            lines.append(text)
            lines.append("")
            idx += 1

        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        return output_file

