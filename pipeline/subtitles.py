"""Generates styled ASS and standard SRT subtitle files from word-level timestamps."""
from pathlib import Path
from typing import Any, Dict, List, Optional

class SubtitleGenerator:
    """Builds styled ASS and standard SRT subtitles with relative clip timing."""

    STYLES = {
        "yellow_highlight": {
            "name": "YellowHighlight",
            "fontname": "Arial",
            "fontsize": 24,
            "primary_color": "&H0000FFFF",  # Bright Yellow (ABGR format)
            "outline_color": "&H00000000",  # Black border
            "back_color": "&H80000000",
            "bold": 1,
            "outline": 2.5,
            "shadow": 1.0,
            "alignment": 2,                  # Bottom-center
            "margin_v": 160,
        },
        "clean_white": {
            "name": "CleanWhite",
            "fontname": "Arial",
            "fontsize": 22,
            "primary_color": "&H00FFFFFF",
            "outline_color": "&H00000000",
            "back_color": "&H80000000",
            "bold": 1,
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
            "outline_color": "&H00000000",
            "back_color": "&HCC000000",     # Dark bounding box
            "bold": 1,
            "outline": 0,
            "shadow": 0,
            "alignment": 2,
            "margin_v": 160,
        },
    }

    @staticmethod
    def format_ass_time(sec: float) -> str:
        s = max(0.0, sec)
        h = int(s // 3600)
        m = int((s % 3600) // 60)
        rem = s % 60
        whole = int(rem)
        centisec = int(round((rem - whole) * 100))
        if centisec >= 100:
            centisec = 99
        return f"{h}:{m:02d}:{whole:02d}.{centisec:02d}"

    @staticmethod
    def format_srt_time(sec: float) -> str:
        s = max(0.0, sec)
        h = int(s // 3600)
        m = int((s % 3600) // 60)
        rem = s % 60
        whole = int(rem)
        millisec = int(round((rem - whole) * 1000))
        if millisec >= 1000:
            millisec = 999
        return f"{h:02d}:{m:02d}:{whole:02d},{millisec:03d}"

    @classmethod
    def generate_ass(
        cls,
        words: List[Dict[str, Any]],
        clip_start: float,
        clip_end: float,
        output_file: Path,
        style_name: str = "yellow_highlight",
        words_per_line: int = 4,
    ) -> Path:
        """Generates ASS subtitle script relative to clip_start."""
        output_file.parent.mkdir(parents=True, exist_ok=True)
        st = cls.STYLES.get(style_name, cls.STYLES["yellow_highlight"])

        header = f"""[Script Info]
Title: Clipper Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
PlayResX: 720
PlayResY: 1280

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: {st['name']},{st['fontname']},{st['fontsize']},{st['primary_color']},{st['primary_color']},{st['outline_color']},{st['back_color']},{st['bold']},0,0,0,100,100,0,0,1,{st['outline']},{st['shadow']},{st['alignment']},30,30,{st['margin_v']},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
        events = []
        clip_words = [
            w for w in words
            if w.get("start", 0.0) >= clip_start - 0.2 and w.get("end", 0.0) <= clip_end + 0.5
        ]

        if not clip_words:
            # Fallback placeholder dialogue
            s_str = cls.format_ass_time(0.0)
            e_str = cls.format_ass_time(clip_end - clip_start)
            events.append(f"Dialogue: 0,{s_str},{e_str},{st['name']},,0,0,0,,")
        else:
            for i in range(0, len(clip_words), words_per_line):
                chunk = clip_words[i : i + words_per_line]
                c_start = max(0.0, chunk[0]["start"] - clip_start)
                c_end = min(clip_end - clip_start, chunk[-1]["end"] - clip_start)
                if c_end <= c_start:
                    c_end = c_start + 1.0

                text = " ".join(w.get("word", "") for w in chunk).strip().upper()
                s_str = cls.format_ass_time(c_start)
                e_str = cls.format_ass_time(c_end)
                events.append(f"Dialogue: 0,{s_str},{e_str},{st['name']},,0,0,0,,{text}")

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(header + "\n".join(events) + "\n")

        return output_file

    @classmethod
    def generate_srt(
        cls,
        words: List[Dict[str, Any]],
        clip_start: float,
        clip_end: float,
        output_file: Path,
        words_per_line: int = 4,
    ) -> Path:
        """Generates standard SRT subtitle file."""
        output_file.parent.mkdir(parents=True, exist_ok=True)
        clip_words = [
            w for w in words
            if w.get("start", 0.0) >= clip_start - 0.2 and w.get("end", 0.0) <= clip_end + 0.5
        ]

        lines = []
        idx = 1
        for i in range(0, len(clip_words), words_per_line):
            chunk = clip_words[i : i + words_per_line]
            c_start = max(0.0, chunk[0]["start"] - clip_start)
            c_end = min(clip_end - clip_start, chunk[-1]["end"] - clip_start)
            if c_end <= c_start:
                c_end = c_start + 1.0

            text = " ".join(w.get("word", "") for w in chunk).strip()
            lines.append(f"{idx}")
            lines.append(f"{cls.format_srt_time(c_start)} --> {cls.format_srt_time(c_end)}")
            lines.append(text)
            lines.append("")
            idx += 1

        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        return output_file
