"""Tests for styled ASS and SRT subtitle generation with relative offsets."""
from pathlib import Path
from pipeline.subtitle_styler import SubtitleStyler

def test_format_timestamps():
    assert SubtitleStyler.format_ass_timestamp(0.0) == "0:00:00.00"
    assert SubtitleStyler.format_ass_timestamp(65.45) == "0:01:05.45"
    assert SubtitleStyler.format_srt_timestamp(65.45) == "00:01:05,450"

def test_generate_ass_subtitles(tmp_path: Path):
    words = [
        {"word": "Hello", "start": 10.0, "end": 10.5},
        {"word": "world", "start": 10.6, "end": 11.2},
        {"word": "this", "start": 11.3, "end": 11.5},
        {"word": "is", "start": 11.6, "end": 11.8},
        {"word": "awesome", "start": 11.9, "end": 12.5},
    ]

    output_ass = tmp_path / "test.ass"
    # Clip starts at 10.0s and ends at 20.0s
    SubtitleStyler.generate_ass_subtitles(
        words=words,
        clip_start_time=10.0,
        clip_end_time=20.0,
        output_file=output_ass,
        style_key="yellow_highlight",
    )

    assert output_ass.exists()
    content = output_ass.read_text(encoding="utf-8")
    assert "[Script Info]" in content
    assert "Style: YellowHighlight" in content
    assert "Dialogue:" in content
    # Crucial check: relative offset! Start time must be relative to clip_start (near 0.0s, not 10.0s)
    assert "0:00:00.00" in content
    assert "HELLO WORLD THIS IS" in content

def test_generate_srt_subtitles(tmp_path: Path):
    words = [
        {"word": "Testing", "start": 5.0, "end": 5.5},
        {"word": "SRT", "start": 5.6, "end": 6.2},
    ]
    output_srt = tmp_path / "test.srt"
    SubtitleStyler.generate_srt_subtitles(
        words=words,
        clip_start_time=5.0,
        clip_end_time=10.0,
        output_file=output_srt,
    )

    assert output_srt.exists()
    content = output_srt.read_text(encoding="utf-8")
    assert "1" in content
    assert "00:00:00,000 -->" in content
    assert "Testing SRT" in content

