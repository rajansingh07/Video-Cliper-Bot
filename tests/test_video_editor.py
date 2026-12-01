"""Tests for FFmpeg filtergraph construction for vertical layouts."""
from pathlib import Path
from pipeline.video_editor import VideoEditor

def test_build_filter_complex_916_blurred_bg():
    fc, stream = VideoEditor.build_filter_complex(
        aspect_ratio="9:16",
        crop_mode="blurred_background",
        target_width=720,
        target_height=1280,
    )
    assert "boxblur=20:5" in fc
    assert "overlay=(W-w)/2:(H-h)/2" in fc
    assert stream == "[base]"

def test_build_filter_complex_916_center_crop():
    fc, stream = VideoEditor.build_filter_complex(
        aspect_ratio="9:16",
        crop_mode="center_crop",
        target_width=720,
        target_height=1280,
    )
    assert "crop=720:1280" in fc
    assert "boxblur" not in fc
    assert stream == "[base]"

def test_build_filter_complex_with_subtitles(tmp_path: Path):
    sub_file = tmp_path / "sub.ass"
    sub_file.write_text("dummy ass subtitle")

    fc, stream = VideoEditor.build_filter_complex(
        aspect_ratio="9:16",
        crop_mode="blurred_background",
        target_width=720,
        target_height=1280,
        subtitle_file=sub_file,
    )
    assert "ass=" in fc
    assert stream == "[v_out]"

