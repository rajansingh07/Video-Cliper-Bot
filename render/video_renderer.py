"""
FFmpeg rendering engine applying 9:16 vertical crop (blurred bg / center crop),
burned-in ASS subtitles from word timestamps, and thumbnail generation.
"""
import asyncio
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Tuple

from backend.config_loader import app_config
from backend.logger import logger
from candidates.models import CandidateClip
from pipeline.subtitles import SubtitleGenerator

class ClipRenderer:
    """Renders final MP4 vertical short-form clip."""

    @classmethod
    async def render(
        cls,
        source_video: Path,
        candidate: CandidateClip,
        output_path: Path,
        aspect_ratio: str = "9:16",
        crop_mode: str = "blurred_background",
        resolution: int = 720,
        subtitles_enabled: bool = True,
        subtitle_style: str = "yellow_highlight",
    ) -> Tuple[bool, Optional[Path]]:
        """
        Renders candidate clip with vertical layout, burned subtitles, and thumbnail.
        Returns: (success, thumbnail_path).
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        dur = candidate.duration
        render_cfg = app_config.get("render", {})
        preset = render_cfg.get("preset", "ultrafast")
        crf = str(render_cfg.get("crf", 23))

        # 1. Generate ASS subtitles if words exist
        sub_file = None
        if subtitles_enabled and candidate.words:
            ass_path = output_path.parent / f"{output_path.stem}.ass"
            word_dicts = [
                {"word": w.word, "start": w.start, "end": w.end, "probability": w.probability}
                for w in candidate.words
            ]
            SubtitleGenerator.generate_ass(
                words=word_dicts,
                clip_start=candidate.start_time,
                clip_end=candidate.end_time,
                output_file=ass_path,
                style_name=subtitle_style,
            )
            sub_file = ass_path

        # 2. Build filter complex for 9:16 vertical layout
        w = 720 if resolution <= 720 else 1080
        h = 1280 if resolution <= 720 else 1920

        if aspect_ratio == "9:16":
            if crop_mode == "blurred_background":
                fc = (
                    f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,"
                    f"crop={w}:{h},boxblur=20:5[bg];"
                    f"[0:v]scale={w}:-2[fg];"
                    f"[bg][fg]overlay=(W-w)/2:(H-h)/2[base]"
                )
            else:  # center crop
                fc = (
                    f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,"
                    f"crop={w}:{h}:(in_w-{w})/2:(in_h-{h})/2[base]"
                )
            cur_stream = "[base]"
        else:
            fc = f"[0:v]scale={w}:-2[base]"
            cur_stream = "[base]"

        if sub_file and sub_file.exists():
            clean_p = str(sub_file.resolve()).replace("\\", "/")
            esc_p = clean_p.replace(":", "\\:").replace("'", "\\'")
            fc = f"{fc};{cur_stream}ass='{esc_p}'[v_out]"
            out_stream = "[v_out]"
        else:
            out_stream = cur_stream

        cmd = [
            "ffmpeg",
            "-y",
            "-ss", f"{candidate.start_time:.2f}",
            "-t", f"{dur:.2f}",
            "-i", str(source_video),
            "-filter_complex", fc,
            "-map", out_stream,
            "-map", "0:a?",
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", crf,
            "-c:a", "aac",
            "-b:a", "128k",
            "-threads", "2",
            "-movflags", "+faststart",
            str(output_path),
        ]

        def _run_ffmpeg():
            return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)

        try:
            proc = await asyncio.to_thread(_run_ffmpeg)
            if proc.returncode != 0 or not output_path.exists() or output_path.stat().st_size == 0:
                logger.error(f"FFmpeg render error: {proc.stderr}")
                return False, None

            # 3. Extract thumbnail
            thumb_path = output_path.parent / f"{output_path.stem}_thumb.jpg"
            await cls._extract_thumbnail(output_path, thumb_path)
            return True, thumb_path if thumb_path.exists() else None

        except Exception as e:
            logger.error(f"Render failed for {output_path.name}: {e}")
            return False, None

    @classmethod
    async def _extract_thumbnail(cls, clip_path: Path, thumb_path: Path) -> bool:
        cmd = [
            "ffmpeg",
            "-y",
            "-ss", "1.0",
            "-i", str(clip_path),
            "-vframes", "1",
            "-q:v", "2",
            str(thumb_path),
        ]
        def _run():
            return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)

        try:
            proc = await asyncio.to_thread(_run)
            return proc.returncode == 0
        except Exception:
            return False
