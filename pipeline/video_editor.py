"""Video editor executing FFmpeg cuts, 9:16 layout formatting, and subtitle burning."""
import asyncio
from pathlib import Path
import subprocess
from typing import Any, Dict, Optional, Tuple

from backend.config import settings
from backend.logger import logger
from pipeline.subtitle_styler import SubtitleStyler

class VideoEditor:
    """Executes FFmpeg operations to render vertical clips with optional subtitles."""

    @classmethod
    def build_filter_complex(
        cls,
        aspect_ratio: str,
        crop_mode: str,
        target_width: int,
        target_height: int,
        subtitle_file: Optional[Path] = None,
    ) -> Tuple[str, str]:
        """
        Builds FFmpeg filtergraph for aspect ratio conversion (9:16 blurred bg or center crop)
        and burns subtitles safely.
        Returns (filter_arg, output_map).
        """
        # Determine canvas dimensions
        w, h = target_width, target_height
        v_filters = []

        if aspect_ratio == "9:16":
            if crop_mode == "blurred_background":
                # Background: scale to cover 720x1280, crop, boxblur
                # Foreground: scale to fit width 720, overlay in center
                fc = (
                    f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,"
                    f"crop={w}:{h},boxblur=20:5[bg];"
                    f"[0:v]scale={w}:-2[fg];"
                    f"[bg][fg]overlay=(W-w)/2:(H-h)/2[base]"
                )
                current_stream = "[base]"
            else:  # center_crop
                fc = (
                    f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,"
                    f"crop={w}:{h}:(in_w-{w})/2:(in_h-{h})/2[base]"
                )
                current_stream = "[base]"

        elif aspect_ratio == "1:1":
            dim = min(w, h)
            if crop_mode == "blurred_background":
                fc = (
                    f"[0:v]scale={dim}:{dim}:force_original_aspect_ratio=increase,"
                    f"crop={dim}:{dim},boxblur=20:5[bg];"
                    f"[0:v]scale={dim}:-2[fg];"
                    f"[bg][fg]overlay=(W-w)/2:(H-h)/2[base]"
                )
                current_stream = "[base]"
            else:
                fc = (
                    f"[0:v]scale={dim}:{dim}:force_original_aspect_ratio=increase,"
                    f"crop={dim}:{dim}[base]"
                )
                current_stream = "[base]"

        else:  # 16:9 or source aspect ratio
            fc = f"[0:v]scale={w}:-2[base]"
            current_stream = "[base]"

        # Append subtitle burning filter if provided
        if subtitle_file and subtitle_file.exists():
            # Escape path for FFmpeg filter argument
            # In FFmpeg filter syntax, backslashes and colons must be escaped
            raw_path = str(subtitle_file.resolve()).replace("\\", "/")
            escaped_path = raw_path.replace(":", "\\:").replace("'", "\\'")
            sub_filter = f"{current_stream}ass='{escaped_path}'[v_out]"
            fc = f"{fc};{sub_filter}"
            out_stream = "[v_out]"
        else:
            out_stream = current_stream

        return fc, out_stream

    @classmethod
    async def cut_and_format_clip(
        cls,
        source_video: Path,
        output_clip_path: Path,
        start_time: float,
        end_time: float,
        aspect_ratio: str = "9:16",
        crop_mode: str = "blurred_background",
        resolution: int = 720,
        subtitle_file: Optional[Path] = None,
        timeout_seconds: int = 300,
    ) -> bool:
        """
        Cuts clip from source_video, adjusts aspect ratio, adds subtitles,
        and encodes with H.264/AAC for Telegram and TikTok.
        """
        output_clip_path.parent.mkdir(parents=True, exist_ok=True)
        duration = end_time - start_time

        # Target canvas size
        if aspect_ratio == "9:16":
            w = 720 if resolution <= 720 else 1080
            h = 1280 if resolution <= 720 else 1920
        elif aspect_ratio == "1:1":
            w = 720 if resolution <= 720 else 1080
            h = w
        else:
            w = 1280 if resolution <= 720 else 1920
            h = 720 if resolution <= 720 else 1080

        filter_complex, out_stream = cls.build_filter_complex(
            aspect_ratio=aspect_ratio,
            crop_mode=crop_mode,
            target_width=w,
            target_height=h,
            subtitle_file=subtitle_file,
        )

        cmd = [
            "ffmpeg",
            "-y",
            "-ss", f"{start_time:.2f}",
            "-t", f"{duration:.2f}",
            "-i", str(source_video),
            "-filter_complex", filter_complex,
            "-map", out_stream,
            "-map", "0:a?",              # Include audio if available
            "-c:v", "libx264",
            "-preset", settings.FFMPEG_PRESET,
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "128k",
            "-threads", str(settings.FFMPEG_THREADS),
            "-movflags", "+faststart",   # Streamable on Telegram
            str(output_clip_path),
        ]

        def _run():
            return subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )

        try:
            logger.info(f"Rendering clip: {output_clip_path.name} ({duration:.1f}s, {aspect_ratio})")
            proc = await asyncio.to_thread(_run)
            if proc.returncode != 0:
                logger.error(f"FFmpeg render failed for {output_clip_path.name}: {proc.stderr.strip()}")
                return False

            if not output_clip_path.exists() or output_clip_path.stat().st_size == 0:
                logger.error(f"Output clip file empty: {output_clip_path}")
                return False

            return True

        except subprocess.TimeoutExpired:
            logger.error(f"FFmpeg render timed out after {timeout_seconds}s for {output_clip_path.name}")
            return False
        except Exception as e:
            logger.error(f"Exception rendering clip {output_clip_path.name}: {e}")
            return False

    @classmethod
    async def extract_thumbnail(
        cls,
        clip_path: Path,
        thumbnail_path: Path,
        timestamp: float = 1.0,
    ) -> bool:
        """Extracts a preview thumbnail frame for Telegram video messages."""
        thumbnail_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-ss", f"{timestamp:.2f}",
            "-i", str(clip_path),
            "-vframes", "1",
            "-q:v", "2",
            str(thumbnail_path),
        ]

        def _run():
            return subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=15,
                check=False,
            )

        try:
            proc = await asyncio.to_thread(_run)
            return proc.returncode == 0 and thumbnail_path.exists()
        except Exception as e:
            logger.warning(f"Could not extract thumbnail: {e}")
            return False

