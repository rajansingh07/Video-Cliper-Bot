"""Video rendering engine formatting vertical aspect ratios and burning subtitles."""
import asyncio
from pathlib import Path
import subprocess
from typing import Optional, Tuple

from backend.config import settings
from backend.logger import logger

class VideoRenderer:
    """Applies vertical formatting (9:16 blurred bg / center crop) and encodes MP4."""

    @classmethod
    def build_filtergraph(
        cls,
        aspect_ratio: str,
        crop_mode: str,
        target_w: int,
        target_h: int,
        subtitle_file: Optional[Path] = None,
    ) -> Tuple[str, str]:
        """Builds FFmpeg filter_complex graph for canvas transformation & subtitle burning."""
        w, h = target_w, target_h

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

        elif aspect_ratio == "1:1":
            dim = min(w, h)
            if crop_mode == "blurred_background":
                fc = (
                    f"[0:v]scale={dim}:{dim}:force_original_aspect_ratio=increase,"
                    f"crop={dim}:{dim},boxblur=20:5[bg];"
                    f"[0:v]scale={dim}:-2[fg];"
                    f"[bg][fg]overlay=(W-w)/2:(H-h)/2[base]"
                )
            else:
                fc = (
                    f"[0:v]scale={dim}:{dim}:force_original_aspect_ratio=increase,"
                    f"crop={dim}:{dim}[base]"
                )
            cur_stream = "[base]"

        else:  # 16:9
            fc = f"[0:v]scale={w}:-2[base]"
            cur_stream = "[base]"

        # Subtitle burning via libass
        if subtitle_file and subtitle_file.exists():
            clean_p = str(subtitle_file.resolve()).replace("\\", "/")
            esc_p = clean_p.replace(":", "\\:").replace("'", "\\'")
            sub_filter = f"{cur_stream}ass='{esc_p}'[v_out]"
            fc = f"{fc};{sub_filter}"
            out_stream = "[v_out]"
        else:
            out_stream = cur_stream

        return fc, out_stream

    @classmethod
    async def render_clip(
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
        """Renders complete short-form vertical clip."""
        output_clip_path.parent.mkdir(parents=True, exist_ok=True)
        duration = end_time - start_time

        if aspect_ratio == "9:16":
            w = 720 if resolution <= 720 else 1080
            h = 1280 if resolution <= 720 else 1920
        elif aspect_ratio == "1:1":
            w = 720 if resolution <= 720 else 1080
            h = w
        else:
            w = 1280 if resolution <= 720 else 1920
            h = 720 if resolution <= 720 else 1080

        filter_complex, out_stream = cls.build_filtergraph(
            aspect_ratio=aspect_ratio,
            crop_mode=crop_mode,
            target_w=w,
            target_h=h,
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
            "-map", "0:a?",
            "-c:v", "libx264",
            "-preset", settings.FFMPEG_PRESET,
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "128k",
            "-threads", str(settings.FFMPEG_THREADS),
            "-movflags", "+faststart",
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
            proc = await asyncio.to_thread(_run)
            return proc.returncode == 0 and output_clip_path.exists() and output_clip_path.stat().st_size > 0
        except Exception as e:
            logger.error(f"Render failed for {output_clip_path.name}: {e}")
            return False

    @classmethod
    async def extract_thumbnail(
        cls,
        clip_path: Path,
        thumbnail_path: Path,
        timestamp: float = 1.0,
    ) -> bool:
        """Extracts JPEG preview frame for Telegram."""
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
            logger.warning(f"Thumbnail extraction failed for {clip_path}: {e}")
            return False
