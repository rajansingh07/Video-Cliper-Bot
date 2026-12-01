"""Security validation for URLs, SSRF protection, and media probe inspection."""
import ipaddress
import json
from pathlib import Path
import socket
import subprocess
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from backend.config import settings
from backend.logger import logger

class SecurityValidator:
    """SSRF guardrails and input sanitization."""

    # Explicitly permitted video host domains
    ALLOWED_DOMAINS = {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "youtu.be",
        "tiktok.com",
        "www.tiktok.com",
        "vimeo.com",
        "www.vimeo.com",
        "twitter.com",
        "x.com",
        "www.twitter.com",
        "www.x.com",
        "instagram.com",
        "www.instagram.com",
        "reddit.com",
        "www.reddit.com",
        "twitch.tv",
        "www.twitch.tv",
        "facebook.com",
        "www.facebook.com",
        "fb.watch",
    }

    # Common direct video file extensions
    ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".flv"}

    @classmethod
    def validate_url(cls, url: str) -> Tuple[bool, str]:
        """
        Validates URL format and blocks SSRF attacks against internal network resources.
        Returns (is_valid, error_reason).
        """
        if not url or len(url) > 2048:
            return False, "URL is missing or exceeds maximum length."

        try:
            parsed = urlparse(url.strip())
        except Exception:
            return False, "Malformed URL syntax."

        if parsed.scheme.lower() not in ("http", "https"):
            return False, "Only HTTP and HTTPS URLs are supported."

        hostname = parsed.hostname
        if not hostname:
            return False, "URL must include a valid hostname."

        # Reject loopback, localhost, and internal names immediately
        lower_host = hostname.lower()
        if lower_host in ("localhost", "127.0.0.1", "::1", "metadata.google.internal"):
            return False, "Access to localhost and internal endpoints is forbidden."

        # Resolve IP addresses and verify none are private or restricted
        try:
            addr_info = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
            if not addr_info:
                return False, "Could not resolve hostname."

            for entry in addr_info:
                sockaddr = entry[4]
                ip_str = sockaddr[0]
                ip = ipaddress.ip_address(ip_str)

                # Handle NAT64 well-known prefix (RFC 6052: 64:ff9b::/96) used by IPv6-only transition networks
                if isinstance(ip, ipaddress.IPv6Address) and ip in ipaddress.IPv6Network("64:ff9b::/96"):
                    embedded_ipv4 = ipaddress.IPv4Address(ip.packed[-4:])
                    if (
                        embedded_ipv4.is_loopback
                        or embedded_ipv4.is_private
                        or embedded_ipv4.is_link_local
                        or embedded_ipv4.is_multicast
                        or embedded_ipv4.is_reserved
                    ):
                        return False, f"Access to private/internal network IP ({ip_str}) is blocked."
                    continue

                # Check for RFC 1918, RFC 3927, loopback, multicast, link-local, carrier-grade NAT
                if (
                    ip.is_loopback
                    or ip.is_private
                    or ip.is_link_local
                    or ip.is_multicast
                    or ip.is_reserved
                    or ip.is_unspecified
                ):
                    return False, f"Access to private/internal network IP ({ip_str}) is blocked."

        except socket.gaierror:
            return False, f"Domain name '{hostname}' could not be resolved."
        except Exception as e:
            return False, f"Failed network safety check: {str(e)}"

        # Verify domain is either in allowed video platform list or has direct video extension
        domain_match = any(
            lower_host == d or lower_host.endswith("." + d)
            for d in cls.ALLOWED_DOMAINS
        )
        path = parsed.path.lower()
        has_video_ext = any(path.endswith(ext) for ext in cls.ALLOWED_EXTENSIONS)

        if not domain_match and not has_video_ext:
            return False, (
                "Unsupported video source. Please provide a link from YouTube, TikTok, "
                "Twitter/X, Vimeo, Instagram, Reddit, or a direct link to an MP4/WebM video."
            )

        return True, ""


class MediaValidator:
    """Inspects video files using FFprobe to ensure valid streams, size, and duration."""

    @staticmethod
    def inspect_video(file_path: Path) -> Dict[str, Any]:
        """
        Executes ffprobe with safe argument array to extract video metadata.
        Returns dict with duration, width, height, codec, size, has_audio.
        """
        if not file_path.exists():
            raise FileNotFoundError(f"Media file not found: {file_path}")

        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration,size,bit_rate:stream=codec_type,codec_name,width,height,duration",
            "-of", "json",
            str(file_path),
        ]

        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0:
                raise ValueError(f"FFprobe inspection failed: {proc.stderr.strip()}")

            data = json.loads(proc.stdout)
            fmt = data.get("format", {})
            streams = data.get("streams", [])

            duration = float(fmt.get("duration", 0.0))
            size_bytes = int(fmt.get("size", file_path.stat().st_size))

            has_video = False
            has_audio = False
            width = 0
            height = 0
            video_codec = ""

            for s in streams:
                codec_type = s.get("codec_type")
                if codec_type == "video" and not has_video:
                    has_video = True
                    width = int(s.get("width", 0))
                    height = int(s.get("height", 0))
                    video_codec = s.get("codec_name", "")
                    if duration <= 0 and s.get("duration"):
                        duration = float(s["duration"])
                elif codec_type == "audio":
                    has_audio = True

            if not has_video:
                raise ValueError("File does not contain a valid video stream.")

            return {
                "duration": duration,
                "size_bytes": size_bytes,
                "width": width,
                "height": height,
                "video_codec": video_codec,
                "has_audio": has_audio,
            }

        except subprocess.TimeoutExpired:
            raise TimeoutError("FFprobe timed out while reading video metadata.")
        except json.JSONDecodeError:
            raise ValueError("Invalid FFprobe output format.")

    @classmethod
    def validate_video_file(cls, file_path: Path) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Validates file size, duration, and stream integrity against configured limits.
        Returns (is_valid, error_reason, metadata_dict).
        """
        try:
            meta = cls.inspect_video(file_path)
            duration = meta.get("duration", 0.0)
            size_mb = meta.get("size_bytes", 0) / (1024 * 1024)

            if duration < 5.0:
                return False, f"Video is too short ({duration:.1f}s). Minimum length is 5 seconds.", meta

            if duration > settings.MAX_VIDEO_DURATION_SECONDS:
                max_min = settings.MAX_VIDEO_DURATION_SECONDS // 60
                return (
                    False,
                    f"Video duration ({duration/60:.1f} mins) exceeds maximum allowed {max_min} minutes.",
                    meta,
                )

            if size_mb > settings.MAX_FILE_SIZE_MB:
                return (
                    False,
                    f"Video file size ({size_mb:.1f} MB) exceeds maximum allowed {settings.MAX_FILE_SIZE_MB} MB.",
                    meta,
                )

            if not meta.get("has_audio"):
                logger.warning(f"Video {file_path.name} does not contain an audio track.")

            return True, "", meta

        except Exception as e:
            return False, f"Video inspection failed: {str(e)}", {}
