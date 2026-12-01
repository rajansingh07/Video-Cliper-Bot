"""Formatted message templates for the Telegram bot interface."""
from typing import Any, Dict, List

WELCOME_MESSAGE = """👋 <b>Welcome to AI Multi-Modal Video Clipper Bot!</b>

Automatically cuts the <b>best viral short-form clips</b> (TikTok, Reels, Shorts) from any video:
🎙️ <i>Podcasts & Interviews</i> • 🎓 <i>Lectures & Tutorials</i> • 🎮 <i>Gaming & Livestreams</i> • 🎵 <i>Music & Montages</i>

⚡ <b>Advanced Multi-Modal Engine:</b>
• 🧠 <b>Smart Router:</b> Automatically detects content type & picks optimal clipping algorithm
• 📊 <b>Multi-Signal Fusion:</b> Audio RMS, spectral flux, speech VAD, motion & scene cuts
• 🎯 <b>LLM Reranking:</b> Curates viral hooks & trims leading filler words
• 📱 <b>9:16 Vertical Video:</b> Blurred background or center crop layout
• 💬 <b>Synchronized Subtitles:</b> Word-level animated subtitles

🚀 <b>How to Use:</b>
1. <b>Send a Video file</b> or <b>Send a Link</b> (YouTube, TikTok, Twitter/X, Instagram, Vimeo).
2. Optional: Send retention timeline JSON for precision audience retention clipping.

Use /settings to configure output resolution, clip lengths, and layout!
"""

HELP_MESSAGE = """📖 <b>Multi-Modal Video Clipper - Help & Guide</b>

<b>Available Commands:</b>
/start - Welcome message and instructions
/help - This help manual
/settings - Configure clip length, layout, and subtitles
/status - Check progress of your current active job
/cancel - Cancel your running video processing job
/quality - Select 720p or 1080p output quality

<b>How Multi-Modal Routing Works:</b>
• <b>Speech Story:</b> Optimized for podcasts, interviews, and talking heads (focuses on hooks & narrative).
• <b>Action Audio:</b> Optimized for gaming & livestreams (focuses on motion bursts & audio peaks).
• <b>Tutorial Steps:</b> Optimized for walkthroughs (focuses on step transitions & instructional pacing).
• <b>Visual Music:</b> Optimized for music videos (focuses on beat drops & rhythmic cuts).
• <b>Ensemble:</b> Fuses all signals when content mixes multiple formats.
"""

def render_progress_bar(percent: int, length: int = 10) -> str:
    clamped = max(0, min(100, percent))
    filled = int(round(length * clamped / 100))
    bar = "█" * filled + "░" * (length - filled)
    return f"[{bar}] {clamped}%"

def format_job_status(
    job_id: str,
    status: str,
    percent: int,
    stage_text: str,
    source_title: str = "Video",
) -> str:
    bar = render_progress_bar(percent)
    return (
        f"🎬 <b>Processing Job:</b> <code>{job_id[:8]}</code>\n"
        f"📌 <b>Title:</b> {source_title}\n"
        f"📊 <b>Status:</b> {status.upper()}\n"
        f"⏳ <b>Progress:</b> {bar}\n"
        f"🔄 <b>Stage:</b> {stage_text}\n\n"
        f"<i>Analyzing audio, motion, speech, and virality signals...</i>"
    )

def format_clip_caption(
    clip_index: int,
    total_clips: int,
    title: str,
    start_time: float,
    end_time: float,
    duration: float,
    score: float,
    detected_mode: str,
    reason: str,
) -> str:
    mode_str = detected_mode.replace("_", " ").title()
    score_pct = int(score * 100) if score <= 1.0 else int(score)
    return (
        f"✨ <b>Clip {clip_index}/{total_clips}: {title}</b>\n\n"
        f"⏱️ <b>Timestamp:</b> <code>{start_time:.1f}s - {end_time:.1f}s</code> ({duration:.1f}s)\n"
        f"🤖 <b>Detected Mode:</b> <i>{mode_str}</i>\n"
        f"📊 <b>Virality Score:</b> {score_pct}/100\n"
        f"💡 <b>Insight:</b> {reason}\n\n"
        f"#Shorts #Reels #TikTok"
    )

def format_settings_text(settings: Dict[str, Any]) -> str:
    subs = "Enabled ✅" if settings.get("subtitles_enabled") else "Disabled ❌"
    return (
        f"⚙️ <b>Your Video Clipper Settings:</b>\n\n"
        f"⏱️ <b>Clip Duration:</b> {settings.get('clip_duration', 30)} seconds\n"
        f"🔢 <b>Clip Count:</b> {settings.get('clip_count', 3)} clips\n"
        f"📐 <b>Aspect Ratio:</b> {settings.get('aspect_ratio', '9:16')}\n"
        f"🖼️ <b>Crop Mode:</b> {settings.get('crop_mode', 'blurred_background').replace('_', ' ').title()}\n"
        f"💬 <b>Subtitles:</b> {subs}\n"
        f"🎨 <b>Subtitle Style:</b> {settings.get('subtitle_style', 'yellow_highlight').replace('_', ' ').title()}\n"
        f"📺 <b>Resolution:</b> {settings.get('resolution', 720)}p\n\n"
        f"<i>Tap the buttons below to change your preferences:</i>"
    )
