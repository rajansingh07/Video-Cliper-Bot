"""Inline keyboards for interactive configuration, feedback, and algorithm overrides."""
from typing import Any, Dict
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

def get_settings_keyboard(current_settings: Dict[str, Any]) -> InlineKeyboardMarkup:
    """Builds interactive inline keyboard reflecting active user preferences."""
    cur_dur = int(current_settings.get("clip_duration", 30))
    cur_count = int(current_settings.get("clip_count", 3))
    cur_aspect = current_settings.get("aspect_ratio", "9:16")
    cur_crop = current_settings.get("crop_mode", "blurred_background")
    cur_subs = bool(current_settings.get("subtitles_enabled", True))
    cur_style = current_settings.get("subtitle_style", "yellow_highlight")
    cur_res = int(current_settings.get("resolution", 720))

    def mark(cond: bool, text: str) -> str:
        return f"• {text} •" if cond else text

    buttons = [
        # Duration row
        [
            InlineKeyboardButton(text="⏱️ Duration:", callback_data="noop"),
            InlineKeyboardButton(text=mark(cur_dur == 15, "15s"), callback_data="set:duration:15"),
            InlineKeyboardButton(text=mark(cur_dur == 30, "30s"), callback_data="set:duration:30"),
            InlineKeyboardButton(text=mark(cur_dur == 60, "60s"), callback_data="set:duration:60"),
        ],
        # Count row
        [
            InlineKeyboardButton(text="🔢 Count:", callback_data="noop"),
            InlineKeyboardButton(text=mark(cur_count == 3, "3"), callback_data="set:count:3"),
            InlineKeyboardButton(text=mark(cur_count == 5, "5"), callback_data="set:count:5"),
            InlineKeyboardButton(text=mark(cur_count == 10, "10"), callback_data="set:count:10"),
        ],
        # Aspect Ratio row
        [
            InlineKeyboardButton(text=mark(cur_aspect == "9:16", "📱 9:16 Vertical"), callback_data="set:aspect:9:16"),
            InlineKeyboardButton(text=mark(cur_aspect == "1:1", "⏹️ 1:1 Square"), callback_data="set:aspect:1:1"),
            InlineKeyboardButton(text=mark(cur_aspect == "16:9", "📺 16:9"), callback_data="set:aspect:16:9"),
        ],
        # Crop Mode row
        [
            InlineKeyboardButton(text=mark(cur_crop == "blurred_background", "🌫️ Blurred BG"), callback_data="set:crop:blurred_background"),
            InlineKeyboardButton(text=mark(cur_crop == "center_crop", "✂️ Center Crop"), callback_data="set:crop:center_crop"),
        ],
        # Subtitle Toggle & Resolution
        [
            InlineKeyboardButton(
                text="💬 Subs: " + ("ON ✅" if cur_subs else "OFF ❌"),
                callback_data=f"set:subs:{'0' if cur_subs else '1'}",
            ),
            InlineKeyboardButton(
                text=mark(cur_res == 720, "720p") if cur_res == 720 else mark(cur_res == 1080, "1080p"),
                callback_data=f"set:res:{'1080' if cur_res == 720 else '720'}",
            ),
        ],
        # Subtitle Style row
        [
            InlineKeyboardButton(text=mark(cur_style == "yellow_highlight", "🟡 Yellow"), callback_data="set:substyle:yellow_highlight"),
            InlineKeyboardButton(text=mark(cur_style == "clean_white", "⚪ White"), callback_data="set:substyle:clean_white"),
            InlineKeyboardButton(text=mark(cur_style == "bold_box", "⬛ Box"), callback_data="set:substyle:bold_box"),
        ],
        [
            InlineKeyboardButton(text="✅ Done", callback_data="close_settings"),
        ],
    ]
    return InlineKeyboardMarkup(inline_keyboard=buttons)

def get_clip_feedback_keyboard(video_id: str, clip_id: str, detected_mode: str) -> InlineKeyboardMarkup:
    """Returns feedback buttons (keep, reject, trim) and algorithm override button."""
    buttons = [
        [
            InlineKeyboardButton(text="👍 Keep", callback_data=f"fb:keep:{video_id}:{clip_id}"),
            InlineKeyboardButton(text="👎 Reject", callback_data=f"fb:reject:{video_id}:{clip_id}"),
            InlineKeyboardButton(text="✂️ Trim", callback_data=f"fb:trim:{video_id}:{clip_id}"),
        ],
        [
            InlineKeyboardButton(text=f"🔄 Override Mode ({detected_mode.replace('_', ' ').title()})", callback_data=f"ovr_menu:{video_id}"),
        ],
    ]
    return InlineKeyboardMarkup(inline_keyboard=buttons)

def get_override_algorithm_keyboard(video_id: str) -> InlineKeyboardMarkup:
    """Returns algorithm selection buttons for overriding router decision."""
    buttons = [
        [
            InlineKeyboardButton(text="🎙️ Speech Story", callback_data=f"ovr_run:{video_id}:speech_story"),
            InlineKeyboardButton(text="🎮 Action Audio", callback_data=f"ovr_run:{video_id}:action_audio"),
        ],
        [
            InlineKeyboardButton(text="🎓 Tutorial Steps", callback_data=f"ovr_run:{video_id}:tutorial_steps"),
            InlineKeyboardButton(text="🎵 Visual Music", callback_data=f"ovr_run:{video_id}:visual_music"),
        ],
        [
            InlineKeyboardButton(text="🌐 Ensemble", callback_data=f"ovr_run:{video_id}:ensemble"),
            InlineKeyboardButton(text="❌ Cancel", callback_data="close_settings"),
        ],
    ]
    return InlineKeyboardMarkup(inline_keyboard=buttons)

def get_job_cancel_keyboard(job_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="❌ Cancel Processing", callback_data=f"cancel_job:{job_id}")],
        ]
    )

def get_quality_keyboard(current_res: int = 720) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="• 720p HD (Fast & Stable) •" if current_res == 720 else "720p HD (Fast & Stable)",
                    callback_data="set:res:720",
                ),
            ],
            [
                InlineKeyboardButton(
                    text="• 1080p Full HD •" if current_res == 1080 else "1080p Full HD",
                    callback_data="set:res:1080",
                ),
            ],
        ]
    )
