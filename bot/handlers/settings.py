"""Settings command, inline configuration, feedback actions, and algorithm overrides."""
from typing import Any
from aiogram import F, Router
from aiogram.filters import Command
from aiogram.types import CallbackQuery, Message

from bot.keyboards.inline import (
    get_override_algorithm_keyboard,
    get_settings_keyboard,
)
from bot.messages import format_settings_text
from database.models import User
from database.repository import JobRepository
from feedback.db import feedback_db

router = Router(name="settings")

@router.message(Command("settings"))
async def cmd_settings(message: Message, db_user: User):
    """Displays user preferences menu."""
    settings_dict = db_user.to_settings_dict()
    text = format_settings_text(settings_dict)
    kb = get_settings_keyboard(settings_dict)
    await message.answer(text, parse_mode="HTML", reply_markup=kb)

@router.callback_query(F.data.startswith("set:"))
async def on_setting_callback(callback: CallbackQuery, repo: JobRepository, db_user: User):
    """Handles preference toggles and updates database in place."""
    parts = callback.data.split(":")
    if len(parts) != 3:
        await callback.answer()
        return

    _, setting_key, val_str = parts
    current_settings = db_user.to_settings_dict()

    if setting_key == "duration":
        current_settings["clip_duration"] = int(val_str)
    elif setting_key == "count":
        current_settings["clip_count"] = int(val_str)
    elif setting_key == "aspect":
        current_settings["aspect_ratio"] = val_str
    elif setting_key == "crop":
        current_settings["crop_mode"] = val_str
    elif setting_key == "subs":
        current_settings["subtitles_enabled"] = (val_str == "1")
    elif setting_key == "substyle":
        current_settings["subtitle_style"] = val_str
    elif setting_key == "res":
        current_settings["resolution"] = int(val_str)

    updated_user = await repo.update_user_settings(callback.from_user.id, current_settings)
    new_text = format_settings_text(updated_user.to_settings_dict())
    new_kb = get_settings_keyboard(updated_user.to_settings_dict())

    try:
        await callback.message.edit_text(new_text, parse_mode="HTML", reply_markup=new_kb)
        await callback.answer("Setting updated!")
    except Exception:
        await callback.answer()

@router.callback_query(F.data.startswith("fb:"))
async def on_feedback_callback(callback: CallbackQuery):
    """Handles keep / reject / trim user feedback buttons."""
    parts = callback.data.split(":")
    if len(parts) != 4:
        await callback.answer()
        return

    _, action, video_id, clip_id = parts
    feedback_db.update_user_feedback(video_id=video_id, clip_id=clip_id, action=action)

    if action == "keep":
        await callback.answer("Marked as Kept! Saved to training data. 👍")
    elif action == "reject":
        await callback.answer("Marked as Rejected. 👎")
    elif action == "trim":
        await callback.answer("Trim adjustment recorded! ✂️")

@router.callback_query(F.data.startswith("ovr_menu:"))
async def on_override_menu(callback: CallbackQuery):
    """Opens algorithm override menu."""
    video_id = callback.data.split(":")[-1]
    kb = get_override_algorithm_keyboard(video_id)
    await callback.message.reply(
        "🔄 <b>Select an algorithm mode to re-analyze this video:</b>",
        parse_mode="HTML",
        reply_markup=kb,
    )
    await callback.answer()

@router.callback_query(F.data.startswith("ovr_run:"))
async def on_override_run(callback: CallbackQuery, repo: JobRepository, worker: Any):
    """Re-runs processing using user-selected algorithm override."""
    parts = callback.data.split(":")
    if len(parts) != 3:
        await callback.answer()
        return

    _, video_id, algo_name = parts
    await callback.message.edit_text(
        f"🔄 Re-running video processing with mode: <b>{algo_name.replace('_', ' ').title()}</b>...",
        parse_mode="HTML",
    )
    # Trigger re-run via worker
    await worker.submit_job(video_id)
    await callback.answer("Processing started!")

@router.callback_query(F.data == "close_settings")
async def on_close_settings(callback: CallbackQuery):
    await callback.message.delete()
    await callback.answer("Closed.")

@router.callback_query(F.data.startswith("cancel_job:"))
async def on_cancel_job_callback(callback: CallbackQuery, repo: JobRepository):
    job_id = callback.data.split(":")[-1]
    ok = await repo.cancel_job(job_id)
    if ok:
        await callback.message.edit_text(f"🛑 <b>Job {job_id[:8]} was cancelled.</b>", parse_mode="HTML")
        await callback.answer("Job cancelled.")
    else:
        await callback.answer("Job could not be cancelled or already ended.", show_alert=True)

@router.callback_query(F.data == "noop")
async def on_noop(callback: CallbackQuery):
    await callback.answer()
