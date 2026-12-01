"""Standard Telegram bot command handlers."""
from aiogram import Router
from aiogram.filters import Command
from aiogram.types import Message

from backend.config import settings
from bot.keyboards.inline import get_job_cancel_keyboard, get_quality_keyboard
from bot.messages import HELP_MESSAGE, WELCOME_MESSAGE, format_job_status
from database.models import User
from database.repository import JobRepository

router = Router(name="commands")

@router.message(Command("start"))
async def cmd_start(message: Message, db_user: User):
    """Sends welcome message and instructions."""
    text = WELCOME_MESSAGE
    user_id = message.from_user.id
    username = message.from_user.username
    if settings.is_admin(user_id, username):
        admin_handle = f"@{username}" if username else str(user_id)
        text += (
            f"\n\n👑 <b>Administrator Mode Active</b> (<code>{admin_handle}</code>)\n"
            f"• Daily Job Limits: <b>Unlimited</b>\n"
            f"• Cooldown: <b>0s (Instant)</b>\n"
            f"• Max Duration: <b>120 min</b> | Max Size: <b>2,000 MB</b>"
        )
    await message.answer(text, parse_mode="HTML")

@router.message(Command("help"))
async def cmd_help(message: Message):
    """Displays help manual and command reference."""
    await message.answer(HELP_MESSAGE, parse_mode="HTML")

@router.message(Command("status"))
async def cmd_status(message: Message, repo: JobRepository):
    """Reports status of the user's active processing job."""
    job = await repo.get_active_job_for_user(message.from_user.id)
    if not job:
        await message.answer(
            "ℹ️ <b>You have no active video processing jobs.</b>\n\n"
            "Send a video file or link to create one!",
            parse_mode="HTML",
        )
        return

    text = format_job_status(
        job_id=job.id,
        status=job.status,
        percent=job.progress_percent,
        stage_text=job.current_stage,
        source_title=job.source_title or "Video",
    )
    await message.answer(
        text,
        parse_mode="HTML",
        reply_markup=get_job_cancel_keyboard(job.id),
    )

@router.message(Command("cancel"))
async def cmd_cancel(message: Message, repo: JobRepository):
    """Cancels the user's current running job."""
    job = await repo.get_active_job_for_user(message.from_user.id)
    if not job:
        await message.answer("ℹ️ No active job found to cancel.")
        return

    success = await repo.cancel_job(job.id)
    if success:
        await message.answer(f"🛑 <b>Job {job.id[:8]} has been cancelled.</b>", parse_mode="HTML")
    else:
        await message.answer("⚠️ Could not cancel job (it may have already completed or failed).")

@router.message(Command("quality"))
async def cmd_quality(message: Message, db_user: User):
    """Configures output resolution."""
    cur_res = db_user.resolution or 720
    await message.answer(
        "📺 <b>Select Video Output Resolution:</b>\n\n"
        "• <b>720p HD:</b> Recommended! Fast rendering, low RAM & credit usage, ideal for mobile.\n"
        "• <b>1080p Full HD:</b> Sharper quality, but takes more processing time.",
        parse_mode="HTML",
        reply_markup=get_quality_keyboard(cur_res),
    )

@router.message(Command("admin"))
async def cmd_admin(message: Message):
    """Admin dashboard showing elevated privileges and system limits."""
    user_id = message.from_user.id
    username = message.from_user.username
    if not settings.is_admin(user_id, username):
        await message.answer("⛔ <i>Access denied. This command is restricted to administrators.</i>", parse_mode="HTML")
        return

    admin_handle = f"@{username}" if username else str(user_id)
    limits = settings.get_user_limits(user_id, username)

    text = (
        f"👑 <b>Admin Dashboard & Privileges</b>\n\n"
        f"• <b>Admin Account:</b> <code>{admin_handle}</code>\n"
        f"• <b>Daily Jobs Quota:</b> <b>Unlimited</b> ({limits['max_daily_jobs']} jobs/day)\n"
        f"• <b>Rate Limit Cooldown:</b> <b>0s (Instant)</b>\n"
        f"• <b>Max Video Duration:</b> <b>{limits['max_video_duration_seconds'] // 60} minutes</b> (2 hours)\n"
        f"• <b>Max File Size:</b> <b>{limits['max_file_size_mb']} MB</b> (2.0 GB)\n"
        f"• <b>Active Job Concurrent Limit:</b> <b>Bypassed</b>\n\n"
        f"<i>All system limits are lifted for your account.</i>"
    )
    await message.answer(text, parse_mode="HTML")

