"""Rate limiting middleware to prevent user spamming."""
import time
from typing import Any, Awaitable, Callable, Dict
from aiogram import BaseMiddleware
from aiogram.types import CallbackQuery, Message, TelegramObject

class RateLimitMiddleware(BaseMiddleware):
    def __init__(self, cooldown_seconds: float = 0.5):
        super().__init__()
        self.cooldown = cooldown_seconds
        self.last_actions: Dict[int, float] = {}

    async def __call__(
        self,
        handler: Callable[[TelegramObject, Dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: Dict[str, Any],
    ) -> Any:
        user = data.get("event_from_user")
        if user:
            now = time.time()
            last_time = self.last_actions.get(user.id, 0.0)
            if now - last_time < self.cooldown:
                if isinstance(event, CallbackQuery):
                    await event.answer("Please wait a moment...", show_alert=False)
                return
            self.last_actions[user.id] = now
        return await handler(event, data)

