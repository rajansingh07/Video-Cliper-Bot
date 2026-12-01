"""Ensures user record exists and attaches user entity to handler context."""
from typing import Any, Awaitable, Callable, Dict
from aiogram import BaseMiddleware
from aiogram.types import TelegramObject, User as TgUser

from database.repository import JobRepository

class AuthMiddleware(BaseMiddleware):
    def __init__(self, repo: JobRepository):
        super().__init__()
        self.repo = repo

    async def __call__(
        self,
        handler: Callable[[TelegramObject, Dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: Dict[str, Any],
    ) -> Any:
        tg_user: TgUser = data.get("event_from_user")
        if tg_user:
            user = await self.repo.get_or_create_user(
                user_id=tg_user.id,
                username=tg_user.username,
                first_name=tg_user.first_name,
            )
            data["db_user"] = user
        data["repo"] = self.repo
        return await handler(event, data)

