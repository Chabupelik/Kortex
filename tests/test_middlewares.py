from __future__ import annotations

from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

from aiogram import Bot, types

from app.middlewares.access import AccessMiddleware
from app.middlewares.typing import TypingMiddleware


async def test_access_middleware_allows_whitelisted_user() -> None:
    mw = AccessMiddleware([101, 202])
    handler = AsyncMock(return_value="ok")
    event = cast(
        types.TelegramObject,
        SimpleNamespace(from_user=SimpleNamespace(id=101, is_bot=False)),
    )

    result = await mw(handler, event, {})

    assert result == "ok"
    handler.assert_awaited_once()


async def test_access_middleware_blocks_unauthorized_and_empty_allowlist() -> None:
    mw = AccessMiddleware([101])
    handler = AsyncMock()
    unauthorized = cast(
        types.TelegramObject,
        SimpleNamespace(
            from_user=SimpleNamespace(id=999, is_bot=False, username="stranger")
        ),
    )
    bot_user = cast(
        types.TelegramObject,
        SimpleNamespace(
            from_user=SimpleNamespace(id=101, is_bot=True, username="somebot")
        ),
    )

    assert await mw(handler, unauthorized, {}) is None
    assert await mw(handler, bot_user, {}) is None
    handler.assert_not_called()

    empty_mw = AccessMiddleware([])
    allowed_looking = cast(
        types.TelegramObject,
        SimpleNamespace(
            from_user=SimpleNamespace(id=101, is_bot=False, username="owner")
        ),
    )
    assert await empty_mw(handler, allowed_looking, {}) is None


async def test_access_middleware_answers_unauthorized_callback() -> None:
    mw = AccessMiddleware([101])
    handler = AsyncMock()
    call = MagicMock(spec=types.CallbackQuery)
    call.from_user = SimpleNamespace(id=999, is_bot=False, username="stranger")
    call.answer = AsyncMock()

    assert await mw(handler, call, {}) is None
    call.answer.assert_awaited_once_with("Доступ запрещён", show_alert=True)
    handler.assert_not_called()


async def test_typing_middleware_respects_skip_flag() -> None:
    mw = TypingMiddleware()
    handler = AsyncMock(return_value="done")

    msg = MagicMock(spec=types.Message)
    msg.chat = SimpleNamespace(id=12345)
    msg.bot = MagicMock(spec=Bot)

    with patch("app.middlewares.typing.ChatActionSender.typing") as mock_typing:
        mock_cm = AsyncMock()
        mock_typing.return_value = mock_cm

        res = await mw(handler, msg, {})
        assert res == "done"
        mock_typing.assert_called_once_with(bot=msg.bot, chat_id=12345)

        mock_typing.reset_mock()
        res_skipped = await mw(
            handler, msg, {"handler": SimpleNamespace(flags={"skip_typing": True})}
        )
        assert res_skipped == "done"
        mock_typing.assert_not_called()
