from __future__ import annotations

import contextlib
import logging

from aiogram import F, Router, types
from aiogram.utils.chat_action import ChatActionSender
from openai import RateLimitError

from app.keyboards.forward import (
    FORWARD_ANALYZE_CALLBACK,
    FORWARD_CANCEL_CALLBACK,
)
from app.services.assistant_service import AssistantService
from app.services.forward_buffer_service import ForwardBufferService
from app.utils.telegram import (
    answer_long,
    build_user_context,
    format_rate_limit_message,
)

logger = logging.getLogger(__name__)

router = Router(name="callbacks")

_DEFAULT_FORWARD_ANALYZE_PROMPT = (
    "Разбери эти пересланные сообщения (включая вложенные скриншоты/фото, если есть): "
    "кратко передай суть, контекст и ключевые выводы."
)


@router.callback_query(F.data == FORWARD_ANALYZE_CALLBACK)
async def analyze_forwarded_callback(
    call: types.CallbackQuery,
    assistant_service: AssistantService,
    forward_buffer: ForwardBufferService,
) -> None:
    popped = forward_buffer.pop_pending(call.from_user.id)
    msg = call.message
    if popped is None:
        await call.answer("Пересланные сообщения уже неактуальны.", show_alert=False)
        if isinstance(msg, types.Message):
            with contextlib.suppress(Exception):
                await msg.edit_reply_markup(reply_markup=None)
        return

    await call.answer("Разбираю...")

    if not isinstance(msg, types.Message):
        return

    with contextlib.suppress(Exception):
        await msg.edit_text("🧠 Разбираю пересланные сообщения...", reply_markup=None)

    user_context = build_user_context(call.from_user, msg.chat, input_mode="text")

    try:
        if msg.bot is not None:
            async with ChatActionSender.typing(bot=msg.bot, chat_id=msg.chat.id):
                reply = await assistant_service.generate_reply(
                    _DEFAULT_FORWARD_ANALYZE_PROMPT,
                    user_id=call.from_user.id,
                    user_context=user_context,
                    extra_context=popped.text,
                    images=popped.images or None,
                )
        else:
            reply = await assistant_service.generate_reply(
                _DEFAULT_FORWARD_ANALYZE_PROMPT,
                user_id=call.from_user.id,
                user_context=user_context,
                extra_context=popped.text,
                images=popped.images or None,
            )
    except RateLimitError as exc:
        logger.warning("Rate limit reached analyzing forwarded messages: %s", exc)
        await msg.answer(format_rate_limit_message(exc), parse_mode=None)
        return
    except Exception:
        logger.exception("Failed to analyze forwarded messages")
        await msg.answer(
            "Не удалось разобрать пересланные сообщения. Попробуй позже.",
            parse_mode=None,
        )
        return

    await answer_long(msg, reply.text)


@router.callback_query(F.data == FORWARD_CANCEL_CALLBACK)
async def cancel_forwarded_callback(
    call: types.CallbackQuery,
    forward_buffer: ForwardBufferService,
) -> None:
    forward_buffer.clear(call.from_user.id)
    await call.answer("Сброшено")
    if isinstance(call.message, types.Message):
        with contextlib.suppress(Exception):
            await call.message.edit_text(
                "Пересланные сообщения сброшены.",
                reply_markup=None,
            )
