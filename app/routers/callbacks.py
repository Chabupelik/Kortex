from __future__ import annotations

from aiogram import F, Router, types

from app.keyboards.forward import (
    FORWARD_ANALYZE_CALLBACK,
    FORWARD_CANCEL_CALLBACK,
)
from app.services.chat_service import ChatService

router = Router(name="callbacks")


@router.callback_query(F.data == FORWARD_ANALYZE_CALLBACK)
async def analyze_forwarded_callback(
    call: types.CallbackQuery,
    chat_service: ChatService,
) -> None:
    await chat_service.analyze_forwarded_callback(call)


@router.callback_query(F.data == FORWARD_CANCEL_CALLBACK)
async def cancel_forwarded_callback(
    call: types.CallbackQuery,
    chat_service: ChatService,
) -> None:
    await chat_service.cancel_forwarded_callback(call)
