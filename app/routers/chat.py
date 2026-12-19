from __future__ import annotations

from aiogram import F, Router, flags, types

from app.filters import HasUserFilter
from app.services.chat_service import ChatService

router = Router(name="assistant_chat")
router.message.filter(HasUserFilter())


@router.message(F.forward_origin)
@flags.skip_typing
async def handle_forwarded_message(
    message: types.Message,
    user: types.User,
    chat_service: ChatService,
) -> None:
    await chat_service.enqueue_forwarded_message(message, user)


@router.message(F.voice)
async def handle_voice_message(
    message: types.Message,
    user: types.User,
    chat_service: ChatService,
) -> None:
    await chat_service.process_voice(message, user)


@router.message(F.photo)
async def handle_photo_message(
    message: types.Message,
    user: types.User,
    chat_service: ChatService,
) -> None:
    await chat_service.process_photo(message, user)


@router.message(F.document)
async def handle_document_message(
    message: types.Message,
    user: types.User,
    chat_service: ChatService,
) -> None:
    await chat_service.process_document(message, user)


@router.message(F.text & ~F.text.startswith("/"))
async def handle_text_message(
    message: types.Message,
    user: types.User,
    chat_service: ChatService,
) -> None:
    await chat_service.process_text(message, user)
