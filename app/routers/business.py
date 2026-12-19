from __future__ import annotations

from aiogram import Router, types

from app.filters import ValidBusinessMessageFilter
from app.services.business_chat_service import BusinessChatService

router = Router(name="business_chat")


@router.business_connection()
async def handle_business_connection(
    event: types.BusinessConnection,
    business_chat_service: BusinessChatService,
) -> None:
    await business_chat_service.handle_connection(event)


@router.business_message(ValidBusinessMessageFilter())
async def handle_business_message(
    message: types.Message,
    user: types.User,
    conn_id: str,
    business_chat_service: BusinessChatService,
) -> None:
    await business_chat_service.handle_message(message, user, conn_id)


@router.edited_business_message()
async def handle_edited_business_message(
    message: types.Message,
    business_chat_service: BusinessChatService,
) -> None:
    await business_chat_service.handle_edited_message(message)


@router.deleted_business_messages()
async def handle_deleted_business_messages(
    event: types.BusinessMessagesDeleted,
    business_chat_service: BusinessChatService,
) -> None:
    await business_chat_service.handle_deleted_messages(event)
