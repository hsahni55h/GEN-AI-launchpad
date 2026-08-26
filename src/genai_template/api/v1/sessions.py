"""Session/conversation management endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from genai_template.api.deps import CurrentUser
from genai_template.containers import ApplicationContainer
from genai_template.memory.conversation_repo import ConversationRepo

router = APIRouter(prefix="/sessions", tags=["sessions"])


# ─── Response Models ─────────────────────────────────────────────────────────


class SessionResponse(BaseModel):
    """Conversation session summary."""

    id: uuid.UUID
    user_id: str
    title: str | None
    created_at: str
    updated_at: str


class MessageResponse(BaseModel):
    """A single message in a conversation."""

    id: uuid.UUID
    role: str
    content: str
    created_at: str


# ─── Dependency helper ───────────────────────────────────────────────────────


def get_conversation_repo(request: Request) -> ConversationRepo:
    """Resolve ConversationRepo from the single app-wide container (built once in main.py)."""
    container: ApplicationContainer = request.app.state.container
    return container.conversation_repo()


# ─── Endpoints ───────────────────────────────────────────────────────────────


@router.get("/{session_id}", response_model=SessionResponse)
async def get_session(
    session_id: uuid.UUID,
    user: CurrentUser,
    repo: ConversationRepo = Depends(get_conversation_repo),
) -> SessionResponse:
    """Get a conversation session by ID."""
    conversation = await repo.get_conversation(session_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Session not found")
    return SessionResponse(
        id=conversation.id,
        user_id=conversation.user_id,
        title=conversation.title,
        created_at=str(conversation.created_at),
        updated_at=str(conversation.updated_at),
    )


@router.delete("/{session_id}", status_code=204)
async def delete_session(
    session_id: uuid.UUID,
    user: CurrentUser,
    repo: ConversationRepo = Depends(get_conversation_repo),
) -> None:
    """Delete a conversation and all its messages."""
    deleted = await repo.delete_conversation(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")


@router.get("/{session_id}/messages", response_model=list[MessageResponse])
async def get_session_messages(
    session_id: uuid.UUID,
    user: CurrentUser,
    repo: ConversationRepo = Depends(get_conversation_repo),
) -> list[MessageResponse]:
    """Get all messages in a conversation."""
    messages = await repo.get_messages(session_id)
    return [
        MessageResponse(
            id=msg.id,
            role=msg.role,
            content=msg.content,
            created_at=str(msg.created_at),
        )
        for msg in messages
    ]
