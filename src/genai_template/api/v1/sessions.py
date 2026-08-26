"""Session/conversation management endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from genai_template.api.deps import CurrentUser, User
from genai_template.containers import ApplicationContainer
from genai_template.memory.conversation_repo import ConversationRepo
from genai_template.persistence.models import Conversation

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


async def _get_owned_conversation(
    repo: ConversationRepo, session_id: uuid.UUID, user: User
) -> Conversation:
    """Fetch a conversation, enforcing that it belongs to the requesting user.

    Returns 404 (not 403) for both "doesn't exist" and "belongs to someone else" —
    a 403 would confirm the ID exists, letting a caller enumerate other users' IDs.
    """
    conversation = await repo.get_conversation(session_id)
    if not conversation or conversation.user_id != user.id:
        raise HTTPException(status_code=404, detail="Session not found")
    return conversation


# ─── Endpoints ───────────────────────────────────────────────────────────────


@router.get("/{session_id}", response_model=SessionResponse)
async def get_session(
    session_id: uuid.UUID,
    user: CurrentUser,
    repo: ConversationRepo = Depends(get_conversation_repo),
) -> SessionResponse:
    """Get a conversation session by ID."""
    conversation = await _get_owned_conversation(repo, session_id, user)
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
    await _get_owned_conversation(repo, session_id, user)
    await repo.delete_conversation(session_id)


@router.get("/{session_id}/messages", response_model=list[MessageResponse])
async def get_session_messages(
    session_id: uuid.UUID,
    user: CurrentUser,
    repo: ConversationRepo = Depends(get_conversation_repo),
) -> list[MessageResponse]:
    """Get all messages in a conversation."""
    await _get_owned_conversation(repo, session_id, user)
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
