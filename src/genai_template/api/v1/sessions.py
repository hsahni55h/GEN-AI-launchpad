"""Session (conversation) endpoints: list, read and delete your conversations.

A "session" here is one conversation with the assistant. Every endpoint only
works on the caller's own conversations; someone else's conversation looks
exactly like one that does not exist (404).

    GET    /sessions                    your conversations, newest first
    GET    /sessions/{id}               one conversation
    GET    /sessions/{id}/messages      its messages, oldest first
    DELETE /sessions/{id}               delete it and its messages

Messages that were folded into a summary (see summarize_if_needed() in
memory/manager.py) are never deleted. The messages endpoint still returns
them, with "archived": true, so a UI can show the full chat or hide them.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from genai_template.api.deps import CurrentUser, User
from genai_template.containers import ApplicationContainer
from genai_template.memory.conversation_repo import ConversationRepo
from genai_template.persistence.models import Conversation

router = APIRouter(prefix="/sessions", tags=["sessions"])


# ─── Response Models ─────────────────────────────────────────────────────────
class SessionResponse(BaseModel):
    """Conversation session summary.

    updated_at is the time of the latest message. metadata is what the chat
    requests sent in their "metadata" field, merged over all turns.
    """

    id: uuid.UUID
    user_id: str
    title: str | None
    created_at: str
    updated_at: str
    metadata: dict[str, object] | None = None


class MessageResponse(BaseModel):
    """A single message in a conversation.

    archived is True for an old message that a summary now stands in for;
    the model no longer sees it, but it is kept and shown here.
    """

    id: uuid.UUID
    role: str
    content: str
    created_at: str
    archived: bool = False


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


def _to_response(conversation: Conversation) -> SessionResponse:
    """Turn a database Conversation into the API's SessionResponse."""
    return SessionResponse(
        id=conversation.id,
        user_id=conversation.user_id,
        title=conversation.title,
        created_at=str(conversation.created_at),
        updated_at=str(conversation.updated_at),
        metadata=conversation.metadata_,
    )


# ─── Endpoints ───────────────────────────────────────────────────────────────
@router.get("", response_model=list[SessionResponse])
async def list_sessions(
    user: CurrentUser,
    limit: int = Query(default=20, ge=1, le=100, description="How many to return"),
    offset: int = Query(default=0, ge=0, description="How many to skip, for paging"),
    repo: ConversationRepo = Depends(get_conversation_repo),
) -> list[SessionResponse]:
    """List the caller's own conversations, most recently updated first.

    Page through them with limit and offset, e.g. ?limit=20&offset=20 for
    the second page. Messages are not included; get them per conversation.
    """
    conversations = await repo.get_conversations_for_user(user.id, limit=limit, offset=offset)
    return [_to_response(c) for c in conversations]


@router.get("/{session_id}", response_model=SessionResponse)
async def get_session(
    session_id: uuid.UUID,
    user: CurrentUser,
    repo: ConversationRepo = Depends(get_conversation_repo),
) -> SessionResponse:
    """Get a conversation session by ID."""
    conversation = await _get_owned_conversation(repo, session_id, user)
    return _to_response(conversation)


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
    """Get the messages of a conversation (the newest 50, oldest first).

    Archived messages are included and marked with "archived": true.
    """
    await _get_owned_conversation(repo, session_id, user)
    messages = await repo.get_messages(session_id, include_archived=True)
    return [
        MessageResponse(
            id=msg.id,
            role=msg.role,
            content=msg.content,
            created_at=str(msg.created_at),
            archived=msg.archived,
        )
        for msg in messages
    ]
