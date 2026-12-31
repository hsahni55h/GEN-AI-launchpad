"""Chat endpoints: send a message to the agents and get an answer back.

What it is:
    Four endpoints, all under /chat (so /api/v1/chat by default):

        POST /chat              one answer from the QA agent
        POST /chat/stream       the same answer, sent piece by piece
        POST /chat/orchestrate  a router agent picks the best agent for you
        POST /chat/fan-out      several agents answer the same message at once

    An agent is an LLM with its own instructions and tools; the QA agent
    answers from the knowledge base (see agents/). Each turn is saved in a
    conversation, so you can send conversation_id to continue it.

When to use it:
    Start with POST /chat. Use /chat/stream for a chat UI that shows text as
    it arrives, /chat/orchestrate once you have more than one specialist
    agent, and /chat/fan-out to compare or check answers from several agents.

How to use it:
    POST /api/v1/chat
    Authorization: Bearer <your key>
    {"message": "What is the refund policy?"}

    The reply contains conversation_id; send it back to keep talking.

How to change it:
    The routes only check the request and call ChatService or
    OrchestrateService (services/). Change behaviour there. To add a new
    agent, follow the steps at the top of containers.py.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from sse_starlette.sse import EventSourceResponse

from genai_template.agents.orchestrator import IntentClassification
from genai_template.agents.qa_agent import QAAnswer
from genai_template.api.deps import CurrentUser, RequestId
from genai_template.containers import ApplicationContainer
from genai_template.exceptions import AppError
from genai_template.llm.errors import to_app_error
from genai_template.observability.logging import get_logger
from genai_template.services.chat_service import ChatService, StreamDelta
from genai_template.services.orchestrate_service import OrchestrateService

router = APIRouter(prefix="/chat", tags=["chat"])
logger = get_logger(__name__)


class ChatRequest(BaseModel):
    """Request body for /chat and /chat/stream."""

    # Unknown fields are an error (422), so a typo such as "session_id"
    # instead of "conversation_id" is reported instead of silently ignored.
    model_config = ConfigDict(extra="forbid")

    conversation_id: uuid.UUID | None = Field(
        default=None, description="Existing conversation ID, or None to start a new one"
    )
    message: str = Field(min_length=1, max_length=10000, description="User message")
    metadata: dict[str, object] | None = Field(
        default=None,
        description=(
            "Optional extra data, saved on the conversation. Later turns add new "
            "keys and overwrite repeated ones; keys are never removed."
        ),
    )


class ChatResponse(BaseModel):
    """Response from /chat: the conversation ID and the QA agent's answer."""

    conversation_id: uuid.UUID
    answer: QAAnswer


class OrchestrateRequest(BaseModel):
    """Request body for /chat/orchestrate.

    Same fields as ChatRequest, plus fallback_agent: the agent to use when the
    router picks an agent name that doesn't exist.
    """

    # Unknown fields are an error (422), so a typo such as "session_id"
    # instead of "conversation_id" is reported instead of silently ignored.
    model_config = ConfigDict(extra="forbid")

    conversation_id: uuid.UUID | None = Field(
        default=None, description="Existing conversation ID, or None to start a new one"
    )
    message: str = Field(min_length=1, max_length=10000, description="User message")
    metadata: dict[str, object] | None = Field(
        default=None,
        description=(
            "Optional extra data, saved on the conversation. Later turns add new "
            "keys and overwrite repeated ones; keys are never removed."
        ),
    )
    fallback_agent: str | None = Field(
        default=None,
        description=(
            "Agent name to use if the router selects an unknown intent. "
            "Recommended: set to 'qa' (your most general-purpose agent). "
            "If None and routing fails, a 502 error is returned. "
            "An unknown name here is rejected with 422."
        ),
    )


class OrchestrateResponse(BaseModel):
    """Response from /chat/orchestrate: the chosen agent, why, and its answer.

    `output` is the chosen agent's result (e.g. a QAAnswer). `routing` holds
    the router's decision and reasoning; `agent_name` is the agent that ran.
    """

    conversation_id: uuid.UUID
    routing: IntentClassification
    agent_name: str
    output: Any  # its shape depends on which agent ran (agent_name)


class FanOutRequest(BaseModel):
    """Request body for /chat/fan-out: the message and which agents get it."""

    # Unknown fields are an error (422), so a typo such as "session_id"
    # instead of "conversation_id" is reported instead of silently ignored.
    model_config = ConfigDict(extra="forbid")

    conversation_id: uuid.UUID | None = Field(
        default=None, description="Existing conversation ID, or None to start a new one"
    )
    message: str = Field(min_length=1, max_length=10000, description="User message")
    agent_names: list[str] = Field(
        min_length=1,
        description=(
            "List of agent keys to invoke in parallel. "
            "Must match keys registered in the agent registry. "
            "Example: ['qa', 'safety_checker']"
        ),
    )


class FanOutResponse(BaseModel):
    """Response from /chat/fan-out: each agent's result, and errors for any that failed."""

    conversation_id: uuid.UUID
    results: dict[str, Any]  # agent name -> its result
    errors: dict[str, str]  # agent name -> error message, only for agents that failed


def get_chat_service(request: Request) -> ChatService:
    """Return the ChatService from the app-wide container that main.py builds once.

    Using the shared container (not a new ApplicationContainer()) means the
    database engine, vector store and so on are reused across requests.
    """
    container: ApplicationContainer = request.app.state.container
    return container.chat_service()


def get_orchestrate_service(request: Request) -> OrchestrateService:
    """Return the OrchestrateService from the app-wide container."""
    container: ApplicationContainer = request.app.state.container
    return container.orchestrate_service()


@router.post("", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    user: CurrentUser,
    request_id: RequestId,
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Send a message to the QA agent and get its answer.

    Leave out conversation_id to start a new conversation; send the returned
    conversation_id to continue it. The answer includes the text, the sources
    it used (citations) and a confidence score.
    """
    conversation_id, answer = await service.chat(
        message=body.message,
        user_id=user.id,
        conversation_id=body.conversation_id,
        metadata=body.metadata,
    )
    return ChatResponse(conversation_id=conversation_id, answer=answer)


@router.post("/stream")
async def chat_stream(
    body: ChatRequest,
    user: CurrentUser,
    request_id: RequestId,
    service: ChatService = Depends(get_chat_service),
) -> EventSourceResponse:
    """Send a message to the QA agent and get the answer as it is written.

    The reply is a stream of Server-Sent Events (SSE, a standard way for a
    server to push text to a browser bit by bit). Events, in order:

    - "message": data is the next piece of the answer text.
    - "done": data is {"conversation_id": ..., "answer": ...} as JSON, sent
      after the reply has been saved.
    - "error": sent instead of "done" if the agent fails. data is
      {"error_code": ..., "detail": ...} as JSON, e.g. LLM_TIMEOUT with a
      short message. Nothing is saved for that turn.

    An unknown conversation_id, or one that belongs to another user, gets a
    plain 404 before the stream starts.
    """
    await service.ensure_owned(user.id, body.conversation_id)

    async def event_generator() -> AsyncIterator[dict[str, str]]:
        # The response has already started (status 200) by the time an error
        # can happen, so errors are reported as an SSE event, not an HTTP code.
        try:
            async for event in service.chat_stream(
                message=body.message,
                user_id=user.id,
                conversation_id=body.conversation_id,
                metadata=body.metadata,
            ):
                if isinstance(event, StreamDelta):
                    yield {"data": event.text}
                else:
                    done = {"conversation_id": str(event.conversation_id), "answer": event.answer}
                    yield {"event": "done", "data": json.dumps(done)}
        except Exception as exc:
            # Log the real error, but send the client only our own short app
            # error messages; other error text may leak internal details.
            logger.exception("Chat stream failed", request_id=request_id)
            app_error = exc if isinstance(exc, AppError) else to_app_error(exc)
            error = {
                "error_code": app_error.error_code if app_error else "INTERNAL_ERROR",
                "detail": str(app_error) if app_error else "The answer could not be generated.",
            }
            yield {"event": "error", "data": json.dumps(error)}

    return EventSourceResponse(event_generator())


@router.post("/orchestrate", response_model=OrchestrateResponse)
async def chat_orchestrate(
    body: OrchestrateRequest,
    user: CurrentUser,
    request_id: RequestId,
    service: OrchestrateService = Depends(get_orchestrate_service),
) -> OrchestrateResponse:
    """Let a router agent pick the best agent for the message, then run it.

    The router reads the message, decides what the user wants (the intent)
    and passes it to the matching agent. The response says which agent ran,
    why, and how sure the router was.

    Use this instead of /chat when you have several agents for different
    jobs, or need to record which agent handled each request.

    If the router picks an agent that doesn't exist, fallback_agent is used;
    without one, you get a 502 error.

    Example response:
        {
          "conversation_id": "...",
          "routing": {
            "intent": "product question",
            "delegate_to": "qa",
            "confidence": 0.92,
            "reasoning": "User is asking about product features."
          },
          "agent_name": "qa",
          "output": { "answer": "...", "citations": [...], "confidence": 0.85 }
        }
    """
    conversation_id, result = await service.chat(
        message=body.message,
        user_id=user.id,
        conversation_id=body.conversation_id,
        fallback_agent=body.fallback_agent,
        metadata=body.metadata,
    )
    return OrchestrateResponse(
        conversation_id=conversation_id,
        routing=result.routing,
        agent_name=result.agent_name,
        output=result.output,
    )


@router.post("/fan-out", response_model=FanOutResponse)
async def chat_fan_out(
    body: FanOutRequest,
    user: CurrentUser,
    request_id: RequestId,
    service: OrchestrateService = Depends(get_orchestrate_service),
) -> FanOutResponse:
    """Send the same message to several agents at once and get all their results.

    The agents run at the same time. If one fails, its error goes in `errors`
    and the others still return their results in `results`.

    Use it to compare answers, or to run a main agent next to a checker agent.
    The template ships with one agent, "qa"; "compliance_checker" below is an
    example of an agent you could add.

    Example request:
        {
          "message": "Summarise our refund policy",
          "agent_names": ["qa", "compliance_checker"]
        }

    Example response:
        {
          "conversation_id": "...",
          "results": {
            "qa": { "answer": "...", "citations": [...], "confidence": 0.9 },
            "compliance_checker": { "compliant": true, "notes": "..." }
          },
          "errors": {}
        }
    """
    conversation_id, fan_result = await service.fan_out(
        message=body.message,
        user_id=user.id,
        agent_names=body.agent_names,
        conversation_id=body.conversation_id,
    )
    return FanOutResponse(
        conversation_id=conversation_id,
        results=fan_result.results,
        errors=fan_result.errors,
    )
