"""Chat endpoints — POST /chat, POST /chat/stream, and POST /chat/orchestrate.

Endpoint summary:
  POST /chat             — Single-agent Q&A (direct call to QA agent).
  POST /chat/stream      — Same as /chat but streamed as Server-Sent Events:
                           plain "message" events carry new pieces of the
                           answer text, then one "done" event carries
                           {"conversation_id", "answer"} as JSON. If anything
                           fails, an "error" event is sent instead of "done".
  POST /chat/orchestrate — Multi-agent: router classifies intent → specialist
                           agent handles the request.  Returns routing metadata
                           alongside the answer so callers can see *why* a
                           particular agent was chosen.
  POST /chat/fan-out     — Dispatch the same message to multiple agents in
                           parallel and return all their results.  Useful when
                           you want every agent's perspective simultaneously.

All endpoints share the same ChatRequest body schema.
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


# ─── Request / Response Models ───────────────────────────────────────────────
class ChatRequest(BaseModel):
    """Request body for all chat endpoints."""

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
    """Response from the /chat endpoint (single-agent)."""

    conversation_id: uuid.UUID
    answer: QAAnswer


class OrchestrateRequest(BaseModel):
    """Request body for /chat/orchestrate.

    Extends ChatRequest with an optional fallback_agent field so callers can
    control what happens when the router returns an unknown intent.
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
    """Response from /chat/orchestrate — includes routing metadata + agent output.

    The `output` field is the specialist agent's structured result (e.g. QAAnswer).
    Inspect `routing.intent` and `routing.agent_name` to understand which agent
    handled the request and why.
    """

    conversation_id: uuid.UUID
    routing: IntentClassification
    agent_name: str
    output: Any  # Cast to the specific type based on routing.intent


class FanOutRequest(BaseModel):
    """Request body for /chat/fan-out.

    Specify which agents should receive the message in parallel.
    """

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
    """Response from /chat/fan-out — all agents' results and any errors."""

    conversation_id: uuid.UUID
    results: dict[str, Any]  # agent_name → structured output
    errors: dict[str, str]  # agent_name → error message (only on partial failure)


# ─── Dependency helpers ──────────────────────────────────────────────────────
def get_chat_service(request: Request) -> ChatService:
    """Resolve ChatService from the single app-wide container (built once in main.py).

    Uses request.app.state.container rather than ApplicationContainer() directly,
    so singletons (DB engine, vector store, etc.) are actually shared across
    requests instead of being rebuilt from scratch every time.
    """
    container: ApplicationContainer = request.app.state.container
    return container.chat_service()


def get_orchestrate_service(request: Request) -> OrchestrateService:
    """Resolve OrchestrateService from the single app-wide container.

    If you haven't wired orchestrate_service in containers.py yet, this will
    raise an AttributeError with a clear message.  See containers.py for the
    wiring instructions.
    """
    container: ApplicationContainer = request.app.state.container
    return container.orchestrate_service()


# ─── Single-agent endpoints (unchanged) ──────────────────────────────────────
@router.post("", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    user: CurrentUser,
    request_id: RequestId,
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Process a chat message and return a structured response (single QA agent)."""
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
    """Stream a chat response as Server-Sent Events (single QA agent).

    Events, in order:
      - "message" (the default SSE event): data is the next piece of text.
      - "done": data is {"conversation_id": ..., "answer": ...} as JSON,
        sent after the reply has been saved.
      - "error": sent instead of "done" if the agent fails. data is
        {"error_code": ..., "detail": ...} as JSON, e.g. LLM_TIMEOUT with a
        short safe message. Nothing is saved for that turn.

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
            # Log the real error. Only our own short app error messages are
            # sent to the client; any other text may contain internal details.
            logger.exception("Chat stream failed", request_id=request_id)
            app_error = exc if isinstance(exc, AppError) else to_app_error(exc)
            error = {
                "error_code": app_error.error_code if app_error else "INTERNAL_ERROR",
                "detail": str(app_error) if app_error else "The answer could not be generated.",
            }
            yield {"event": "error", "data": json.dumps(error)}

    return EventSourceResponse(event_generator())


# ─── Multi-agent endpoints ───────────────────────────────────────────────────
@router.post("/orchestrate", response_model=OrchestrateResponse)
async def chat_orchestrate(
    body: OrchestrateRequest,
    user: CurrentUser,
    request_id: RequestId,
    service: OrchestrateService = Depends(get_orchestrate_service),
) -> OrchestrateResponse:
    """Route the message to the best specialist agent via the router agent.

    The router LLM classifies the intent, then the matching specialist agent
    handles the request.  The response includes routing metadata so clients
    can see which agent ran and how confident the router was.

    Use this endpoint instead of /chat when:
    - You have multiple specialist agents with distinct capabilities
    - You want automatic intent-based routing
    - You need to log/audit which agent handled each request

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
    """Broadcast the message to multiple agents simultaneously.

    All requested agents run in parallel and their results are returned
    together.  Partial failures are captured in the `errors` field so
    one failing agent doesn't break the entire response.

    Use this endpoint when:
    - You need responses from multiple independent agents for the same message
    - You want to run a primary agent + a quality/safety checker in parallel
    - You're building comparison or ensemble workflows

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
