"""Orchestrate service: runs a chat turn through the multi-agent orchestrator.

What it is:
    Like ChatService, but the answer comes from AgentOrchestrator: route()
    lets a router pick one specialist agent, fan_out() runs several at once.
    It loads and saves the conversation, so the orchestrator never touches
    the database. History is loaded and saved as text only: each turn may be
    answered by a different agent with different tools, and replaying one
    agent's tool calls to another confuses it (some providers reject it).

When to use it:
    Behind POST /chat/orchestrate and POST /chat/fan-out, or whenever more
    than one agent may answer.

How to use it:
    conversation_id, result = await orchestrate_service.chat("Where is my invoice?", "alice")
    print(result.agent_name, result.to_text())

How to change it:
    Add a method that combines route() and fan_out() as you need, for
    example: call fan_out() only when result.routing.confidence is low.
"""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from genai_template.agents.base import AgentDeps, output_text
from genai_template.observability.logging import get_logger
from genai_template.observability.tracing import start_span

if TYPE_CHECKING:
    from pydantic_ai.messages import ModelMessage

    from genai_template.agents.orchestrator import (
        AgentOrchestrator,
        FanOutResult,
        OrchestratorResult,
    )
    from genai_template.memory.manager import ConversationManager
    from genai_template.prompts.composite import CompositePromptStore
    from genai_template.vectorstore.base import VectorStore

logger = get_logger(__name__)


class OrchestrateService:
    """Run chat turns through the AgentOrchestrator and save them.

    containers.py builds a new one for each request.
    """

    def __init__(
        self,
        orchestrator: AgentOrchestrator,
        conversation_manager: ConversationManager,
        prompt_store: CompositePromptStore,
        vector_store: VectorStore,
    ) -> None:
        """Keep the orchestrator and the stores the agents need."""
        self._orchestrator = orchestrator
        self._conversation_manager = conversation_manager
        self._prompt_store = prompt_store
        self._vector_store = vector_store

    async def chat(
        self,
        message: str,
        user_id: str,
        conversation_id: uuid.UUID | None = None,
        fallback_agent: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> tuple[uuid.UUID, OrchestratorResult]:
        """Let the router pick one agent to answer, and save the question and reply.

        Args:
            message: The user's message.
            user_id: The signed-in user.
            conversation_id: The conversation to continue, or None to start one.
            fallback_agent: Agent to use if the router names an unknown agent,
                e.g. "qa". If None, that case raises AgentRoutingError (502).
            metadata: Extra request data to save on the conversation.

        Returns:
            (conversation_id, result). conversation_id is the id the turn was
            saved under (new if you passed None). result has `routing` (the
            router's decision), `agent_name` and `output`.

        Example:
            conversation_id, result = await service.chat("Hi", "alice", fallback_agent="qa")
        """
        with start_span("orchestrate_service.chat", {"user_id": user_id}):
            conversation_id, is_new, deps = await self._prepare(user_id, conversation_id)
            # Text only: no agent should get another agent's tool calls.
            history: list[ModelMessage] = []
            if not is_new:
                history = await self._conversation_manager.load(conversation_id, text_only=True)

            started_at = datetime.now(UTC)
            start_time = time.perf_counter()
            result = await self._orchestrator.route(
                message=message,
                deps=deps,
                message_history=history,
                router_history=history,
                fallback_agent=fallback_agent,
            )
            latency_ms = int((time.perf_counter() - start_time) * 1000)

            # Saved only after routing and the specialist succeeded.
            await self._conversation_manager.save_turn(
                conversation_id,
                user_message=message,
                reply=result.to_text(),
                started_at=started_at,
                create_for_user_id=user_id if is_new else None,
                latency_ms=latency_ms,
                metadata=metadata,
            )

            logger.info(
                "Orchestrated chat completed",
                conversation_id=str(conversation_id),
                latency_ms=latency_ms,
                intent=result.routing.intent,
                agent=result.agent_name,
                confidence=result.routing.confidence,
            )

            return conversation_id, result

    async def fan_out(
        self,
        message: str,
        user_id: str,
        agent_names: list[str],
        conversation_id: uuid.UUID | None = None,
    ) -> tuple[uuid.UUID, FanOutResult]:
        """Send the message to several agents at once, and save one combined reply.

        Args:
            message: The user's message, given to every agent.
            user_id: The signed-in user.
            agent_names: Names of the agents to run.
            conversation_id: The conversation to continue, or None to start one.

        Returns:
            (conversation_id, result). result.results holds each successful
            agent's output and result.errors each failed agent's message.
        """
        with start_span("orchestrate_service.fan_out", {"user_id": user_id}):
            conversation_id, is_new, deps = await self._prepare(user_id, conversation_id)
            # Text only: no agent should get another agent's tool calls.
            history: list[ModelMessage] = []
            if not is_new:
                history = await self._conversation_manager.load(conversation_id, text_only=True)

            started_at = datetime.now(UTC)
            start_time = time.perf_counter()
            fan_result = await self._orchestrator.fan_out(
                message=message,
                deps=deps,
                agent_names=agent_names,
                message_history=history,
            )
            latency_ms = int((time.perf_counter() - start_time) * 1000)

            # Save one combined text reply (text only, see the module docstring).
            await self._conversation_manager.save_turn(
                conversation_id,
                user_message=message,
                reply=_summarise_fan_out(fan_result.results, fan_result.errors),
                started_at=started_at,
                create_for_user_id=user_id if is_new else None,
                latency_ms=latency_ms,
            )

            logger.info(
                "Fan-out completed",
                conversation_id=str(conversation_id),
                latency_ms=latency_ms,
                agents=agent_names,
                successes=len(fan_result.results),
                failures=len(fan_result.errors),
            )

            return conversation_id, fan_result

    async def _prepare(
        self, user_id: str, conversation_id: uuid.UUID | None
    ) -> tuple[uuid.UUID, bool, AgentDeps]:
        """Return (conversation_id, is_new, deps) for a run.

        A new conversation only gets an id here; save_turn() creates it with
        its first messages, so a failed first turn leaves nothing behind.

        Raises:
            ConversationNotFoundError: The conversation is unknown or belongs
                to another user (the API answers 404).
        """
        is_new = conversation_id is None
        if conversation_id is None:
            conversation_id = uuid.uuid4()
        else:
            await self._conversation_manager.ensure_owned(conversation_id, user_id)
        deps = AgentDeps(
            conversation_id=conversation_id,
            user_id=user_id,
            vector_store=self._vector_store,
            prompt_store=self._prompt_store,
        )
        return conversation_id, is_new, deps


def _summarise_fan_out(results: dict[str, Any], errors: dict[str, str]) -> str:
    """Join the fan-out answers into one text, saved as the assistant's turn.

    This is only for the history, so later turns know what was said. The API
    caller still gets the full FanOutResult.
    """
    parts: list[str] = []
    for name, output in results.items():
        parts.append(f"[{name}]: {output_text(output)}")
    for name, error in errors.items():
        parts.append(f"[{name}] ERROR: {error}")
    return "\n\n".join(parts) if parts else "(no results)"
