"""Orchestrate service — sits between the /chat/orchestrate endpoint and the
multi-agent orchestrator.

This mirrors ChatService almost exactly: it handles the conversation, session
history, and dependency wiring so that the API layer stays HTTP-only and the
orchestrator stays free of any database/Redis logic. The only difference is
what it calls to get an answer — AgentOrchestrator.route() or .fan_out()
instead of a single agent.

For every message, it:
1. Picks the conversation: the one passed in, or a new id (same as ChatService)
2. Loads message history via ConversationManager, as text only. Each turn
   may be answered by a different agent with different tools, so replaying
   one agent's tool calls to another would confuse it (and some providers
   reject it). Turns are saved as text only for the same reason.
3. Builds AgentDeps
4. Calls AgentOrchestrator.route() or .fan_out()
5. Only if that succeeded: saves the user message and the reply together
   (a new conversation is created in the same step, titled from the first
   message)
6. Returns the result to the API handler

To add a new orchestration mode (e.g. a fallback that only fans out when the
router's confidence is low), add a method here that composes route() and
fan_out() however you need:

    async def chat_with_fallback(self, message, user_id, conversation_id=None):
        result = await self.chat(message, user_id, conversation_id)
        if result.routing.confidence < 0.7:
            # Low confidence — get a second opinion from all agents
            fan_result = await self._orchestrator.fan_out(
                message=message,
                deps=...,
                agent_names=list(self._orchestrator._agents),
            )
        return result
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
    """Orchestrates multi-agent interactions — the bridge between HTTP and the
    AgentOrchestrator.

    Instantiated by the DI container as a Factory (new instance per request)
    so there's no shared mutable state between requests.
    """

    def __init__(
        self,
        orchestrator: AgentOrchestrator,
        conversation_manager: ConversationManager,
        prompt_store: CompositePromptStore,
        vector_store: VectorStore,
    ) -> None:
        """
        Args:
            orchestrator: The AgentOrchestrator singleton (router + registry).
            conversation_manager: Handles conversation persistence and history.
            prompt_store: YAML/DB prompt store for dynamic system prompts.
            vector_store: Vector database for retrieval-augmented generation.
        """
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
        """Route the message to the best specialist agent and persist the exchange.

        This is the primary entry point for the /chat/orchestrate endpoint.

        Args:
            message: User's message.
            user_id: Authenticated user identifier.
            conversation_id: Existing conversation UUID, or None to create one.
            fallback_agent: Agent name to use if the router returns an unknown
                key.  Pass the name of your most general-purpose agent, e.g.
                "qa".  If None and routing fails, an AgentRoutingError (502)
                is raised.
            metadata: Optional extra data from the request. Saved on the
                conversation and merged with earlier turns' metadata.

        Returns:
            A (conversation_id, OrchestratorResult) tuple. conversation_id is the
            real ID this exchange was saved under — a freshly created one if none
            was passed in. OrchestratorResult contains:
              - routing: IntentClassification (intent, delegate_to, confidence, reasoning)
              - agent_name: Which specialist ran
              - output: The specialist's structured result (e.g. QAAnswer)
        """
        with start_span("orchestrate_service.chat", {"user_id": user_id}):
            conversation_id, is_new, deps = await self._prepare(user_id, conversation_id)
            # Text only: the router and the specialists each have their own
            # tools, so no agent should get another agent's tool calls.
            history: list[ModelMessage] = []
            if not is_new:
                history = await self._conversation_manager.load(conversation_id, text_only=True)

            # Route to the best specialist agent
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

            # Save the question and the specialist's answer together. If
            # routing or the specialist failed, we never get here.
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

    # Fan-out
    async def fan_out(
        self,
        message: str,
        user_id: str,
        agent_names: list[str],
        conversation_id: uuid.UUID | None = None,
    ) -> tuple[uuid.UUID, FanOutResult]:
        """Dispatch the message to multiple agents in parallel and collect all results.

        Use this when you need responses from more than one agent simultaneously,
        e.g., running a summariser and a compliance checker at the same time.

        Args:
            message: User's message, broadcast to every agent.
            user_id: Authenticated user identifier.
            agent_names: List of agent keys to invoke (must be in the registry).
            conversation_id: Existing conversation UUID, or None to create one.

        Returns:
            A (conversation_id, FanOutResult) tuple. conversation_id is the real
            ID this exchange was saved under — a freshly created one if none was
            passed in. FanOutResult contains:
              - results: dict[agent_name, structured_output] for successful agents
              - errors:  dict[agent_name, error_message] for failed agents
        """
        with start_span("orchestrate_service.fan_out", {"user_id": user_id}):
            conversation_id, is_new, deps = await self._prepare(user_id, conversation_id)
            # Text only: each agent has its own tools, so the earlier tool
            # calls of one agent must not be replayed to another.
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
        """Pick the conversation id and build AgentDeps.

        Returns (conversation_id, is_new, deps). A new conversation only gets
        an id here; save_turn() creates it later, together with its first
        messages, so a failed first turn leaves nothing behind.

        Raises:
            ConversationNotFoundError: conversation_id is unknown or belongs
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


# Internal helpers
def _summarise_fan_out(results: dict[str, Any], errors: dict[str, str]) -> str:
    """Turn fan-out results into one readable block of text, for storing in history.

    This text is what gets saved as the conversation's "assistant" turn so future
    messages have context on what happened. It's not what's returned to the API
    caller — that gets the full FanOutResult with each agent's real, structured output.

    Each agent's text comes from its output's to_text() (see agents/base.py).
    """
    parts: list[str] = []
    for name, output in results.items():
        parts.append(f"[{name}]: {output_text(output)}")
    for name, error in errors.items():
        parts.append(f"[{name}] ERROR: {error}")
    return "\n\n".join(parts) if parts else "(no results)"
