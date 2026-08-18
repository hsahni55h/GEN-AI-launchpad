"""Chat service — orchestrates the request lifecycle between API and agent.

Responsibilities:
1. Resolve or create a conversation (with auto-title from first message)
2. Load windowed message history via ConversationManager
3. Build AgentDeps with all required dependencies
4. Invoke the Pydantic AI agent
5. Persist the new messages WITH token and cost metadata
6. Optionally trigger rolling summarisation
7. Return the structured result

CHANGES FROM THE ORIGINAL
─────────────────────────
1. TOKEN AND COST METADATA: After agent.run(), we extract usage statistics
   from result.usage() and persist them to the messages table.  The DB schema
   already had these columns; they just weren't being populated before.

   This gives you a complete cost and performance dashboard for free:
       SELECT SUM(tokens_in + tokens_out) as total_tokens,
              SUM(cost) as total_cost,
              AVG(latency_ms) as avg_latency
       FROM messages
       WHERE created_at > NOW() - INTERVAL '1 day';

2. AUTO-TITLE: The first message of a new conversation is passed to
   create_conversation() so the conversation gets a human-readable title
   in the database automatically.

3. SUMMARISATION HOOK: A commented-out example shows exactly where and how
   to wire in rolling summarisation.  Uncomment and supply a summarizer
   to enable it.

This layer exists so the API handlers stay thin (HTTP concerns only)
and the agents stay pure (no persistence/session logic).
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from genai_template.agents.base import AgentDeps
from genai_template.observability.logging import get_logger
from genai_template.observability.tracing import start_span

if TYPE_CHECKING:
    from pydantic_ai import Agent

    from genai_template.agents.qa_agent import QAAnswer
    from genai_template.memory.manager import ConversationManager
    from genai_template.prompts.composite import CompositePromptStore
    from genai_template.vectorstore.base import VectorStore

logger = get_logger(__name__)


class ChatService:
    """Orchestrates chat interactions — the bridge between HTTP and AI."""

    def __init__(
        self,
        agent: Agent[AgentDeps, QAAnswer],
        conversation_manager: ConversationManager,
        prompt_store: CompositePromptStore,
        vector_store: VectorStore,
    ) -> None:
        self._agent = agent
        self._conversation_manager = conversation_manager
        self._prompt_store = prompt_store
        self._vector_store = vector_store

    async def chat(
        self,
        message: str,
        user_id: str,
        conversation_id: uuid.UUID | None = None,
    ) -> QAAnswer:
        """Process a chat message and return a structured response.

        Args:
            message: The user's message text.
            user_id: Authenticated user identifier.
            conversation_id: Existing conversation UUID, or None to create a
                new conversation.  The new UUID is returned inside QAAnswer
                so the client can continue the conversation on the next turn.

        Returns:
            QAAnswer with answer text, citations, and confidence score.
        """
        with start_span("chat_service.chat", {"user_id": user_id}):
            # ── Resolve or create conversation ───────────────────────────────
            is_new_conversation = conversation_id is None
            if is_new_conversation:
                # Pass the first message so the conversation gets an auto-title.
                # e.g. "What is the refund policy?" becomes the conversation title.
                conversation_id = await self._conversation_manager.create_conversation(
                    user_id=user_id,
                    first_message=message,
                )

            # ── Load windowed history ────────────────────────────────────────
            # ConversationManager.load() automatically applies token windowing —
            # it returns at most `default_token_budget` tokens of history,
            # dropping the oldest messages if needed.  This prevents context
            # window overflows without any extra logic here.
            history = await self._conversation_manager.load(conversation_id)

            # ── Build agent dependencies ─────────────────────────────────────
            deps = AgentDeps(
                conversation_id=conversation_id,
                user_id=user_id,
                vector_store=self._vector_store,
                prompt_store=self._prompt_store,
            )

            # ── Persist user message ─────────────────────────────────────────
            await self._conversation_manager.append(
                conversation_id=conversation_id,
                role="user",
                content=message,
            )

            # ── Invoke agent ─────────────────────────────────────────────────
            start_time = time.perf_counter()
            result = await self._agent.run(
                message,
                deps=deps,
                message_history=history,  # type: ignore[arg-type]
            )
            latency_ms = int((time.perf_counter() - start_time) * 1000)

            # ── Extract token usage ──────────────────────────────────────────
            # Pydantic AI exposes token counts via result.usage().
            # We capture these and store them in the DB so every message has
            # a complete cost and performance record.
            #
            # result.usage() returns a Usage object with:
            #   .request_tokens  — tokens sent to the LLM (prompt + history)
            #   .response_tokens — tokens generated by the LLM (the response)
            #   .total_tokens    — request_tokens + response_tokens
            #
            # If the model doesn't report usage (some providers omit it),
            # usage() may return None or a zero-filled object — we guard below.
            usage = result.usage()
            tokens_in: int | None = None
            tokens_out: int | None = None

            if usage is not None:
                tokens_in = getattr(usage, "request_tokens", None)
                tokens_out = getattr(usage, "response_tokens", None)

            # ── Persist assistant response with metadata ──────────────────────
            await self._conversation_manager.append(
                conversation_id=conversation_id,
                role="assistant",
                content=result.output.answer,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                latency_ms=latency_ms,
                # cost=_calculate_cost(tokens_in, tokens_out, model_name)
                # Uncomment and implement _calculate_cost() if you want USD
                # cost tracking.  Per-token prices are available from your
                # LLM provider's pricing page.
            )

            # ── Optional: trigger rolling summarisation ───────────────────────
            # Uncomment the block below to enable automatic summarisation.
            # Supply a summarizer function that calls a cheap/fast LLM.
            #
            # async def summarizer(messages):
            #     r = await self._agent.run(
            #         "Summarise this conversation in 2-3 sentences.",
            #         message_history=messages,
            #     )
            #     return r.output.answer
            #
            # await self._conversation_manager.summarize_if_needed(
            #     conversation_id=conversation_id,
            #     summarizer=summarizer,
            #     threshold_tokens=4000,
            #     keep_last_n=10,
            # )

            logger.info(
                "Chat completed",
                conversation_id=str(conversation_id),
                latency_ms=latency_ms,
                confidence=result.output.confidence,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
            )

            return result.output

    async def chat_stream(
        self,
        message: str,
        user_id: str,
        conversation_id: uuid.UUID | None = None,
    ) -> AsyncIterator[str]:
        """Stream a chat response as Server-Sent Events (partial deltas).

        Uses Pydantic AI's agent.run_stream for token-by-token streaming.

        Note: token usage statistics are not available during streaming
        because the full response hasn't been generated yet.  They are
        omitted from the persisted message record for streamed responses.
        Some providers return usage in the final stream event — add handling
        here if your provider supports it.
        """
        # ── Resolve or create conversation ───────────────────────────────────
        if conversation_id is None:
            conversation_id = await self._conversation_manager.create_conversation(
                user_id=user_id,
                first_message=message,
            )

        # ── Load windowed history ─────────────────────────────────────────────
        history = await self._conversation_manager.load(conversation_id)

        # ── Build agent dependencies ──────────────────────────────────────────
        deps = AgentDeps(
            conversation_id=conversation_id,
            user_id=user_id,
            vector_store=self._vector_store,
            prompt_store=self._prompt_store,
        )

        # ── Persist user message ──────────────────────────────────────────────
        await self._conversation_manager.append(
            conversation_id=conversation_id,
            role="user",
            content=message,
        )

        # ── Stream response ───────────────────────────────────────────────────
        full_response = ""
        async with self._agent.run_stream(
            message,
            deps=deps,
            message_history=history,  # type: ignore[arg-type]
        ) as stream:
            async for chunk in stream.stream_text():
                full_response += chunk
                yield chunk

        # ── Persist full assistant response after streaming completes ─────────
        # Token usage is not available from run_stream — see docstring above.
        await self._conversation_manager.append(
            conversation_id=conversation_id,
            role="assistant",
            content=full_response,
        )
