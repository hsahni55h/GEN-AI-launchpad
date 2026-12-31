"""Chat service — sits between the API layer and the AI agent.

For every incoming chat message, this service:
1. Picks the conversation: the one the caller passed in, or a new id
2. Loads recent message history (pydantic-ai messages), trimmed to fit the
   model's context window
3. Builds the AgentDeps object the agent needs to run
4. Runs the agent (or streams it, in chat_stream())
5. Only if the agent succeeded: saves the user's message and the reply
   together in one transaction, with token counts and how long the call took.
   A failed call saves nothing, so no question is left without an answer.
6. Optionally summarises older messages so long conversations don't blow past
   the context window

Keeping all of this here — instead of in the API routes, or inside the agent
itself — means the API layer only deals with HTTP, and the agent only deals
with generating an answer. Neither one needs to know how conversations are
stored.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from genai_template.agents.base import AgentDeps, output_text
from genai_template.observability.logging import get_logger
from genai_template.observability.tracing import start_span

if TYPE_CHECKING:
    from pydantic_ai import Agent
    from pydantic_ai.messages import ModelMessage

    from genai_template.agents.qa_agent import QAAnswer
    from genai_template.memory.manager import ConversationManager
    from genai_template.prompts.composite import CompositePromptStore
    from genai_template.vectorstore.base import VectorStore

logger = get_logger(__name__)


@dataclass
class StreamDelta:
    """A new piece of the reply text, sent while the answer is being written."""

    text: str


@dataclass
class StreamDone:
    """The last event of a stream: the reply is complete and has been saved."""

    conversation_id: uuid.UUID
    answer: str


StreamEvent = StreamDelta | StreamDone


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
        metadata: dict[str, object] | None = None,
    ) -> tuple[uuid.UUID, QAAnswer]:
        """Process a chat message and return a structured response.

        Args:
            message: The user's message text.
            user_id: Authenticated user identifier.
            conversation_id: Existing conversation UUID, or None to create a
                new conversation.
            metadata: Optional extra data from the request (for example
                {"channel": "web"}). Saved on the conversation; later turns
                add to it (see ConversationManager.save_turn()).

        Returns:
            A (conversation_id, QAAnswer) tuple. conversation_id is the real ID
            this exchange was saved under — a freshly created one if none was
            passed in — so the caller can send it back on the next turn to
            continue this same conversation.

        Raises:
            Any error from the agent. Nothing is saved in that case.
        """
        with start_span("chat_service.chat", {"user_id": user_id}):
            conversation_id, is_new, history, deps = await self._prepare(
                message, user_id, conversation_id
            )

            started_at = datetime.now(UTC)
            start_time = time.perf_counter()
            result = await self._agent.run(message, deps=deps, message_history=history)
            latency_ms = int((time.perf_counter() - start_time) * 1000)

            # result.usage() has the token counts of this run:
            #   .input_tokens  — tokens sent to the LLM (prompt + history)
            #   .output_tokens — tokens the LLM generated
            # They are saved with the reply, which makes cost/performance
            # queries on the messages table possible later
            # (SUM(tokens_in + tokens_out), AVG(latency_ms), etc).
            usage = result.usage()

            # Save the question and the answer together. If the agent call
            # above raised, we never get here and nothing is saved.
            await self._conversation_manager.save_turn(
                conversation_id,
                user_message=message,
                reply=output_text(result.output),
                new_messages=result.new_messages(),
                started_at=started_at,
                create_for_user_id=user_id if is_new else None,
                model=result.response.model_name,
                tokens_in=usage.input_tokens,
                tokens_out=usage.output_tokens,
                latency_ms=latency_ms,
                metadata=metadata,
                # To track cost in USD, add a cost= argument here; per-token
                # prices are on your LLM provider's pricing page.
            )

            # Optional: summarise older messages once a conversation gets long,
            # so future turns don't need the full history to fit in context.
            # Disabled by default — uncomment and supply a summarizer to enable:
            #
            # async def summarizer(messages):
            #     r = await self._agent.run(
            #         "Summarise this conversation in 2-3 sentences.",
            #         message_history=to_model_messages(messages),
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
                tokens_in=usage.input_tokens,
                tokens_out=usage.output_tokens,
            )

            return conversation_id, result.output

    async def chat_stream(
        self,
        message: str,
        user_id: str,
        conversation_id: uuid.UUID | None = None,
        metadata: dict[str, object] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream a chat response as it is written, piece by piece.

        Same steps as chat() above, but uses Pydantic AI's run_stream() so the
        caller gets text as soon as it is available, instead of waiting for
        the full answer.

        The agent returns a structured QAAnswer, not plain text, so we use
        stream_output(): it gives the half-written QAAnswer again and again
        as it grows. We send only the newly added end of its text each time.

        Yields:
            StreamDelta for each new piece of text, then one StreamDone once
            the full reply has been saved.

        Raises:
            Any error from the agent. Nothing is saved in that case; the API
            layer turns the error into an SSE "error" event.
        """
        with start_span("chat_service.chat_stream", {"user_id": user_id}):
            conversation_id, is_new, history, deps = await self._prepare(
                message, user_id, conversation_id
            )

            started_at = datetime.now(UTC)
            start_time = time.perf_counter()
            sent = ""
            async with self._agent.run_stream(
                message, deps=deps, message_history=history
            ) as stream:
                async for partial in stream.stream_output(debounce_by=None):
                    text = output_text(partial)
                    # Only send text that continues what was already sent.
                    if len(text) > len(sent) and text.startswith(sent):
                        yield StreamDelta(text[len(sent) :])
                        sent = text

                output = await stream.get_output()
                answer = output_text(output)
                if len(answer) > len(sent) and answer.startswith(sent):
                    yield StreamDelta(answer[len(sent) :])
                latency_ms = int((time.perf_counter() - start_time) * 1000)
                usage = stream.usage()

                await self._conversation_manager.save_turn(
                    conversation_id,
                    user_message=message,
                    reply=answer,
                    new_messages=stream.new_messages(),
                    started_at=started_at,
                    create_for_user_id=user_id if is_new else None,
                    model=stream.response.model_name,
                    tokens_in=usage.input_tokens,
                    tokens_out=usage.output_tokens,
                    latency_ms=latency_ms,
                    metadata=metadata,
                )

            logger.info(
                "Chat stream completed",
                conversation_id=str(conversation_id),
                latency_ms=latency_ms,
                tokens_in=usage.input_tokens,
                tokens_out=usage.output_tokens,
            )
            yield StreamDone(conversation_id=conversation_id, answer=answer)

    async def ensure_owned(self, user_id: str, conversation_id: uuid.UUID | None) -> None:
        """Raise ConversationNotFoundError unless the user may continue this conversation.

        None (start a new conversation) is always allowed. chat() and
        chat_stream() already check this themselves; the /chat/stream
        endpoint also calls it first, because once a stream has started the
        HTTP status (200) can't be changed to 404 any more.
        """
        if conversation_id is not None:
            await self._conversation_manager.ensure_owned(conversation_id, user_id)

    async def _prepare(
        self,
        message: str,
        user_id: str,
        conversation_id: uuid.UUID | None,
    ) -> tuple[uuid.UUID, bool, list[ModelMessage], AgentDeps]:
        """Get everything needed before the agent runs.

        Returns (conversation_id, is_new, history, deps). For a new
        conversation we only pick an id here; the conversation is created
        later by save_turn(), together with the first messages, so a failed
        first turn leaves no empty conversation behind.

        Raises:
            ConversationNotFoundError: conversation_id is unknown or belongs
                to another user (the API answers 404).
        """
        is_new = conversation_id is None
        if conversation_id is None:
            conversation_id = uuid.uuid4()
            history: list[ModelMessage] = []
        else:
            await self._conversation_manager.ensure_owned(conversation_id, user_id)
            # load() trims the history to a token budget, dropping the oldest
            # turns first, so it always fits in the model's context window.
            history = await self._conversation_manager.load(conversation_id)

        deps = AgentDeps(
            conversation_id=conversation_id,
            user_id=user_id,
            vector_store=self._vector_store,
            prompt_store=self._prompt_store,
        )
        logger.debug("Chat prepared", conversation_id=str(conversation_id), is_new=is_new)
        return conversation_id, is_new, history, deps
