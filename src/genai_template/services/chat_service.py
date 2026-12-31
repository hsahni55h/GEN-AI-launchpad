"""Chat service: runs one chat turn with the QA agent and saves it.

What it is:
    The step between the /chat endpoints and the agent. For each message it
    loads the conversation history (trimmed to fit the model's context
    window, the most text an LLM can read at once), runs the agent, and saves
    the question and reply together with token counts and timing. If the
    agent fails, nothing is saved, so no question is left without an answer.

When to use it:
    When one agent answers every message. Use OrchestrateService when a
    router should pick between several agents.

How to use it:
    conversation_id, answer = await chat_service.chat("Hi!", user_id="alice")
    # Pass conversation_id back on the next call to continue the conversation.

How to change it:
    To use another agent, pass it to ChatService in containers.py. To give
    the agent more inputs, extend AgentDeps (agents/base.py) and fill them
    in _prepare().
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
    """Run chat turns with one agent and save them in the conversation history.

    containers.py builds a new one for each request.
    """

    def __init__(
        self,
        agent: Agent[AgentDeps, QAAnswer],
        conversation_manager: ConversationManager,
        prompt_store: CompositePromptStore,
        vector_store: VectorStore,
    ) -> None:
        """Keep the agent and the stores it needs."""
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
        """Answer one message and save the question and reply.

        Args:
            message: The user's message.
            user_id: The signed-in user.
            conversation_id: The conversation to continue, or None to start a
                new one.
            metadata: Extra request data to save on the conversation, e.g.
                {"channel": "web"}. Later turns add to it.

        Returns:
            (conversation_id, answer). conversation_id is the id the turn was
            saved under (a new one if you passed None); send it back next time
            to continue the conversation.

        Raises:
            ConversationNotFoundError: The conversation is unknown or belongs
                to another user.
            Any error from the agent; nothing is saved in that case.

        Example:
            conversation_id, answer = await chat_service.chat("Refund rules?", "alice")
            print(answer.answer, answer.citations)
        """
        with start_span("chat_service.chat", {"user_id": user_id}):
            conversation_id, is_new, history, deps = await self._prepare(
                message, user_id, conversation_id
            )

            started_at = datetime.now(UTC)
            start_time = time.perf_counter()
            result = await self._agent.run(message, deps=deps, message_history=history)
            latency_ms = int((time.perf_counter() - start_time) * 1000)

            # Tokens are pieces of words; LLMs count and charge by them. Saving
            # them with each reply lets you query cost and speed later.
            usage = result.usage()

            # Saved only after the agent succeeded, so a failure saves nothing.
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
            # so later turns still fit in the context window. Off by default;
            # uncomment to turn it on:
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
        """Answer one message, sending the reply piece by piece as it is written.

        Same steps and arguments as chat(). The agent's reply is a QAAnswer,
        not plain text, so stream_output() gives the growing QAAnswer again
        and again; only the newly added end of its text is sent each time.

        Yields:
            A StreamDelta for each new piece of text, then one StreamDone
            after the full reply has been saved.

        Raises:
            Any error from the agent; nothing is saved, and the API turns it
            into an SSE (server-sent events) "error" event.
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
                    # Skip updates that rewrite text already sent; it can't be unsent.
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

        None (a new conversation) is always allowed. chat() and chat_stream()
        check this themselves; /chat/stream also calls it first, because once
        a stream has started the HTTP status (200) can no longer become 404.
        """
        if conversation_id is not None:
            await self._conversation_manager.ensure_owned(conversation_id, user_id)

    async def _prepare(
        self,
        message: str,
        user_id: str,
        conversation_id: uuid.UUID | None,
    ) -> tuple[uuid.UUID, bool, list[ModelMessage], AgentDeps]:
        """Return (conversation_id, is_new, history, deps) for a run.

        A new conversation only gets an id here; save_turn() creates it with
        its first messages, so a failed first turn leaves nothing behind.

        Raises:
            ConversationNotFoundError: The conversation is unknown or belongs
                to another user (the API answers 404).
        """
        is_new = conversation_id is None
        if conversation_id is None:
            conversation_id = uuid.uuid4()
            history: list[ModelMessage] = []
        else:
            await self._conversation_manager.ensure_owned(conversation_id, user_id)
            # load() drops the oldest turns first so the history fits in the
            # model's context window.
            history = await self._conversation_manager.load(conversation_id)

        deps = AgentDeps(
            conversation_id=conversation_id,
            user_id=user_id,
            vector_store=self._vector_store,
            prompt_store=self._prompt_store,
        )
        logger.debug("Chat prepared", conversation_id=str(conversation_id), is_new=is_new)
        return conversation_id, is_new, history, deps
