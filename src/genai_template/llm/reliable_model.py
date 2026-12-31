"""ReliableModel: adds a timeout, retries and clear errors to every LLM call.

build_model() (factory.py) wraps the real model in it, so every agent gets
this for free and needs no try/except of its own. Each call stops after
LLM__TIMEOUT seconds, temporary failures are retried up to LLM__MAX_RETRIES
times (retry.py), and what still fails becomes an app error (errors.py), so
the API answers 429, 502 or 504 instead of a generic 500. It also sends
LLM__TEMPERATURE and LLM__MAX_TOKENS as defaults that an agent may override.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings, merge_model_settings

from genai_template.llm.errors import to_app_error
from genai_template.llm.retry import retry_policy

if TYPE_CHECKING:
    from pydantic_ai import RunContext
    from pydantic_ai.messages import ModelMessage, ModelResponse
    from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse

T = TypeVar("T")


class ReliableModel(WrapperModel):
    """Wrap another model and add a timeout, retries and clear errors to its calls.

    Example:
        model = ReliableModel(OpenAIChatModel("gpt-4o"), timeout=60, max_retries=3)
        agent = Agent(model)
    """

    def __init__(
        self,
        wrapped: Model,
        *,
        timeout: float,
        max_retries: int,
        default_settings: ModelSettings | None = None,
        retry_base_delay: float = 0.5,
    ) -> None:
        """Keep the real model and the timeout and retry settings.

        Args:
            wrapped: The real model (OpenAI, Anthropic, TestModel, ...).
            timeout: Seconds to wait for one try before giving up (LLM__TIMEOUT).
            max_retries: Extra tries after a temporary failure (LLM__MAX_RETRIES).
            default_settings: Model settings sent with every request, e.g.
                {"temperature": 0.1, "max_tokens": 4096}.
            retry_base_delay: Seconds before the first retry; it doubles each
                time. Tests use 0.
        """
        super().__init__(wrapped)
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self._default_settings = default_settings

    @property
    def settings(self) -> ModelSettings | None:
        """Return our default settings, overridden by any the wrapped model has."""
        return merge_model_settings(self._default_settings, self.wrapped.settings)

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        """Ask the model for a full answer, with timeout, retries and clear errors."""
        return await self._call(
            lambda: self.wrapped.request(messages, model_settings, model_request_parameters)
        )

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncIterator[StreamedResponse]:
        """Stream the answer piece by piece.

        Only opening the stream is retried. Once part of the answer has
        reached the client, a failure is not retried, only turned into an app
        error, so the stream ends with an error event.
        """
        async with AsyncExitStack() as stack:
            stream = await self._call(
                lambda: stack.enter_async_context(
                    self.wrapped.request_stream(
                        messages, model_settings, model_request_parameters, run_context
                    )
                )
            )
            try:
                yield stream
            except ModelAPIError as exc:
                # Only the provider's own errors are translated here; errors
                # from the code reading the stream pass through unchanged.
                app_error = to_app_error(exc)
                if app_error is None:
                    raise
                raise app_error from exc

    async def _call(self, make_call: Callable[[], Awaitable[T]]) -> T:
        """Run one model call with the timeout and retries; turn failures into app errors."""
        try:
            async for attempt in retry_policy(self.max_retries, self.retry_base_delay):
                with attempt:
                    async with asyncio.timeout(self.timeout):
                        return await make_call()
        except Exception as exc:
            app_error = to_app_error(exc)
            if app_error is None or app_error is exc:
                raise
            raise app_error from exc
        raise AssertionError("unreachable: the retry loop either returns or raises")
