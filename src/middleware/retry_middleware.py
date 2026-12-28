"""Retry model calls with exponential backoff."""

import asyncio
import logging
import os
from typing import Any, Awaitable, Callable

from langchain.agents.middleware.types import (
    AgentMiddleware,
    ModelCallResult,
    ModelRequest,
    ModelResponse,
)
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.runnables.config import (
    ensure_config,
    merge_configs,
    set_config_context,
)

logger = logging.getLogger(__name__)

# Finish reasons that indicate a retryable failure (not an exception)
RETRYABLE_FINISH_REASONS = {
    "MALFORMED_FUNCTION_CALL",  # Gemini: invalid tool call syntax
}


MODEL_ATTEMPT_DEADLINE = float(os.getenv("MODEL_ATTEMPT_DEADLINE", "45"))


class ModelAttemptTimeoutError(Exception):
    """Raised when a model attempt exceeds its deadline."""


class _AttemptProgress(AsyncCallbackHandler):
    run_inline = True

    def __init__(self, timeout: asyncio.Timeout, interval: float):
        self.timeout = timeout
        self.interval = interval
        self.loop = asyncio.get_running_loop()

    def _refresh(self) -> None:
        if not self.timeout.expired():
            self.timeout.reschedule(self.loop.time() + self.interval)

    async def on_llm_new_token(self, token: Any, **kwargs: Any) -> None:
        self._refresh()

    async def on_stream_event(self, event: Any, **kwargs: Any) -> None:
        if event["event"] != "message-start":
            self._refresh()


class MalformedResponseError(Exception):
    """Raised when model returns a malformed response after exhausting retries."""

    pass


class ModelRetryMiddleware(AgentMiddleware):
    """Retry exceptions and unusable model responses before fallback."""

    def __init__(
        self,
        max_retries: int = 2,
        initial_delay: float = 0.5,
        backoff_factor: float = 2.0,
        attempt_deadline: float | None = MODEL_ATTEMPT_DEADLINE,
    ):
        """Configure the retry budget and exponential backoff."""
        super().__init__()
        self.max_retries = max_retries
        self.initial_delay = initial_delay
        self.backoff_factor = backoff_factor
        self.attempt_deadline = attempt_deadline

    def _last_ai_message(self, response: ModelResponse | AIMessage) -> AIMessage | None:
        """Return the last AI message from a wrapped or direct response."""
        if isinstance(response, AIMessage):
            return response
        return next(
            (
                message
                for message in reversed(response.result)
                if isinstance(message, AIMessage)
            ),
            None,
        )

    def _get_finish_reason(self, response: ModelResponse | AIMessage) -> str:
        """Extract finish_reason from the last AI message's metadata."""
        message = self._last_ai_message(response)
        metadata = message.response_metadata if message is not None else {}
        return metadata.get("finish_reason", "")

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse | AIMessage]],
    ) -> ModelCallResult:
        """Retry failed model calls and raise after exhaustion."""
        last_exception: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                if self.attempt_deadline:
                    try:
                        async with asyncio.timeout(self.attempt_deadline) as timeout:
                            progress = _AttemptProgress(timeout, self.attempt_deadline)
                            config = merge_configs(
                                ensure_config(), {"callbacks": [progress]}
                            )
                            with set_config_context(config) as context:
                                response = await context.run(
                                    lambda: asyncio.ensure_future(handler(request))
                                )
                    except TimeoutError as exc:
                        raise ModelAttemptTimeoutError(
                            f"Model attempt timed out (deadline: {self.attempt_deadline:.0f}s)"
                        ) from exc
                else:
                    response = await handler(request)
                finish_reason = self._get_finish_reason(response)

                message = self._last_ai_message(response)
                if finish_reason in RETRYABLE_FINISH_REASONS or (
                    message is not None
                    and not message.tool_calls
                    and finish_reason in {"length", "MAX_TOKENS"}
                ):
                    raise MalformedResponseError(f"Model returned {finish_reason}")
                if (
                    message is not None
                    and not message.tool_calls
                    and not message.text.strip()
                ):
                    raise MalformedResponseError("Model returned an empty response")

                return response

            except Exception as e:
                # A stalled model should hand control to fallback immediately.
                if isinstance(e, ModelAttemptTimeoutError):
                    raise

                # Don't retry client errors (4xx) - they indicate an invalid
                # request that will never succeed on retry (e.g. bad image
                # dimensions). Let ModelFallbackMiddleware handle them instead.
                status_code = getattr(e, "status_code", None)
                if (isinstance(status_code, int) and 400 <= status_code < 500) or type(
                    e
                ).__name__.endswith(("InvalidRequestError", "BadRequestError")):
                    raise

                if isinstance(e, ValueError) and str(e).endswith(
                    "does not support model prefilling. The final request turn must "
                    "be a user message or a function response."
                ):
                    raise

                last_exception = e
                if attempt < self.max_retries:
                    delay = self.initial_delay * (self.backoff_factor**attempt)
                    logger.warning(
                        f"Model call failed attempt {attempt + 1}/{self.max_retries + 1}: {e}, "
                        f"retrying in {delay:.2f}s"
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.error(
                        f"Model call failed after {self.max_retries + 1} attempts: {e}"
                    )

        # Exhausted retries - raise for fallback middleware
        if last_exception:
            raise last_exception

        raise RuntimeError("Unexpected state in retry middleware")


__all__ = ["ModelRetryMiddleware", "MalformedResponseError", "ModelAttemptTimeoutError"]
