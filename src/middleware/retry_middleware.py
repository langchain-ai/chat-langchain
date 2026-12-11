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
from langchain_core.callbacks import AsyncCallbackManager, BaseCallbackHandler
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk, GenerationChunk
from langchain_fireworks import ChatFireworks

logger = logging.getLogger(__name__)

# Finish reasons that indicate a retryable failure (not an exception)
RETRYABLE_FINISH_REASONS = {
    "MALFORMED_FUNCTION_CALL",  # Gemini: invalid tool call syntax
}


# Wall-clock cap for other providers and time to first output or between output
# chunks for Fireworks. Fireworks also has an overall cap of four idle windows.
MODEL_ATTEMPT_DEADLINE = float(os.getenv("MODEL_ATTEMPT_DEADLINE", "45"))


class _FireworksProgressCallback(BaseCallbackHandler):
    run_inline = True

    def __init__(self, timeout: asyncio.Timeout, idle_seconds: float):
        self.timeout = timeout
        self.idle_seconds = idle_seconds
        self.loop = asyncio.get_running_loop()
        self.deadline = self.loop.time() + 4 * idle_seconds

    def on_llm_new_token(
        self,
        token: str | list[str | dict[str, Any]],
        *,
        chunk: GenerationChunk | ChatGenerationChunk | None = None,
        **kwargs: Any,
    ) -> None:
        """Extend the idle deadline on generated text, reasoning, or tool output."""
        message = chunk.message if isinstance(chunk, ChatGenerationChunk) else None
        if token or (
            isinstance(message, AIMessageChunk)
            and (
                message.tool_call_chunks
                or message.additional_kwargs.get("reasoning_content")
            )
        ):
            if not self.timeout.expired():
                self.timeout.reschedule(
                    min(self.loop.time() + self.idle_seconds, self.deadline)
                )


class ModelAttemptTimeoutError(Exception):
    """Raised when one model attempt exceeds the wall-clock deadline."""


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
                            attempt_request = request
                            if isinstance(request, ModelRequest) and isinstance(
                                request.model, ChatFireworks
                            ):
                                callbacks = AsyncCallbackManager.configure(
                                    inheritable_callbacks=request.model.callbacks,
                                    local_callbacks=[
                                        _FireworksProgressCallback(
                                            timeout, self.attempt_deadline
                                        )
                                    ],
                                )
                                attempt_request = request.override(
                                    model=request.model.model_copy(
                                        update={
                                            "streaming": True,
                                            "callbacks": callbacks,
                                        }
                                    )
                                )
                            response = await handler(attempt_request)
                    except TimeoutError as exc:
                        raise ModelAttemptTimeoutError(
                            f"Model attempt timed out (configured deadline: "
                            f"{self.attempt_deadline:.0f}s)"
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
