"""Reuse completed turns and normalize cross-provider model history."""

import logging
from typing import Annotated, Any, Awaitable, Callable, cast

from langchain.agents.middleware import ModelFallbackMiddleware
from langchain.agents.middleware.types import (
    AgentState,
    ModelRequest,
    ModelResponse,
    PrivateStateAttr,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.channels import UntrackedValue
from typing_extensions import NotRequired

from src.middleware.retry_middleware import ModelAttemptTimeoutError

logger = logging.getLogger(__name__)

MISSING_TOOL_RESULT_PLACEHOLDER = "[tool result unavailable during model fallback]"


def normalize_model_history(
    messages: list[AnyMessage], model: BaseChatModel
) -> list[AnyMessage]:
    """Remove Gemini-only message metadata when targeting another provider."""
    if isinstance(model, ChatGoogleGenerativeAI):
        return messages
    normalized = messages
    keys = {"function_call", "__gemini_function_call_thought_signatures__"}
    for i, message in enumerate(messages):
        if isinstance(message, AIMessage) and keys.intersection(
            message.additional_kwargs
        ):
            if normalized is messages:
                normalized = list(messages)
            normalized[i] = message.model_copy(
                update={
                    "additional_kwargs": {
                        key: value
                        for key, value in message.additional_kwargs.items()
                        if key not in keys
                    }
                }
            )
    return normalized


def repair_tool_call_ids(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Insert synthetic ToolMessages for any tool_call_id without a response."""
    repaired: list[AnyMessage] = list(messages)
    i = 0
    while i < len(repaired):
        message = repaired[i]
        tool_calls = getattr(message, "tool_calls", None) or []
        if isinstance(message, AIMessage) and tool_calls:
            expected_ids = [tc.get("id") for tc in tool_calls if tc.get("id")]
            seen_ids: set[str] = set()
            j = i + 1
            while j < len(repaired) and isinstance(repaired[j], ToolMessage):
                seen_ids.add(repaired[j].tool_call_id)
                j += 1
            for tool_call_id in expected_ids:
                if tool_call_id in seen_ids:
                    continue
                logger.warning(
                    "Inserting placeholder ToolMessage for dangling tool_call_id=%s",
                    tool_call_id,
                )
                repaired.insert(
                    j,
                    ToolMessage(
                        tool_call_id=tool_call_id,
                        content=MISSING_TOOL_RESULT_PLACEHOLDER,
                    ),
                )
                j += 1
            i = j
            continue
        i += 1
    return repaired


class ModelFallbackState(AgentState):
    """Keep primary timeouts local to one agent invocation."""

    model_fallback_timeouts: NotRequired[
        Annotated[dict[int, ModelAttemptTimeoutError], UntrackedValue, PrivateStateAttr]
    ]


class RepairingModelFallbackMiddleware(ModelFallbackMiddleware):
    """Normalize model history and repair dangling tool calls on fallback."""

    state_schema = ModelFallbackState

    def __init__(
        self,
        first_model: str | BaseChatModel,
        *additional_models: str | BaseChatModel,
        primary_model: BaseChatModel | None = None,
    ):
        """Configure fallback models and an optional initialized primary model."""
        super().__init__(first_model, *additional_models)
        self.primary_model = primary_model

    def before_agent(self, state: AgentState, runtime: Any) -> dict[str, Any]:
        """Reset primary timeouts for each new agent run."""
        return {"model_fallback_timeouts": {}}

    async def abefore_agent(self, state: AgentState, runtime: Any) -> dict[str, Any]:
        """Reset primary timeouts for each new asynchronous agent run."""
        return self.before_agent(state, runtime)

    def _model_chain(
        self, request: ModelRequest
    ) -> tuple[BaseChatModel | None, list[BaseChatModel]]:
        """Return the primary model and fallbacks to use for this request."""
        return self.primary_model, self.models

    def _on_fallback(self, request: ModelRequest) -> None:
        """Run when the primary model failed and fallbacks are about to be tried."""

    def _repaired_request(self, request: ModelRequest) -> ModelRequest:
        repaired_messages = repair_tool_call_ids(request.messages)
        if repaired_messages is request.messages or len(repaired_messages) == len(
            request.messages
        ):
            return request
        return request.override(messages=repaired_messages)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse | AIMessage:
        """Try fallback models in sequence, repairing history before each fallback."""
        if request.messages:
            last_message = request.messages[-1]
            if isinstance(last_message, AIMessage) and not last_message.tool_calls:
                return ModelResponse(result=[last_message])
        primary_model, fallback_models = self._model_chain(request)
        if primary_model is not None:
            request = request.override(model=primary_model)
        timeouts = cast(ModelFallbackState, request.state or {}).get(
            "model_fallback_timeouts", {}
        )
        primary_id = id(request.model)
        last_exception: Exception
        if primary_id in timeouts:
            last_exception = timeouts[primary_id]
        else:
            try:
                return handler(
                    request.override(
                        messages=normalize_model_history(
                            request.messages, request.model
                        )
                    )
                )
            except Exception as e:
                last_exception = e
                if isinstance(e, ModelAttemptTimeoutError):
                    timeouts[primary_id] = e

        if fallback_models:
            self._on_fallback(request)
        for fallback_model in fallback_models:
            repaired = self._repaired_request(request)
            try:
                return handler(
                    repaired.override(
                        model=fallback_model,
                        messages=normalize_model_history(
                            repaired.messages, fallback_model
                        ),
                    )
                )
            except Exception as e:
                last_exception = e
                continue

        raise last_exception

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | AIMessage:
        """Try fallback models in sequence, repairing history before each fallback."""
        if request.messages:
            last_message = request.messages[-1]
            if isinstance(last_message, AIMessage) and not last_message.tool_calls:
                return ModelResponse(result=[last_message])
        primary_model, fallback_models = self._model_chain(request)
        if primary_model is not None:
            request = request.override(model=primary_model)
        timeouts = cast(ModelFallbackState, request.state or {}).get(
            "model_fallback_timeouts", {}
        )
        primary_id = id(request.model)
        last_exception: Exception
        if primary_id in timeouts:
            last_exception = timeouts[primary_id]
        else:
            try:
                return await handler(
                    request.override(
                        messages=normalize_model_history(
                            request.messages, request.model
                        )
                    )
                )
            except Exception as e:
                last_exception = e
                if isinstance(e, ModelAttemptTimeoutError):
                    timeouts[primary_id] = e

        if fallback_models:
            self._on_fallback(request)
        for fallback_model in fallback_models:
            repaired = self._repaired_request(request)
            try:
                return await handler(
                    repaired.override(
                        model=fallback_model,
                        messages=normalize_model_history(
                            repaired.messages, fallback_model
                        ),
                    )
                )
            except Exception as e:
                last_exception = e
                continue

        raise last_exception


__all__ = [
    "RepairingModelFallbackMiddleware",
    "repair_tool_call_ids",
    "MISSING_TOOL_RESULT_PLACEHOLDER",
]
