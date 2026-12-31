"""Tell the model where Support Portal users can open a ticket."""

from collections.abc import Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import HumanMessage
from langgraph.config import get_config

_SURFACE_NOTE = (
    "[Surface: the user is chatting in the LangChain Support Portal assistant; "
    "a **Contact support** button appears below each of your replies.]"
)


def _with_surface_note(request: ModelRequest) -> ModelRequest:
    try:
        metadata = get_config().get("metadata") or {}
    except RuntimeError:
        return request
    if metadata.get("source_type") != "Support-Portal":
        return request

    for index in range(len(request.messages) - 1, -1, -1):
        message = request.messages[index]
        if not isinstance(message, HumanMessage):
            continue
        if _SURFACE_NOTE in message.text:
            return request
        content = message.content
        note = "\n\n" + _SURFACE_NOTE
        updated = (
            content + note
            if isinstance(content, str)
            else [*content, {"type": "text", "text": note}]
        )
        messages = list(request.messages)
        messages[index] = message.model_copy(update={"content": updated})
        return request.override(messages=messages)
    return request


class SupportPortalMiddleware(AgentMiddleware):
    """Add a model-only note for Support Portal requests."""

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Tell the model where the portal's ticket button appears."""
        return handler(_with_surface_note(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Tell the async model where the portal's ticket button appears."""
        return await handler(_with_surface_note(request))
