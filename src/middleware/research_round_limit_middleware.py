"""Limit the docs assistant to three research rounds per turn."""

from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Annotated

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.agents.middleware.types import AgentState, PrivateStateAttr
from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime
from typing_extensions import NotRequired

_MAX_RESEARCH_ROUNDS = 3


class ResearchRoundState(AgentState):
    """Keep the round count independent of summarized messages."""

    research_rounds: NotRequired[Annotated[int, PrivateStateAttr]]


class ResearchRoundLimitMiddleware(AgentMiddleware[ResearchRoundState]):
    """Disable research tools after the third round of a user turn."""

    state_schema = ResearchRoundState

    def before_agent(self, state: ResearchRoundState, runtime: Runtime) -> dict:
        """Start each turn with a fresh budget."""
        return {"research_rounds": 0}

    async def abefore_agent(self, state: ResearchRoundState, runtime: Runtime) -> dict:
        """Start each asynchronous turn with a fresh budget."""
        return self.before_agent(state, runtime)

    def after_model(self, state: ResearchRoundState, runtime: Runtime) -> dict | None:
        """Count each assistant message with tool calls once."""
        message = state["messages"][-1]
        if isinstance(message, AIMessage) and message.tool_calls:
            return {"research_rounds": state.get("research_rounds", 0) + 1}
        return None

    async def aafter_model(
        self, state: ResearchRoundState, runtime: Runtime
    ) -> dict | None:
        """Count each asynchronous assistant message with tool calls once."""
        return self.after_model(state, runtime)

    def _limit_reached(self, request: ModelRequest) -> bool:
        return request.state.get("research_rounds", 0) >= _MAX_RESEARCH_ROUNDS

    def _final_response(self, response: ModelResponse) -> ModelResponse:
        messages = [
            message.model_copy(
                update={
                    "content": message.text.strip()
                    or "I couldn't retrieve enough documentation to answer.",
                    "tool_calls": [],
                    "invalid_tool_calls": [],
                    "additional_kwargs": {},
                }
            )
            if isinstance(message, AIMessage)
            and (message.tool_calls or message.invalid_tool_calls)
            else message
            for message in response.result
        ]
        return replace(response, result=messages)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Call the model without tools once the research budget is spent."""
        if self._limit_reached(request):
            return self._final_response(
                handler(request.override(tools=[], tool_choice=None))
            )
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Call the async model without tools once the research budget is spent."""
        if self._limit_reached(request):
            return self._final_response(
                await handler(request.override(tools=[], tool_choice=None))
            )
        return await handler(request)
