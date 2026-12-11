"""Summarization middleware with shared model retry and fallback behavior."""

from typing import Any

from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.messages.utils import get_buffer_string
from langchain_core.runnables import Runnable

from src.middleware.legal_handoff_middleware import filter_legal_messages

_TOOL_SUMMARY_LIMIT = 500
_TOOL_SUMMARY_PREFIX = "[tool result truncated for summary; re-fetch if needed] "


def _compact_tool_results(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Copy summary history with long tool results replaced by bounded references."""
    compacted = []
    calls: dict[str | None, ToolCall] = {}
    for message in messages:
        if isinstance(message, AIMessage):
            calls.update((call["id"], call) for call in message.tool_calls)
        if isinstance(message, ToolMessage) and len(message.text) > _TOOL_SUMMARY_LIMIT:
            call = calls.get(message.tool_call_id)
            name = message.name or (call["name"] if call else "unknown tool")
            args = call["args"] if call else {}
            fields = [key for key in ("command", "query", "path", "url") if key in args]
            header = _TOOL_SUMMARY_PREFIX + name[:64]
            excerpt = message.text[:300]
            if fields:
                budget = (_TOOL_SUMMARY_LIMIT - len(header) - len(excerpt) - 1) // len(
                    fields
                )
                header += "".join(f" {key}={args[key]}"[:budget] for key in fields)
            message = message.model_copy(update={"content": f"{header}\n{excerpt}"})
        compacted.append(message)
    return compacted


class CustomSummarizationMiddleware(SummarizationMiddleware):
    """Use a custom runnable for summary generation."""

    def __init__(self, *args: Any, summary_model: Runnable, **kwargs: Any) -> None:
        """Initialize the middleware with a separate summary-generation runnable."""
        super().__init__(*args, **kwargs)
        self.summary_model = summary_model

    def _first_human_message(self, messages: list[AnyMessage]) -> AnyMessage | None:
        """Return the first HumanMessage in the thread, if any."""
        for m in messages:
            if isinstance(m, HumanMessage):
                return m
        return None

    def _create_summary(self, messages_to_summarize: list[AnyMessage]) -> str:
        """Generate a summary using the configured retry/fallback summary model."""
        if not messages_to_summarize:
            return "No previous conversation history."

        trimmed_messages = self._trim_messages_for_summary(messages_to_summarize)
        if not trimmed_messages:
            return "Previous conversation was too long to summarize."

        # Pin the first HumanMessage so the original request survives summarization.
        first_human = self._first_human_message(messages_to_summarize)
        if first_human is not None and first_human not in trimmed_messages:
            trimmed_messages = [first_human, *trimmed_messages]

        summary_messages = _compact_tool_results(trimmed_messages)
        formatted_messages = get_buffer_string(filter_legal_messages(summary_messages))

        try:
            response = self.summary_model.invoke(
                self.summary_prompt.format(messages=formatted_messages).rstrip(),
                config={"metadata": {"lc_source": "summarization"}},
            )
            return response.text.strip()
        except Exception as e:
            return f"Error generating summary: {e!s}"

    async def _acreate_summary(self, messages_to_summarize: list[AnyMessage]) -> str:
        """Generate a summary using the configured retry/fallback summary model."""
        if not messages_to_summarize:
            return "No previous conversation history."

        trimmed_messages = self._trim_messages_for_summary(messages_to_summarize)
        if not trimmed_messages:
            return "Previous conversation was too long to summarize."

        # Pin the first HumanMessage so the original request survives summarization.
        first_human = self._first_human_message(messages_to_summarize)
        if first_human is not None and first_human not in trimmed_messages:
            trimmed_messages = [first_human, *trimmed_messages]

        summary_messages = _compact_tool_results(trimmed_messages)
        formatted_messages = get_buffer_string(filter_legal_messages(summary_messages))

        try:
            response = await self.summary_model.ainvoke(
                self.summary_prompt.format(messages=formatted_messages).rstrip(),
                config={"metadata": {"lc_source": "summarization"}},
            )
            return response.text.strip()
        except Exception as e:
            return f"Error generating summary: {e!s}"


__all__ = ["CustomSummarizationMiddleware"]
