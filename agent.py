"""Managed Deep Agent entrypoint for Chat LangChain."""

import json
from collections.abc import Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolCall, ToolMessage
from managed_deepagents import define_deep_agent

from src.agent.config import (
    DEFAULT_MODEL,
    GUARDRAILS_MODEL,
    model_arm_pin_middleware,
    model_fallback_middleware,
    model_retry_middleware,
    summarization_model,
    tool_retry_middleware,
)
from src.middleware.guardrails_middleware import GuardrailsMiddleware
from src.middleware.ingress_guards_middleware import IngressGuardsMiddleware
from src.middleware.legal_handoff_middleware import LegalHandoffMiddleware
from src.middleware.link_validation_middleware import LinkValidationMiddleware
from src.middleware.reply_language_middleware import ReplyLanguageMiddleware
from src.middleware.search_result_trim_middleware import SearchResultTrimMiddleware
from src.middleware.summarization_middleware import CustomSummarizationMiddleware
from src.middleware.tool_name_repair_middleware import ToolNameRepairMiddleware
from src.prompts.context_summary_prompt import context_summary_prompt
from src.tools.integration_tools import read_integration_page
from src.tools.pricing_tools import fetch_langchain_pricing
from src.tools.pylon_tools import get_support_article_content, search_support_articles
from src.utils.trace_root_metadata import build_docs_agent_trace_metadata


class _PriorToolResultMiddleware(AgentMiddleware):
    """Clear large prior-turn tool results from model requests."""

    def _filter_request(self, request: ModelRequest) -> ModelRequest:
        messages = request.messages
        last_user = next(
            (
                i
                for i in range(len(messages) - 1, -1, -1)
                if isinstance(messages[i], HumanMessage)
            ),
            0,
        )
        calls: dict[str | None, ToolCall] = {}
        filtered = None
        for i, message in enumerate(messages[:last_user]):
            if isinstance(message, AIMessage):
                calls.update((call["id"], call) for call in message.tool_calls)
            if not isinstance(message, ToolMessage) or len(message.text) <= 500:
                continue
            call = calls.get(message.tool_call_id)
            source = message.name or "Tool"
            if call is not None:
                source = f"{call['name']}({json.dumps(call['args'])})"
            if filtered is None:
                filtered = list(messages)
            filtered[i] = message.model_copy(
                update={
                    "content": f"{source}: result cleared to save context. Call the tool again to retrieve it."
                }
            )
        if filtered is None:
            return request
        return request.override(messages=filtered)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(self._filter_request(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(self._filter_request(request))


# The MCP docs tools are declared in tools/mcp.py so the managed runtime
# owns client lifecycle and appends those tools during compilation.
docs_agent_tools = [
    search_support_articles,
    get_support_article_content,
    fetch_langchain_pricing,
    read_integration_page,
]

docs_agent_middleware = [
    # Pin this thread's model arm (default vs post-trained model) before any
    # other hook can end the turn; model_fallback_middleware runs that arm.
    model_arm_pin_middleware,
    # Cap oversized user input (was auth.py). Trace metadata is applied via
    # define_deep_agent(metadata=...) so it lands on the LangSmith root run.
    IngressGuardsMiddleware(),
    # Legal and contract questions (DPA, SCC, BAA, amendments) get a fixed
    # handoff before the classifier or model can confirm legal terms.
    LegalHandoffMiddleware(),
    GuardrailsMiddleware(
        model=GUARDRAILS_MODEL.id,
        fallback_model=DEFAULT_MODEL.id,
        block_off_topic=True,
    ),
    LinkValidationMiddleware(),
    CustomSummarizationMiddleware(
        model=DEFAULT_MODEL.id,
        summary_model=summarization_model,
        trigger=("tokens", 130_000),
        keep=("tokens", 30_000),
        summary_prompt=context_summary_prompt,
        trim_tokens_to_summarize=None,
    ),
    _PriorToolResultMiddleware(),
    tool_retry_middleware,
    # Docs search returns whole chunks; keep metadata plus short snippets
    # (pages are read with the filesystem tool anyway).
    SearchResultTrimMiddleware(),
    # Short non-Latin-script questions with English terms got English replies
    # despite the prompt rule; name the reply language per model call.
    ReplyLanguageMiddleware(),
    ToolNameRepairMiddleware(),
    # Runs the pinned arm's primary model, then its fallback chain.
    model_fallback_middleware,
    model_retry_middleware,
]

agent = define_deep_agent(
    name="docs_agent",
    # Keep this literal so `mda deploy` can infer the provider package and
    # preflight GOOGLE_API_KEY. The fallback middleware supplies the bounded
    # primary model at call time.
    model="google_genai:gemini-3.5-flash-lite",
    tools=docs_agent_tools,
    middleware=docs_agent_middleware,
    metadata=build_docs_agent_trace_metadata(),
)
