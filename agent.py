"""Managed Deep Agent entrypoint for Chat LangChain."""

from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT
from langchain.agents.middleware import AgentMiddleware, ModelRequest
from langchain_core.messages import SystemMessage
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
from src.prompts.docs_agent_prompt import PLAN_ACTIVATION_GUIDANCE
from src.tools.integration_tools import read_integration_page
from src.tools.pricing_tools import fetch_langchain_pricing
from src.tools.pylon_tools import get_support_article_content, search_support_articles
from src.utils.trace_root_metadata import build_docs_agent_trace_metadata


class PlanActivationMiddleware(AgentMiddleware):
    """Supply activation guidance when managed context serves older instructions."""

    def _with_guidance(self, request: ModelRequest) -> ModelRequest:
        message = request.system_message or SystemMessage(content=[])
        if PLAN_ACTIVATION_GUIDANCE in message.text:
            return request
        content = message.content
        blocks = (
            [{"type": "text", "text": content}] if isinstance(content, str) else content
        )
        message = message.model_copy(
            update={
                "content": [
                    *blocks,
                    {"type": "text", "text": "\n\n" + PLAN_ACTIVATION_GUIDANCE},
                ]
            }
        )
        return request.override(system_message=message)

    def wrap_model_call(self, request, handler):
        """Pass activation guidance to the synchronous model handler."""
        return handler(self._with_guidance(request))

    async def awrap_model_call(self, request, handler):
        """Pass activation guidance to the asynchronous model handler."""
        return await handler(self._with_guidance(request))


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
    tool_retry_middleware,
    # Docs search returns whole chunks; keep metadata plus short snippets
    # (pages are read with the filesystem tool anyway).
    SearchResultTrimMiddleware(),
    # Short non-Latin-script questions with English terms got English replies
    # despite the prompt rule; name the reply language per model call.
    ReplyLanguageMiddleware(),
    PlanActivationMiddleware(),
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
    subagents=[
        {
            "name": "general-purpose",
            "async": True,
            "description": GENERAL_PURPOSE_SUBAGENT["description"],
            "system_prompt": (
                GENERAL_PURPOSE_SUBAGENT["system_prompt"]
                + "\n\nReplace user-pasted API keys, tokens, and other credentials "
                "with placeholders such as YOUR_API_KEY_HERE whenever quoting their "
                "input. Redact any value that may be a secret."
            ),
            "skills": ["/skills/"],
            "middleware": docs_agent_middleware,
        },
    ],
    metadata=build_docs_agent_trace_metadata(),
)
