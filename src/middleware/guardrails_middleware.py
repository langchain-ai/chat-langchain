"""Lenient guardrails middleware to filter only egregious misuse."""

import asyncio
import logging
import os
import random
import re
import shlex
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal

import langsmith as ls
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    hook_config,
)
from langchain.agents.middleware.types import ToolCallRequest
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables.config import var_child_runnable_config
from langchain_core.tools import BaseTool
from langgraph.runtime import Runtime
from langsmith import Client
from typing_extensions import NotRequired, TypedDict

from src.middleware.legal_handoff_middleware import filter_legal_messages
from src.middleware.tool_retry_middleware import FILESYSTEM_TOOL
from src.prompts.guardrails_prompts import (
    fallback_rejection_message as _FALLBACK_REJECTION_MESSAGE,
)
from src.prompts.guardrails_prompts import (
    guardrails_system_prompt as _LOCAL_GUARDRAILS_SYSTEM_PROMPT,
)
from src.prompts.guardrails_prompts import (
    rejection_system_prompt as _REJECTION_SYSTEM_PROMPT,
)

logger = logging.getLogger(__name__)

# Dataset configuration for guardrails evaluation
GUARDRAILS_DATASET_NAME = "Chat-LangChain-Guardrails-Samples"
ALLOWED_SAMPLE_RATE = 0.01  # 1% of allowed queries go to dataset
GUARDRAILS_MAX_RETRIES = 2
GUARDRAILS_TIMEOUT_SECONDS = 10
_USE_LOCAL_PROMPTS = os.getenv("USE_LOCAL_PROMPTS", "").lower() in {
    "1",
    "true",
    "yes",
}
_USE_STAGING = (
    os.getenv("LANGSMITH_HOST_PROJECT_NAME") == "immanuel-chat-langchain-test"
    or os.getenv("LANGSMITH_ENV") == "dev"
)
_GUARDRAILS_PROMPT_HUB_NAME = (
    "public-chat-langchain-guardrails-test:staging"
    if _USE_STAGING
    else "public-chat-langchain-guardrails-test:production"
)

# Cache for dataset ID to avoid repeated lookups
_dataset_id_cache: str | None = None

# Classifier verdicts started in before_agent and awaited by the first model
# call of the same run. Keyed per run + current human message; entries that are
# never consumed (e.g. the run ended early) are dropped after this many seconds.
_PENDING_TTL_SECONDS = 300
# LangGraph does not stream "messages" events for model calls tagged nostream;
# the node's final message is still emitted when the model node finishes.
_NOSTREAM_TAG = "nostream"


def _pending_key(messages: list) -> tuple:
    """Identify this run's current turn in both before_agent and the model node."""
    run_part: tuple = ()
    try:
        from langgraph.config import get_config

        config = get_config()
        run_part = (
            (config.get("configurable") or {}).get("thread_id"),
            (config.get("metadata") or {}).get("run_id"),
        )
    except Exception:
        pass
    last_human = next(
        (m for m in reversed(messages) if isinstance(m, HumanMessage)), None
    )
    human_part = (
        getattr(last_human, "id", None) or str(getattr(last_human, "content", ""))[:500]
        if last_human is not None
        else None
    )
    return (*run_part, human_part)


_UNBOUND_TOOLS = frozenset(
    {
        "ls",
        "write_file",
        "edit_file",
        "glob",
        "grep",
        "execute",
        "delete",
        "task",
        "start_async_task",
        "check_async_task",
        "update_async_task",
        "cancel_async_task",
        "list_async_tasks",
    }
)
_SKILL_FILES = (
    "/skills/checkpointer-recipes/SKILL.md",
    "/skills/deep-agents-memory/SKILL.md",
    "/skills/docs-page-explanation/SKILL.md",
    "/skills/langchain-academy/SKILL.md",
    "/skills/langchain-v1-package-layout/SKILL.md",
    "/skills/langgraph-graph-api/SKILL.md",
    "/skills/model-provider-questions/SKILL.md",
)
# Tool calls the model produced, by id, so client-forged calls (e.g. an AI message
# with tool_calls sent as run input) are refused instead of executed.
_MODEL_TOOL_CALL_TTL_SECONDS = 3600.0


_DOCS_WORD = r"""(?:[a-zA-Z0-9_./:+,-]+|'[^']*'|"(?:[^"\\$`]|\\["\\`$])*")"""
_DOCS_STAGE = rf"{_DOCS_WORD}(?:[ \t]+{_DOCS_WORD})*"
_DOCS_COMMAND = re.compile(rf"{_DOCS_STAGE}(?:[ \t]*\|[ \t]*{_DOCS_STAGE})?")
_DOCS_TOKEN = re.compile(rf"{_DOCS_WORD}|\|")
_DOCS_PATH = re.compile(
    r"/(?:oss|langsmith|api-reference|openapi)(?:/[a-zA-Z0-9_.-]+)*/?"
    r"|/(?:build-overview|use-these-docs)\.mdx"
)
_HEAD_LINES = re.compile(r"-[0-9]+")
_RG_FLAGS = re.compile(r"-[inlFSsw]+")
_ROOT_RG_FLAGS = {"-l", "-il", "-li"}


def _docs_search_allowed(args: list[str]) -> bool:
    """Validate supported ripgrep options, a positional pattern, and explicit paths."""
    index = 0
    while index < len(args) and args[index].startswith("-"):
        flag = args[index]
        index += 1
        if flag == "-C":
            if index == len(args) or not re.fullmatch(r"[0-9]+", args[index]):
                return False
            index += 1
        elif not _RG_FLAGS.fullmatch(flag):
            return False

    if len(args) < index + 2:
        return False
    paths = args[index + 1 :]
    if "/" in paths:
        return paths == ["/"] and index == 1 and args[0] in _ROOT_RG_FLAGS
    return all(_docs_path_allowed(path) for path in paths)


def _docs_path_allowed(path: str) -> bool:
    """Allow only explicit virtual documentation paths without dot segments."""
    return bool(_DOCS_PATH.fullmatch(path)) and not {".", ".."}.intersection(
        path.split("/")
    )


def _docs_command_allowed(command: Any) -> bool:
    """Validate the complete docs command before sending it to MCP."""
    if not isinstance(command, str) or any(
        not char.isprintable() and char != "\t" for char in command
    ):
        return False
    command = command.strip(" \t")
    if not _DOCS_COMMAND.fullmatch(command):
        return False

    stages: list[list[str]] = [[]]
    for token in _DOCS_TOKEN.findall(command):
        if token == "|":
            stages.append([])
        else:
            stages[-1].append(shlex.split(token)[0])

    executable, *args = stages[0]
    if len(stages) == 2:
        tail, *tail_args = stages[1]
        if (
            executable != "rg"
            or tail != "head"
            or (
                tail_args
                and (len(tail_args) != 1 or not _HEAD_LINES.fullmatch(tail_args[0]))
            )
        ):
            return False

    if executable == "rg":
        return _docs_search_allowed(args)
    if executable == "head" and args and _HEAD_LINES.fullmatch(args[0]):
        args = args[1:]
    elif executable == "sed":
        if (
            len(args) != 3
            or args[0] != "-n"
            or not re.fullmatch(r"[0-9]+,[0-9]+p", args[1])
        ):
            return False
        args = args[2:]
    elif executable not in {"cat", "head"}:
        return False
    return bool(args) and all(_docs_path_allowed(path) for path in args)


def _seen_at(entry: Any) -> float:
    """When a remembered model tool call was seen (old entries are bare floats)."""
    return entry[0] if isinstance(entry, tuple) else float(entry)


def _same_tool(entry: Any, name: str | None) -> bool:
    """Whether a forwarded call uses the tool the model chose for that id."""
    return not isinstance(entry, tuple) or entry[1] is None or entry[1] == name


def _tool_name(tool: BaseTool | dict) -> str | None:
    """Read a tool name from a tool object or provider schema."""
    if isinstance(tool, dict):
        return tool.get("name") or tool.get("function", {}).get("name")
    return tool.name


class GuardrailsDecision(TypedDict):
    """Structured output for guardrails decision."""

    decision: Literal["ALLOWED", "BLOCKED"]
    explanation: str


def _normalize_decision(result: dict) -> GuardrailsDecision:
    """Normalize recognized classifier decisions and reject invalid values."""
    decision = result.get("decision")
    if not isinstance(decision, str):
        raise ValueError("Guardrails decision must be a string")

    decision = decision.strip().upper()
    if decision in ("ALLOW", "ALLOWED"):
        canonical_decision: Literal["ALLOWED", "BLOCKED"] = "ALLOWED"
    elif decision in ("BLOCK", "BLOCKED"):
        canonical_decision = "BLOCKED"
    else:
        raise ValueError(f"Unrecognized guardrails decision: {decision!r}")

    return {
        "decision": canonical_decision,
        "explanation": result.get("explanation", ""),
    }


class GuardrailsClassificationError(Exception):
    """Raised when guardrails classification fails after retries."""

    pass


class GuardrailsState(AgentState):
    """Extended state schema with off-topic flag."""

    off_topic_query: NotRequired[bool]


if _USE_LOCAL_PROMPTS:
    _GUARDRAILS_SYSTEM_PROMPT = _LOCAL_GUARDRAILS_SYSTEM_PROMPT
    guardrails_prompt_commit = None
    guardrails_prompt_source = "local:src/prompts/guardrails_prompts.py"
    logger.info("Using local guardrails prompt because USE_LOCAL_PROMPTS is enabled")
else:
    _langsmith_client = Client()
    try:
        _prompt_template = _langsmith_client.pull_prompt(_GUARDRAILS_PROMPT_HUB_NAME)
        _GUARDRAILS_SYSTEM_PROMPT = (
            _prompt_template.invoke({"messages": []}).messages[0].content
        )
        guardrails_prompt_commit = (_prompt_template.metadata or {}).get(
            "lc_hub_commit_hash"
        )
        guardrails_prompt_source = f"hub:{_GUARDRAILS_PROMPT_HUB_NAME}"
        logger.info(
            f"Loaded guardrails prompt from hub: {_GUARDRAILS_PROMPT_HUB_NAME} @ {(guardrails_prompt_commit or '')[:8]}"
        )
    except Exception:
        logger.warning(
            f"Failed to pull guardrails prompt from hub ({_GUARDRAILS_PROMPT_HUB_NAME}), falling back to local file"
        )
        _GUARDRAILS_SYSTEM_PROMPT = _LOCAL_GUARDRAILS_SYSTEM_PROMPT
        guardrails_prompt_commit = None
        guardrails_prompt_source = "local:src/prompts/guardrails_prompts.py"


_MAX_CLASSIFY_CHARS = 10_000


def _shorten_for_classification(content: Any) -> Any:
    """Keep very long inputs inside the classifier's token limit without losing the end.

    A huge message used to make the classifier call fail, and the fail-open path then
    let it through unchecked. Keep the start and the end, where instructions usually sit.
    """

    def clip(text: str) -> str:
        if len(text) <= _MAX_CLASSIFY_CHARS:
            return text
        half = _MAX_CLASSIFY_CHARS // 2
        return f"{text[:half]}\n[... {len(text) - 2 * half} characters omitted ...]\n{text[-half:]}"

    if isinstance(content, str):
        return clip(content)
    if isinstance(content, list):
        return [
            {**part, "text": clip(part["text"])}
            if isinstance(part, dict) and isinstance(part.get("text"), str)
            else part
            for part in content
        ]
    return content


class GuardrailsMiddleware(AgentMiddleware[GuardrailsState]):
    """Lenient guardrails to filter only egregious misuse."""

    state_schema = GuardrailsState

    def __init__(
        self,
        model: str | None = None,
        fallback_model: str | None = None,
        block_off_topic: bool = True,
        concurrent: bool = True,
    ):
        """Initialize guardrails with a primary classifier and fallback model."""
        super().__init__()
        if model is None:
            from src.agent.config import DEFAULT_MODEL, GUARDRAILS_MODEL

            model = GUARDRAILS_MODEL.id
            fallback_model = fallback_model or DEFAULT_MODEL.id
        elif fallback_model is None:
            from src.agent.config import DEFAULT_MODEL

            fallback_model = DEFAULT_MODEL.id

        self.llm = init_chat_model(model=model, temperature=0)
        self.classifier_llms = [(model, self.llm)]
        if fallback_model != model:
            self.classifier_llms.append(
                (fallback_model, init_chat_model(model=fallback_model, temperature=0))
            )
        self.block_off_topic = block_off_topic
        # Run the classifier alongside the first model call instead of before it.
        # The first call's tokens are held back (nostream) until the verdict is in,
        # and no tool runs before then because tools only run after the model node
        # returns. Saves the classifier's ~1s on every answer.
        self.concurrent = concurrent
        self._pending: dict[tuple, tuple[float, asyncio.Task]] = {}
        self._model_tool_calls: dict[str, tuple[float, str | None]] = {}
        logger.info(
            "GuardrailsMiddleware initialized with model chain: %s",
            " -> ".join(model_name for model_name, _ in self.classifier_llms),
        )

    async def _add_to_dataset(
        self, query: str, result: str, explanation: str, preview: str
    ) -> None:
        """Add query to dataset asynchronously using AsyncClient."""
        global _dataset_id_cache
        try:
            async with ls.AsyncClient() as client:
                # Get or create dataset (cache the ID)
                if _dataset_id_cache is None:
                    try:
                        dataset = await client.read_dataset(
                            dataset_name=GUARDRAILS_DATASET_NAME
                        )
                        _dataset_id_cache = str(dataset.id)
                    except Exception:
                        dataset = await client.create_dataset(
                            dataset_name=GUARDRAILS_DATASET_NAME,
                            description="Production samples for guardrails evaluation. Contains all blocked queries and 10% of allowed queries.",
                        )
                        _dataset_id_cache = str(dataset.id)

                await client.create_example(
                    dataset_id=_dataset_id_cache,
                    inputs={"query": query},
                    outputs={
                        "expected_result": result,
                        "explanation": explanation,
                    },
                )
                logger.debug(f"Added {result} query to dataset: {preview}...")
        except Exception as e:
            logger.warning(f"Failed to add query to dataset: {e}")

    async def _generate_rejection_message(self, content) -> AIMessage:
        """Generate a friendly rejection message for off-topic queries."""
        prompt = [
            SystemMessage(content=_REJECTION_SYSTEM_PROMPT),
            HumanMessage(content=self._build_rejection_content(content)),
        ]

        try:
            response = await asyncio.wait_for(
                self.llm.ainvoke(prompt),
                timeout=GUARDRAILS_TIMEOUT_SECONDS,
            )
            return AIMessage(id=response.id, content=response.content)
        except Exception as e:
            logger.error(f"Error generating rejection message: {e}")
            return AIMessage(content=_FALLBACK_REJECTION_MESSAGE)

    @hook_config(can_jump_to=["end"])
    async def abefore_agent(
        self, state: GuardrailsState, runtime: Runtime
    ) -> dict[str, Any] | None:
        """Start the concurrent guardrails check or await it before processing."""
        if not getattr(self, "concurrent", False):
            return await self._decide(state)
        messages = state.get("messages", [])
        if not messages:
            return None
        now = time.monotonic()
        for key, (started, task) in list(self._pending.items()):
            if now - started > _PENDING_TTL_SECONDS:
                self._pending.pop(key, None)
                task.cancel()
        self._pending[_pending_key(messages)] = (
            now,
            asyncio.create_task(self._decide_concurrently(state)),
        )
        return None

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Omit unavailable tools and remember calls produced by the model."""
        request = request.override(
            tools=[
                tool for tool in request.tools if _tool_name(tool) not in _UNBOUND_TOOLS
            ]
        )
        return self._remember_tool_calls(handler(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | AIMessage:
        """Await this turn's guardrails verdict alongside the first model call."""
        request = request.override(
            tools=[
                tool for tool in request.tools if _tool_name(tool) not in _UNBOUND_TOOLS
            ]
        )
        pending = getattr(self, "_pending", None)
        entry = pending.pop(_pending_key(request.messages), None) if pending else None
        if entry is None:
            return self._remember_tool_calls(await handler(request))
        verdict_task = entry[1]

        config = var_child_runnable_config.get() or {}
        token = var_child_runnable_config.set(
            {**config, "tags": [*(config.get("tags") or []), _NOSTREAM_TAG]}
        )
        try:
            model_task = asyncio.create_task(handler(request))
        finally:
            var_child_runnable_config.reset(token)

        try:
            verdict, decision = await verdict_task
            if decision is not None:
                self._track_decision_metadata(decision)
        except Exception:
            logger.exception("Guardrails check failed; allowing query.")
            verdict = None

        if verdict and verdict.get("jump_to") == "end":
            model_task.cancel()
            try:
                await model_task
            except BaseException:
                pass
            return ModelResponse(result=list(verdict.get("messages") or []))

        return self._remember_tool_calls(await model_task)

    def _remember_tool_calls(self, response: Any) -> Any:
        """Record the ids of tool calls the model itself produced."""
        known = getattr(self, "_model_tool_calls", None)
        if known is None:
            known = self._model_tool_calls = {}
        now = time.monotonic()
        if len(known) > 10_000:
            for key, entry in list(known.items()):
                if now - _seen_at(entry) > _MODEL_TOOL_CALL_TTL_SECONDS:
                    known.pop(key, None)
        messages = (
            response.result if isinstance(response, ModelResponse) else [response]
        )
        for message in messages or []:
            for call in getattr(message, "tool_calls", None) or []:
                if call.get("id"):
                    known[call["id"]] = (now, call.get("name"))
        return response

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[Any]],
    ) -> Any:
        """Allow only shipped skill reads and refuse calls the model did not make."""
        call = request.tool_call or {}
        name, call_id = call.get("name"), call.get("id")
        if name in _UNBOUND_TOOLS or (
            name == "read_file"
            and (call.get("args") or {}).get("file_path") not in _SKILL_FILES
        ):
            logger.warning("Guardrails refused blocked tool %s", name)
            return ToolMessage(
                content=f"Error: the {name} tool is not available.",
                tool_call_id=call_id or "",
                name=name,
                status="error",
            )
        known = getattr(self, "_model_tool_calls", None) or {}
        entry = known.get(call_id) if call_id else None
        # Bind the id to the tool name the model chose: a replayed real id with a
        # different tool is forged. (Args aren't bound: retry middleware rewrites them.)
        if (
            entry is None
            or time.monotonic() - _seen_at(entry) > _MODEL_TOOL_CALL_TTL_SECONDS
            or not _same_tool(entry, name)
        ):
            logger.warning(
                "Guardrails refused tool call %s (%s) not made by the model",
                call_id,
                name,
            )
            return ToolMessage(
                content="Error: this tool call was not made by the assistant and was not run.",
                tool_call_id=call_id or "",
                name=name,
                status="error",
            )
        if name == FILESYSTEM_TOOL and not _docs_command_allowed(
            (call.get("args") or {}).get("command")
        ):
            logger.warning("Guardrails refused docs filesystem command")
            return ToolMessage(
                content="Error: that path is outside the documentation tree and was not run.",
                tool_call_id=call_id or "",
                name=name,
                status="error",
            )
        return await handler(request)

    async def _decide_concurrently(
        self, state: GuardrailsState
    ) -> tuple[dict[str, Any] | None, GuardrailsDecision | None]:
        """Keep classification and its metadata inside an open trace span."""
        with ls.trace("GuardrailsClassifier", run_type="chain") as run:
            verdict = await self._decide(state)
            decision: GuardrailsDecision | None = None
            if "guardrails_result" in run.metadata:
                decision = {
                    "decision": run.metadata["guardrails_result"],
                    "explanation": run.metadata["guardrails_explanation"],
                }
            return verdict, decision

    async def _decide(self, state: GuardrailsState) -> dict[str, Any] | None:
        """Classify the current query; return the state update for its verdict."""
        messages = state.get("messages", [])
        if not messages:
            return None

        # Extract the current query for all checks below.
        last_message = messages[-1]
        last_content = (
            last_message.content
            if hasattr(last_message, "content")
            else str(last_message)
        )
        safe_last_content = self._content_to_safe_text(last_content)
        query_preview = safe_last_content[:100]

        # One classifier, every turn. Covers topic relevance + zero-tolerance
        # categories (NSFW, fiction, harmful-use-case, prompt-extraction,
        # social-pressure). The prompt's lenient follow-up rules keep legit
        # mid-conversation follow-ups ("show in Python", "3rd one") ALLOWED,
        # while zero-tolerance bullets override the default ALLOW.
        try:
            guardrails_decision = await self._classify_query(messages)
        except GuardrailsClassificationError:
            logger.error("Guardrails check failed after retries; allowing query.")
            return {"off_topic_query": False}

        decision = guardrails_decision["decision"]
        explanation = guardrails_decision["explanation"]

        # Track in LangSmith metadata
        self._track_decision_metadata(guardrails_decision)

        # Sample to dataset for evaluation (100% blocked, 10% allowed)
        if decision == "BLOCKED" or random.random() < ALLOWED_SAMPLE_RATE:
            asyncio.create_task(
                self._add_to_dataset(
                    safe_last_content,
                    decision,
                    explanation,
                    query_preview,
                )
            )

        # Handle allowed queries
        if decision == "ALLOWED":
            logger.info("Query validated: %s", explanation)
            return None

        # Handle blocked queries
        logger.warning(
            "Off-topic query detected: %s... Reason: %s",
            query_preview,
            explanation,
        )

        if not self.block_off_topic:
            logger.info(
                "Off-topic query detected but block_off_topic=False, allowing..."
            )
            return None

        # Generate rejection and block
        off_topic_message = await self._generate_rejection_message(last_content)
        return {
            "messages": [off_topic_message],
            "off_topic_query": True,
            "jump_to": "end",
        }

    def _content_to_safe_text(self, content) -> str:
        """Convert multimodal content to text without leaking encoded media."""
        if isinstance(content, str):
            return content

        if not isinstance(content, list):
            return str(content)

        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
                continue

            if not isinstance(block, dict):
                continue

            block_type = block.get("type")
            if block_type == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif block_type in ("image_url", "input_image"):
                parts.append("[image attached]")
            elif block_type:
                parts.append(f"[{block_type} attached]")

        return " ".join(part for part in parts if part).strip()

    def _build_rejection_content(self, content) -> str | list:
        """Build rejection prompt while preserving images for vision-capable models."""
        instruction = (
            "The user asked the following request. Consider both the text and any "
            "attached images, then generate a brief, friendly response explaining "
            "this is outside your scope."
        )

        if not isinstance(content, list):
            return f"{instruction}\n\nUser request: {content}"

        blocks: list[Any] = [{"type": "text", "text": instruction}]
        for block in content:
            if isinstance(block, str):
                blocks.append({"type": "text", "text": block})
            elif isinstance(block, dict):
                blocks.append(block)

        blocks.append(
            {
                "type": "text",
                "text": (
                    "Generate a brief, friendly response explaining this is outside "
                    "your scope."
                ),
            }
        )
        return blocks

    def _content_has_media(self, content) -> bool:
        """Return whether content contains non-text multimodal blocks."""
        if not isinstance(content, list):
            return False

        return any(
            isinstance(block, dict) and block.get("type") not in (None, "text")
            for block in content
        )

    def _build_guardrails_content(self, content, context_section: str) -> str | list:
        """Build classifier input while preserving image blocks for vision models."""
        instruction = (
            "Classify this user query for the LangChain documentation assistant. "
            "Consider both the text and any attached images. "
            "Return both the decision and one concise sentence explaining why."
        )

        if context_section:
            instruction += context_section

        if not isinstance(content, list):
            return f"{instruction}\n\nUser query: {content}"

        blocks: list[Any] = [{"type": "text", "text": instruction}]
        for block in content:
            if isinstance(block, str):
                blocks.append({"type": "text", "text": block})
            elif isinstance(block, dict):
                blocks.append(block)

        return blocks

    def _extract_message_text(self, msg) -> str | None:
        """Extract plain text content from a message."""
        content = getattr(msg, "content", None)
        if not content:
            return None

        if isinstance(content, str):
            return content.strip() or None

        # Handle list content (extract text blocks only)
        if isinstance(content, list):
            parts = [
                b if isinstance(b, str) else b.get("text", "")
                for b in content
                if isinstance(b, str)
                or (isinstance(b, dict) and b.get("type") == "text")
            ]
            return " ".join(parts).strip() or None

        return None

    async def _classify_query(self, messages: list) -> GuardrailsDecision:
        """Classify query or raise GuardrailsClassificationError after retries."""
        messages = filter_legal_messages(messages)
        # Extract the current query (last human message)
        current_message = None
        current_query = None
        for msg in reversed(messages):
            if (
                isinstance(msg, HumanMessage)
                and msg.additional_kwargs.get("lc_source") != "summarization"
            ):
                current_message = msg
                current_query = self._extract_message_text(msg)
                if current_query or self._content_has_media(
                    getattr(msg, "content", None)
                ):
                    break

        if current_message is None or (
            not current_query
            and not self._content_has_media(getattr(current_message, "content", None))
        ):
            return {
                "decision": "ALLOWED",
                "explanation": "No human query was available to classify.",
            }

        # Build context from previous human messages (for follow-up detection)
        prior_queries = []
        for msg in reversed(messages[:-1]):  # Exclude current message
            if (
                isinstance(msg, HumanMessage)
                and msg.additional_kwargs.get("lc_source") != "summarization"
            ):
                text = self._extract_message_text(msg)
                if text:
                    prior_queries.append(text[:200])  # Truncate for brevity
                    if len(prior_queries) == 3:
                        break

        # Build the classification prompt
        context_section = ""
        if prior_queries:
            recent = list(reversed(prior_queries))  # Restore chronological order.
            context_section = (
                "\n\nPrevious questions in this conversation:\n"
                + "\n".join(f"- {q}" for q in recent)
            )

        current_content = _shorten_for_classification(
            getattr(current_message, "content", current_query or "")
        )
        prompt = [
            SystemMessage(content=_GUARDRAILS_SYSTEM_PROMPT),
            HumanMessage(
                content=self._build_guardrails_content(current_content, context_section)
            ),
        ]

        last_exception: Exception | None = None

        for model_index, (model_name, llm) in enumerate(self.classifier_llms):
            structured_llm = llm.with_structured_output(GuardrailsDecision)

            for attempt in range(GUARDRAILS_MAX_RETRIES + 1):
                try:
                    result: Any = await asyncio.wait_for(
                        structured_llm.ainvoke(
                            prompt, config={"callbacks": [], "tags": ["guardrails"]}
                        ),
                        timeout=GUARDRAILS_TIMEOUT_SECONDS,
                    )
                    result = _normalize_decision(result)
                    if model_index > 0:
                        logger.info(
                            "Guardrails classification succeeded with fallback model: %s",
                            model_name,
                        )
                    return result
                except Exception as e:
                    last_exception = e
                    if attempt < GUARDRAILS_MAX_RETRIES:
                        logger.warning(
                            "Guardrails classification failed with %s attempt %s/%s: %s. Retrying...",
                            model_name,
                            attempt + 1,
                            GUARDRAILS_MAX_RETRIES + 1,
                            e,
                        )
                        continue

                    if model_index < len(self.classifier_llms) - 1:
                        next_model = self.classifier_llms[model_index + 1][0]
                        logger.error(
                            "Guardrails classification failed with %s after %s attempts: %s. Falling back to %s.",
                            model_name,
                            GUARDRAILS_MAX_RETRIES + 1,
                            e,
                            next_model,
                        )
                    else:
                        logger.error(
                            "Guardrails classification failed with %s after %s attempts: %s",
                            model_name,
                            GUARDRAILS_MAX_RETRIES + 1,
                            e,
                        )

        raise GuardrailsClassificationError(
            f"Guardrails classification failed after retries: {last_exception}"
        )

    def _track_decision_metadata(self, decision: GuardrailsDecision) -> None:
        """Add guardrails decision to LangSmith run metadata."""
        try:
            run_tree = ls.get_current_run_tree()
            if run_tree:
                run_tree.metadata["guardrails_result"] = decision["decision"]
                run_tree.metadata["guardrails_explanation"] = decision["explanation"]
        except Exception:
            pass  # Silently ignore if run tree is not available


__all__ = ["GuardrailsMiddleware", "GuardrailsClassificationError"]
