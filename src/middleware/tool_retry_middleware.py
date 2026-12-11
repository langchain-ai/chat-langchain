"""Retry and sanitize tool-call failures before they reach users."""

import asyncio
import json
import logging
import re
import shlex
from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

logger = logging.getLogger(__name__)

NO_RESULTS_MARKERS = (
    "no results found",
    "no result found",
)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

RETRYABLE_ERROR_MARKERS = (
    "bad gateway",
    "connection error",
    "connection reset",
    "gateway time-out",
    "gateway timeout",
    "service unavailable",
    "temporarily unavailable",
    "timed out",
    "timeout",
    "too many requests",
)


RG_VALUE_OPTIONS = {
    "-A",
    "-B",
    "-C",
    "-e",
    "-f",
    "-g",
    "-t",
    "-T",
    "-m",
    "--after-context",
    "--before-context",
    "--context",
    "--regexp",
    "--file",
    "--glob",
    "--iglob",
    "--type",
    "--type-not",
    "--max-count",
    "--encoding",
}
SHELL_WORD_PART = re.compile(r"""\\.|'[^']*'|"(?:\\.|[^"\\])*"|`""")
SHELL_TOKEN = re.compile(
    r"""(?:[^\s'"\\|;&<>()#]+|\\[^\n]|'[^']*'|"(?:\\.|[^"\\])*")+|&&|\|\||[|;]"""
)
SHELL_SEPARATORS = {"|", ";", "&&", "||"}
RG_PATTERN_OPTIONS = {"-e", "--regexp"}
RG_PATTERN_SOURCE_OPTIONS = RG_PATTERN_OPTIONS | {"-f", "--file"}


def _rg_pattern_indices(words: list[str]) -> list[int]:
    """Identify explicit patterns or the first positional pattern in a supported rg call."""
    patterns = []
    positional = None
    explicit_source = False
    options = True
    index = 1
    while index < len(words):
        word = words[index]
        if options and word == "--":
            options = False
        elif options and word.startswith("-") and word != "-":
            option, equals, _ = word.partition("=")
            if option in RG_VALUE_OPTIONS or option in {"-r", "--replace"}:
                if not equals:
                    index += 1
                    if index >= len(words):
                        return []
                if option in RG_PATTERN_OPTIONS:
                    patterns.append(index)
                explicit_source |= option in RG_PATTERN_SOURCE_OPTIONS
            elif word.startswith(("-e", "-f")) and not word.startswith("--"):
                if word.startswith("-e"):
                    patterns.append(index)
                explicit_source = True
            elif not re.fullmatch(r"-[nilsSFvcwoxqHuLN]+", word):
                return []
        elif positional is None:
            positional = index
        index += 1
    if not explicit_source and positional is not None:
        patterns.append(positional)
    return patterns


def _escape_pattern_backticks(token: str) -> str:
    """Escape unescaped backticks within double-quoted shell word parts."""
    return SHELL_WORD_PART.sub(
        lambda part: (
            re.sub(r"(\\.)|`", lambda match: match[1] or r"\`", part[0])
            if part[0].startswith('"')
            else part[0]
        ),
        token,
    )


def _rg_recursion_indices(segment: list[re.Match[str]], words: list[str]) -> list[int]:
    """Identify grep-style recursion flags that can safely be dropped."""
    if any(word == "-r" or word.split("=", 1)[0] == "--replace" for word in words):
        return []
    pending = []
    index = 1
    while index < len(words):
        word = words[index]
        if word == "--" or not word.startswith("-") or word == "-":
            break
        if re.fullmatch(r"-[nilr]+", word) and word.count("r") == 1 and len(word) > 2:
            token = segment[index]
            if token.group() == word:
                pending.append(index)
        elif re.fullmatch(r"-[nil]+", word):
            pass
        elif word in RG_VALUE_OPTIONS:
            index += 1
            if index >= len(words):
                pending = []
                break
        else:
            pending = []
            break
        index += 1
    return pending


def _shell_tokens(command: str) -> list[re.Match[str]]:
    """Tokenize supported shell syntax without skipping unknown characters."""
    tokens = list(SHELL_TOKEN.finditer(command))
    end = 0
    for token in tokens:
        if command[end : token.start()].strip():
            return []
        end = token.end()
    return [] if command[end:].strip() else tokens


def _normalize_docs_command(command: str) -> str:
    """Repair recognized ripgrep patterns and recursion flags without rebuilding shell text."""
    if any(char in command for char in "\n\r$"):
        return command
    tokens = _shell_tokens(command)
    if any(
        part[0] == "`"
        for token in tokens
        for part in SHELL_WORD_PART.finditer(token[0])
    ):
        return command

    replacements = []
    backtick_replacements = 0
    segments: list[list[re.Match[str]]] = [[]]
    for token in tokens:
        if token.group() in SHELL_SEPARATORS:
            segments.append([])
        else:
            segments[-1].append(token)
    for segment in segments:
        if not segment or segment[0].group() != "rg":
            continue
        try:
            words = [shlex.split(token.group())[0] for token in segment]
        except (ValueError, IndexError):
            return command
        for index in _rg_recursion_indices(segment, words):
            token = segment[index]
            words[index] = words[index].replace("r", "")
            replacements.append((token.start(), token.end(), words[index]))
        for index in _rg_pattern_indices(words):
            token = segment[index]
            escaped = _escape_pattern_backticks(token[0])
            if escaped != token[0]:
                replacements.append((token.start(), token.end(), escaped))
                backtick_replacements += 1
    if len(replacements) > backtick_replacements:
        logger.info("Normalized docs filesystem rg recursion flags")
    if backtick_replacements:
        logger.info("Escaped backticks in docs filesystem command")
    for start, end, replacement in sorted(replacements, reverse=True):
        command = command[:start] + replacement + command[end:]
    return command


def _has_sed_pattern_range(command: str) -> bool:
    """Detect a sed pattern-range print at the start of a shell segment."""
    tokens = [";", *(token[0] for token in _shell_tokens(command))]
    for previous, program, flag, script in zip(
        tokens, tokens[1:], tokens[2:], tokens[3:]
    ):
        if previous in SHELL_SEPARATORS and program == "sed" and flag == "-n":
            words = shlex.split(script)
            if words and re.fullmatch(
                r"/(?:\\.|[^/\\])*/\s*,\s*/(?:\\.|[^/\\])*/\s*p", words[0]
            ):
                return True
    return False


def _annotate_heading_only(result: ToolMessage, command: str) -> ToolMessage:
    """Append recovery guidance to a successful heading-only pattern-range read."""
    if result.status != "success":
        return result
    content = result.content
    text = result.text
    header, separator, stdout = text.partition("\n--- stdout ---\n")
    stdout = stdout.partition("\n--- stderr ---\n")[0]
    if (
        header != "exit: 0"
        or not separator
        or not re.fullmatch(r"#{1,6}[ \t]+\S[^\r\n]*", stdout.strip())
        or not _has_sed_pattern_range(command)
    ):
        return result

    note = (
        "The sed range may have ended on the heading because its end pattern also "
        "matched that line. Find the heading with rg -n, then read the section "
        "with a numeric range such as sed -n 'N,Mp'."
    )
    if isinstance(content, str):
        return result.model_copy(update={"content": content + "\n\n" + note})
    return result.model_copy(
        update={"content": [*content, {"type": "text", "text": note}]}
    )


# Docs MCP tools whose rare stalled calls are worth hedging. Prod (Nov 17-23):
# healthy search p99 ~3s, filesystem p99 ~5s, but ~1-2% of traces hit a call
# that stalls to the 10s client timeout, and the same call retried succeeds
# ~85-95% of the time. Starting one duplicate after HEDGE_AFTER_SECONDS rescues
# those stalls ~5s earlier without failing legitimately slow commands.
HEDGED_TOOLS = frozenset(
    {
        "langchainDocs_search_docs_by_lang_chain",
        "langchainDocs_query_docs_filesystem_docs_by_lang_chain",
    }
)
HEDGE_AFTER_SECONDS = 5.0

FILESYSTEM_TOOL = "langchainDocs_query_docs_filesystem_docs_by_lang_chain"
TIMEOUT_MARKERS = ("timed out", "timeout")
DOCS_TIMEOUT_ERROR = "Docs command timed out"


class HedgedTimeoutError(Exception):
    """Both the original docs call and its hedged duplicate timed out.

    Prod (Nov 21-28): when the duplicate of a docs filesystem command times
    out too, the command itself is too slow for the docs server (broad
    ``rg ... /`` or multi-pattern rg with pipes); ~39% of timeout-wasted
    seconds came from commands where every attempt timed out. Retrying those
    only adds another 10-15s, so they go straight back to the model.
    """


class ToolRetryMiddleware(AgentMiddleware[AgentState]):
    """Retry transient tool failures and return model-readable errors."""

    def __init__(
        self,
        max_attempts: int = 3,
        initial_delay: float = 0.5,
        backoff_factor: float = 2.0,
        hedge_after: float | None = HEDGE_AFTER_SECONDS,
    ):
        super().__init__()
        self.hedge_after = hedge_after
        self.max_attempts = max_attempts
        self.initial_delay = initial_delay
        self.backoff_factor = backoff_factor

    def _tool_name(self, request: ToolCallRequest) -> str:
        return request.tool_call.get("name", "unknown_tool")

    def _tool_call_id(self, request: ToolCallRequest) -> str:
        return request.tool_call.get("id", "")

    def _error_text(self, error: Exception) -> str:
        return str(error) or error.__class__.__name__

    def _status_code(self, error: Exception) -> int | None:
        status_code = getattr(error, "status_code", None)
        if isinstance(status_code, int):
            return status_code

        response = getattr(error, "response", None)
        response_status = getattr(response, "status_code", None)
        if isinstance(response_status, int):
            return response_status

        text = self._error_text(error)
        status_match = re.search(
            r"\b(?:HTTP|status(?:\s+code)?|error\s+code)[:= ]+"
            r"(429|500|502|503|504)\b",
            text,
            re.IGNORECASE,
        )
        if status_match:
            return int(status_match.group(1))

        return None

    def _is_no_results(self, error: Exception) -> bool:
        text = self._error_text(error).lower()
        return any(marker in text for marker in NO_RESULTS_MARKERS)

    def _is_timeout(self, error: BaseException) -> bool:
        text = (str(error) or error.__class__.__name__).lower()
        return any(marker in text for marker in TIMEOUT_MARKERS)

    def _timed_out_before(self, request: ToolCallRequest) -> bool:
        """True if this exact docs command already timed out in this thread."""
        state = request.state
        messages = state.get("messages", []) if isinstance(state, dict) else []
        if not messages:
            return False
        name = self._tool_name(request)
        args = request.tool_call.get("args", {})
        timed_out_ids = set()
        for message in messages:
            if isinstance(message, ToolMessage) and isinstance(message.content, str):
                if DOCS_TIMEOUT_ERROR in message.content:
                    timed_out_ids.add(message.tool_call_id)
        if not timed_out_ids:
            return False
        for message in messages:
            for call in getattr(message, "tool_calls", None) or []:
                if (
                    call.get("id") in timed_out_ids
                    and call.get("name") == name
                    and call.get("args") == args
                ):
                    return True
        return False

    def _docs_timeout_message(
        self, request: ToolCallRequest, repeated: bool = False
    ) -> ToolMessage:
        message = "The command exceeded the docs server's 10-second limit."
        if repeated:
            message = (
                "This exact command already timed out earlier in this "
                "conversation, so it was not run again."
            )
        return self._tool_message(
            request,
            json.dumps(
                {
                    "error": DOCS_TIMEOUT_ERROR,
                    "message": message,
                    "command": request.tool_call["args"].get("command", "")[:120],
                    "tool": self._tool_name(request),
                    "suggestion": (
                        "Scope rg to a specific folder or file (not /), use one "
                        "simple pattern without extra pipes, or use "
                        "langchainDocs_search_docs_by_lang_chain."
                    ),
                }
            ),
        )

    def _is_retryable(self, error: Exception) -> bool:
        text = self._error_text(error).lower()
        status_code = self._status_code(error)
        if status_code in RETRYABLE_STATUS_CODES:
            return True

        return any(marker in text for marker in RETRYABLE_ERROR_MARKERS)

    def _tool_message(
        self,
        request: ToolCallRequest,
        content: str,
    ) -> ToolMessage:
        return ToolMessage(
            content=content,
            name=self._tool_name(request),
            tool_call_id=self._tool_call_id(request),
        )

    def _final_error_content(
        self,
        request: ToolCallRequest,
        error: Exception,
    ) -> str:
        tool_name = self._tool_name(request)
        payload: dict[str, Any] = {
            "error": "Tool unavailable",
            "message": f"{tool_name} failed after {self.max_attempts} attempts.",
            "tool": tool_name,
            "suggestion": (
                "Try a narrower or related query, use another available source, "
                "or answer from already retrieved context."
            ),
            "details": self._error_text(error)[:160],
        }
        return json.dumps(payload)

    async def _call(self, request: ToolCallRequest, handler):
        """Run one attempt; for hedged tools, race a duplicate after a delay."""
        if self.hedge_after is None or self._tool_name(request) not in HEDGED_TOOLS:
            return await handler(request)

        first = asyncio.ensure_future(handler(request))
        second: asyncio.Future | None = None
        try:
            done, _ = await asyncio.wait({first}, timeout=self.hedge_after)
            if done:
                return first.result()

            logger.info(
                "Tool %s still running after %.1fs; starting hedged duplicate",
                self._tool_name(request),
                self.hedge_after,
            )
            second = asyncio.ensure_future(handler(request))
            pending = {first, second}
            error: BaseException | None = None
            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    if task.exception() is None:
                        return task.result()
                    error = error or task.exception()
            assert error is not None
            errors = [task.exception() for task in (first, second)]
            if all(
                err is not None and self._is_timeout(err)  # type: ignore[arg-type]
                for err in errors
            ):
                raise HedgedTimeoutError(self._error_text(error)) from error  # type: ignore[arg-type]
            raise error
        finally:
            for task in (first, second):
                if task is not None and not task.done():
                    task.cancel()

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler,
    ) -> ToolMessage | Command:
        """Retry tool calls and annotate incomplete docs section reads."""
        command = None
        if self._tool_name(request) == FILESYSTEM_TOOL:
            args = request.tool_call.get("args", {})
            command = args.get("command")
            if isinstance(command, str):
                normalized = _normalize_docs_command(command)
                if normalized != command:
                    request = request.override(
                        tool_call={
                            **request.tool_call,
                            "args": {**args, "command": normalized},
                        }
                    )

        if self._tool_name(request) == FILESYSTEM_TOOL and self._timed_out_before(
            request
        ):
            logger.info("Skipping docs filesystem command that already timed out")
            return self._docs_timeout_message(request, repeated=True)

        last_error: Exception | None = None

        for attempt in range(1, self.max_attempts + 1):
            try:
                result = await self._call(request, handler)
            except Exception as error:
                last_error = error
                tool_name = self._tool_name(request)

                if self._is_no_results(error):
                    logger.info(
                        "Tool %s returned no results; normalizing as tool output",
                        tool_name,
                    )
                    return self._tool_message(request, "No results found.")

                if (
                    tool_name == FILESYSTEM_TOOL
                    and self._is_timeout(error)
                    and (
                        isinstance(error, HedgedTimeoutError)
                        or attempt >= min(2, self.max_attempts)
                    )
                ):
                    return self._docs_timeout_message(request)

                if self._is_retryable(error) and attempt < self.max_attempts:
                    delay = self.initial_delay * (self.backoff_factor ** (attempt - 1))
                    logger.warning(
                        "Tool %s failed attempt %s/%s: %s; retrying in %.2fs",
                        tool_name,
                        attempt,
                        self.max_attempts,
                        self._error_text(error),
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue

                logger.warning(
                    "Tool %s failed after %s/%s attempts: %s",
                    tool_name,
                    attempt,
                    self.max_attempts,
                    self._error_text(error),
                )
                return self._tool_message(
                    request,
                    self._final_error_content(request, error),
                )
            else:
                if isinstance(command, str) and isinstance(result, ToolMessage):
                    return _annotate_heading_only(result, command)
                return result

        # Defensive fallback; loop should always return on success or final error.
        assert last_error is not None
        return self._tool_message(
            request, self._final_error_content(request, last_error)
        )


__all__ = ["ToolRetryMiddleware"]
