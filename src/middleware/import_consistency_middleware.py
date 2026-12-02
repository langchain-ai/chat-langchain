"""Keep final-answer Python imports consistent with retrieved documentation."""

import ast
import io
import re
import tokenize
from collections import defaultdict
from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime

from src.middleware.link_validation_middleware import _segments

DOCUMENTED_IMPORTS_KEY = "documented_imports"

_IMPORT = re.compile(
    r"^(?P<indent>[ \t]*)from[ \t]+(?P<module>[\w.]+)[ \t]+import[ \t]+"
    r"(?:\([^)]*\)|[^\r\n]*)",
    re.MULTILINE,
)


def _texts(content: str | list) -> list[str]:
    """Extract text without interpreting other message blocks."""
    return [
        block if isinstance(block, str) else block["text"]
        for block in ([content] if isinstance(content, str) else content)
        if isinstance(block, str)
        or (
            isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
    ]


def _imports(text: str) -> list[tuple[re.Match, ast.ImportFrom]]:
    """Parse standalone from imports even in incomplete documentation snippets."""
    imports = []
    for match in _IMPORT.finditer(text):
        try:
            parsed = ast.parse(match[0].lstrip()).body
        except SyntaxError:
            continue
        if len(parsed) == 1 and isinstance(parsed[0], ast.ImportFrom):
            node = parsed[0]
            if (
                node.module
                and not node.level
                and all(alias.name != "*" for alias in node.names)
            ):
                imports.append((match, node))
    return imports


def _equivalent(module: str, documented: set[str], name: str) -> bool:
    """Recognize the supported public re-exports."""
    equivalents = [{"langchain_core.messages", "langchain.messages"}]
    if name in {"START", "END"}:
        equivalents.append({"langgraph.constants", "langgraph.graph"})
    return module in documented or any(
        module in group and bool(documented & group) for group in equivalents
    )


def _rewrite_code(text: str, documented: dict[str, set[str]]) -> str:
    """Correct unambiguous imports while preserving unrelated code."""
    offsets = [0]
    for line in text.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    try:
        positions = {
            offsets[token.start[0] - 1] + token.start[1]
            for token in tokenize.generate_tokens(io.StringIO(text).readline)
            if token.type == tokenize.NAME and token.string == "from"
        }
    except (tokenize.TokenError, IndentationError):
        return text
    imports = [
        (match, node)
        for match, node in _imports(text)
        if match.start() + len(match["indent"]) in positions
    ]
    replacements = []
    existing = {match[0] for match, _ in imports}
    for match, node in imports:
        assert node.module is not None
        targets = []
        for alias in node.names:
            modules = documented.get(alias.name, set())
            targets.append(
                next(iter(modules))
                if len(modules) == 1
                and not _equivalent(node.module, modules, alias.name)
                else node.module
            )
        if all(target == node.module for target in targets):
            continue
        if len(set(targets)) == 1:
            start = match.start("module") - match.start()
            end = match.end("module") - match.start()
            lines = [match[0][:start] + targets[0] + match[0][end:]]
        else:
            lines = [
                f"{match['indent']}from {target} import {alias.name}"
                + (f" as {alias.asname}" if alias.asname else "")
                for alias, target in zip(node.names, targets, strict=True)
            ]
            if "#" in match[0]:
                continue
        kept = []
        for line in lines:
            if line not in existing:
                kept.append(line)
                existing.add(line)
        end = match.end()
        if not kept:
            if text[end : end + 2] == "\r\n":
                end += 2
            elif text[end : end + 1] == "\n":
                end += 1
        replacements.append((match.start(), end, "\n".join(kept)))
    for start, end, replacement in reversed(replacements):
        text = text[:start] + replacement + text[end:]
    return text


class ImportConsistencyMiddleware(AgentMiddleware):
    """Correct final imports using unambiguous same-turn documentation."""

    async def aafter_model(
        self, state: AgentState, runtime: Runtime
    ) -> dict[str, Any] | None:
        """Replace only imports in the final assistant message's fenced code."""
        messages = state.get("messages", [])
        if not messages or not isinstance(messages[-1], AIMessage):
            return None
        message = messages[-1]
        if message.tool_calls:
            return None
        documented: dict[str, set[str]] = defaultdict(set)
        for previous in reversed(messages[:-1]):
            if isinstance(previous, HumanMessage):
                break
            if isinstance(previous, ToolMessage):
                evidence = previous.additional_kwargs.get(DOCUMENTED_IMPORTS_KEY)
                if evidence is not None:
                    for name, modules in evidence.items():
                        documented[name].update(modules)
                    continue
                for text in _texts(previous.content):
                    for _, node in _imports(text):
                        assert node.module is not None
                        for alias in node.names:
                            documented[alias.name].add(node.module)

        def rewrite(text: str) -> str:
            return "".join(
                _rewrite_code(segment, documented)
                if code and segment.lstrip().startswith(("```", "~~~"))
                else segment
                for code, segment in _segments(text)
            )

        content = message.content
        updated: str | list[str | dict]
        if isinstance(content, str):
            updated = rewrite(content)
        else:
            updated = [
                rewrite(block)
                if isinstance(block, str)
                else {**block, "text": rewrite(block["text"])}
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
                else block
                for block in content
            ]
        if updated == content:
            return None
        return {"messages": [message.model_copy(update={"content": updated})]}
