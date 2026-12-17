"""Omit inline MDX component source from documentation filesystem results."""

import re
from collections.abc import Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

_READ_TOOL = "query_docs_filesystem_docs_by_lang_chain"
_PREFIX = re.compile(r"^(?:(?:[^\s:]+\.mdx[:\-])?\d+[:\-])+")
_LINE_NUMBER = re.compile(r"(\d+)[:\-]$")
_COMPONENT = re.compile(r"^[ \t]*export const ([A-Za-z_$][\w$]*)\s*=\s*\(")
_FENCE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
_BOUNDARY = re.compile(
    r"^(?:--|--- (?:stdout|stderr) ---|==> .+ <==|exit: \d+|"
    r"(?:\.\.\.\s*)?[\[(](?:output truncated|truncated[^\])]*?)[\])])\s*$",
    re.IGNORECASE,
)
_JS_TOKEN = re.compile(r"""/\*|\*/|//|\\.|\$\{|['"`{}()]""")


def _component_closed(line: str, stack: list[str]) -> bool:
    for match in _JS_TOKEN.finditer(line):
        token = match[0]
        expected = stack[-1] if stack else None
        if expected in {"'", '"', "`", "*/"}:
            if token == expected:
                stack.pop()
            elif expected == "`" and token == "${":
                stack.append("}")
        elif token == "//":
            break
        elif token in {"'", '"', "`"}:
            stack.append(token)
        elif token == "/*":
            stack.append("*/")
        elif token == "{":
            stack.append("}")
        elif token == "(":
            stack.append(")")
        elif token == expected:
            stack.pop()
            if token == "}" and not stack and re.match(r"[ \t]*;", line[match.end() :]):
                return True
    return False


def _clean_text(text: str) -> str:
    lines = text.splitlines(keepends=True)
    output = []
    fence = ""
    index = 0
    while index < len(lines):
        line = lines[index]
        prefix = _PREFIX.match(line)
        source = line[prefix.end() :] if prefix else line
        marker = _FENCE.match(source)
        if marker:
            ticks = marker[1]
            if not fence:
                fence = ticks
            elif ticks.startswith(fence) and not source[marker.end() :].strip():
                fence = ""
        component = _COMPONENT.match(source) if not fence else None
        if not component:
            output.append(line)
            if _BOUNDARY.fullmatch(source):
                fence = ""
            index += 1
            continue

        start = index
        stack: list[str] = []
        previous_number = _LINE_NUMBER.search(prefix[0]) if prefix else None
        while True:
            index += 1
            if _component_closed(source, stack) or index == len(lines):
                break
            next_prefix = _PREFIX.match(lines[index])
            source = lines[index][next_prefix.end() :] if next_prefix else lines[index]
            if _BOUNDARY.fullmatch(source):
                break
            number = _LINE_NUMBER.search(next_prefix[0]) if next_prefix else None
            if (
                previous_number
                and number
                and int(number[1]) != int(previous_number[1]) + 1
            ):
                break
            previous_number = number

        last_line = lines[index - 1]
        ending = last_line[len(last_line.rstrip("\r\n")) :]
        output.append(
            f"{prefix[0] if prefix else ''}[MDX component {component[1]} omitted "
            f"({index - start} visible lines). Use rg -n '^#{{1,3}} ' and read "
            f"the relevant line range for prose.]{ending}"
        )
    return "".join(output)


class DocsReadCleanupMiddleware(AgentMiddleware):
    """Keep inline component source out of documentation reads."""

    def _clean_result(
        self, request: ToolCallRequest, result: ToolMessage | Command
    ) -> ToolMessage | Command:
        name = request.tool_call["name"]
        if not isinstance(result, ToolMessage) or name not in {
            _READ_TOOL,
            f"langchainDocs_{_READ_TOOL}",
        }:
            return result
        content = result.content
        if isinstance(content, str):
            content = _clean_text(content)
        else:
            content = [
                {**block, "text": _clean_text(block["text"])}
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
                else block
                for block in content
            ]
        if content == result.content:
            return result
        return result.model_copy(update={"content": content})

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        """Clean synchronous docs filesystem results."""
        return self._clean_result(request, handler(request))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """Clean asynchronous docs filesystem results."""
        return self._clean_result(request, await handler(request))
