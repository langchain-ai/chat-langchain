"""Validate Python persistence examples in final answers."""

import ast
import re
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from textwrap import dedent

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage

from src.middleware.link_validation_middleware import _CODE, _segments

_CLASSES = {
    prefix + name
    for prefix in ("", "Async")
    for name in ("PostgresSaver", "SqliteSaver", "PostgresStore", "SqliteStore")
}
_SYNC = {"invoke", "stream", "batch", "get_state", "update_state", "get_state_history"}
_FAILURE = re.compile(
    r"^(?:#+\s*|\*+)?(?:incorrect(?: example| code)?|wrong(?: example| code)?|"
    r"broken(?: example| code)?|counterexample|do not use|"
    r"this (?:fails|does not work)|так не работает)\b",
    re.IGNORECASE,
)
_FALLBACK = (
    "Open the connection-string factory with `with` for synchronous persistence "
    "or `async with` for asynchronous persistence. Pass the yielded saver or store "
    "to the graph and keep its context open while the graph runs. Use synchronous "
    "graph methods with synchronous persistence and asynchronous methods with "
    "asynchronous persistence."
)


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


class _PersistenceCheck(ast.NodeVisitor):
    def __init__(self):
        self.classes = {name: name for name in _CLASSES}
        self.managers: dict[str, str] = {}
        self.resources: dict[str, str] = {}
        self.graphs: dict[str, set[str]] = {}
        self.violations: dict[str, str] = {}

    def _constructor(self, node: ast.AST) -> str | None:
        name = _name(node)
        if isinstance(node, ast.Name):
            return self.classes.get(name)
        return name if name in _CLASSES else None

    def _manager(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return self.managers.get(node.id)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "from_conn_string":
                return self._constructor(node.func.value)
        return None

    def _resource(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Call):
            return self._constructor(node.func)
        return self.resources.get(_name(node)) if isinstance(node, ast.Name) else None

    def _graph(self, node: ast.AST) -> set[str]:
        if isinstance(node, ast.Name):
            return self.graphs.get(node.id, set())
        if isinstance(node, ast.Call):
            return {
                resource
                for keyword in node.keywords
                if keyword.arg in {"checkpointer", "store"}
                if (resource := self._resource(keyword.value))
            }
        return set()

    def visit_ImportFrom(self, node: ast.ImportFrom):
        for item in node.names:
            if item.name in _CLASSES:
                self.classes[item.asname or item.name] = item.name

    def _assign(self, targets: list[ast.expr], value: ast.expr):
        manager = self._manager(value)
        if not manager or any(not isinstance(target, ast.Name) for target in targets):
            self.visit(value)
        resource = self._resource(value)
        graph = self._graph(value)
        for target in targets:
            if isinstance(target, ast.Name):
                self.managers.pop(target.id, None)
                self.resources.pop(target.id, None)
                self.graphs.pop(target.id, None)
                if manager:
                    self.managers[target.id] = manager
                elif resource:
                    self.resources[target.id] = resource
                elif graph:
                    self.graphs[target.id] = graph

    def visit_Assign(self, node: ast.Assign):
        self._assign(node.targets, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign):
        if node.value is not None:
            self._assign([node.target], node.value)

    def visit_With(self, node: ast.With | ast.AsyncWith):
        for item in node.items:
            manager = self._manager(item.context_expr)
            if not manager:
                self.visit(item.context_expr)
                continue
            asynchronous = manager.startswith("Async")
            if asynchronous != isinstance(node, ast.AsyncWith):
                form = "async with" if asynchronous else "with"
                self.violations[manager] = (
                    f"Enter {manager}.from_conn_string using {form}."
                )
            if isinstance(item.optional_vars, ast.Name):
                name = item.optional_vars.id
                self.managers.pop(name, None)
                self.resources[name] = manager
        for statement in node.body:
            self.visit(statement)

    visit_AsyncWith = visit_With

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef):
        bindings = self.classes, self.managers, self.resources, self.graphs
        self.classes, self.managers, self.resources, self.graphs = (
            binding.copy() for binding in bindings
        )
        self.generic_visit(node)
        self.classes, self.managers, self.resources, self.graphs = bindings

    visit_AsyncFunctionDef = visit_FunctionDef

    def _reject_manager(self, manager: str):
        self.violations[manager] = (
            f"Pass or use the yielded {manager}. Its from_conn_string result "
            "is a context manager and must be entered first."
        )

    def visit_Name(self, node: ast.Name):
        if isinstance(node.ctx, ast.Load) and (manager := self._manager(node)):
            self._reject_manager(manager)

    def visit_Call(self, node: ast.Call):
        if manager := self._manager(node):
            self._reject_manager(manager)
        if isinstance(node.func, ast.Attribute):
            method = node.func.attr
            if method in _SYNC or (method.startswith("a") and method[1:] in _SYNC):
                for resource in self._graph(node.func.value):
                    asynchronous = resource.startswith("Async")
                    if asynchronous != (method not in _SYNC):
                        mode = "asynchronous" if asynchronous else "synchronous"
                        self.violations[resource] = (
                            f"{resource} requires {mode} graph methods. Replace {method}."
                        )
        self.generic_visit(node)


def _violations(text: str) -> dict[str, str]:
    violations = {}
    prose = ""
    for is_code, segment in _segments(text):
        if not is_code:
            prose += segment
            continue
        match = _CODE.fullmatch(segment)
        if not match or not match["fence"]:
            prose += segment
            continue
        preceding = prose.strip().splitlines()
        prose = ""
        opening, _, body = segment.partition("\n")
        language = opening.strip()[len(match["fence"]) :].strip().lower()
        if language not in {"", "python", "py", "python3"}:
            continue
        lines = body.splitlines()
        if lines and lines[-1].strip().startswith(match["fence"]):
            lines.pop()
        first = next((line.strip() for line in lines if line.strip()), "")
        if (preceding and _FAILURE.match(preceding[-1].strip())) or (
            first.startswith("#") and _FAILURE.match(first.lstrip("# "))
        ):
            continue
        try:
            tree = ast.parse(dedent("\n".join(lines)))
        except (SyntaxError, RecursionError):
            continue
        check = _PersistenceCheck()
        try:
            check.visit(tree)
        except RecursionError:
            continue
        violations.update(check.violations)
    return violations


def _recipe(name: str) -> str:
    path = Path(__file__).resolve().parents[2] / "skills/checkpointer-recipes/SKILL.md"
    asynchronous = name.startswith("Async")
    form = "async with" if asynchronous else "with"
    method = "await graph.ainvoke(...)" if asynchronous else "graph.invoke(...)"
    recipe = f"Use {form} {name}.from_conn_string(uri) as resource and call {method} inside that context."
    if name.endswith("Store"):
        return recipe + " Pass resource as store=resource."
    number = 3 if "Sqlite" in name else 2 if asynchronous else 1
    try:
        sections = path.read_text(encoding="utf-8").split("\n### Recipe ")
        matching = next(
            section for section in sections if section.startswith(f"{number}:")
        )
    except (OSError, StopIteration):
        return recipe
    if number == 3:
        matching += "\n### Recipe " + sections[2 if asynchronous else 1]
    return recipe + "\n\n### Recipe " + matching


def _invalid(response: ModelResponse) -> tuple[AIMessage, dict[str, str]] | None:
    if not response.result:
        return None
    message = response.result[-1]
    if isinstance(message, AIMessage) and not message.tool_calls:
        if violations := _violations(message.text):
            return message, violations
    return None


class PersistenceValidationMiddleware(AgentMiddleware):
    """Revise invalid final-answer persistence code once."""

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Request a tool-free revision and replace any remaining invalid answer."""
        response = await handler(request)
        invalid = _invalid(response)
        if invalid is None:
            return response
        message, violations = invalid
        feedback = "\n\n".join(
            f"{rule}\n{_recipe(name)}" for name, rule in violations.items()
        )
        revised = await handler(
            request.override(
                tools=[],
                tool_choice=None,
                response_format=None,
                messages=[
                    *request.messages,
                    AIMessage(content=message.text),
                    HumanMessage(
                        content="Revise your previous answer using these persistence "
                        "rules and recipes. Return the complete corrected answer.\n\n"
                        + feedback
                    ),
                ],
            )
        )
        if (
            revised.result
            and isinstance(revised.result[-1], AIMessage)
            and revised.result[-1].text.strip()
            and not revised.result[-1].tool_calls
            and not revised.result[-1].invalid_tool_calls
            and _invalid(revised) is None
        ):
            return revised
        return replace(response, result=[AIMessage(content=_FALLBACK)])
