"""Ingress guards for Chat LangChain on Managed Deep Agents.

These were previously enforced in ``src/api/auth.py`` (``validate_inputs``).
Under MDA, identity/thread scoping is declared in ``identity.py``; this
middleware validates images, caps oversized input, and redacts credentials.

Trace metadata (prompt provenance, ``LANGSMITH_AGENT_VERSION``, ``source_type``)
is applied at agent compile time via ``define_deep_agent(metadata=...)`` in
``agent.py``. Credential redaction metadata is applied through the current run tree,
with root-linked feedback when only parent IDs are available. Git-linked host
fields (``LANGSMITH_LANGGRAPH_GIT_*``) are not synthesized; archive deploys use ``LANGSMITH_HOST_REVISION_ID`` /
``LANGSMITH_AGENT_VERSION`` instead.
"""

from __future__ import annotations

import base64
import re
import struct
from io import BytesIO
from typing import Any

import langsmith as ls
from langchain.agents.middleware import AgentMiddleware, AgentState
from langgraph.runtime import Runtime
from PIL import Image, ImageSequence

#: Upper bound on user-provided text, matching the previous ``MAX_MESSAGE_CHARS``.
MAX_MESSAGE_CHARS = 50_000


MAX_IMAGE_BYTES = 10 * 1024 * 1024
_MAX_IMAGE_PIXELS = 25_000_000
_IMAGE_FORMATS = {
    "image/jpeg": "JPEG",
    "image/jpg": "JPEG",
    "image/png": "PNG",
    "image/gif": "GIF",
    "image/webp": "WEBP",
}
_IMAGE_TYPES = ("image_url", "image", "input_image")


def _image_source(block: dict) -> tuple[Any, Any, Any]:
    if block["type"] in ("image_url", "input_image"):
        url = block.get("image_url")
        if isinstance(url, dict):
            return url.get("url"), None, url.get("detail")
        return url, None, block.get("detail")

    if block["type"] in ("media", "file_data"):
        return block.get("data"), block.get("mime_type"), None

    source = block.get("source")
    if isinstance(source, dict):
        if source.get("type") == "base64":
            return source.get("data"), source.get("media_type") or "", None
        return source.get("url"), None, None
    if "url" in block:
        return block["url"], None, None
    data = (
        block.get("data")
        if block.get("source_type") == "base64"
        else block.get("base64")
    )
    return data, block.get("mime_type") or "", None


def _validated_image(block: dict) -> dict:
    source, mime_type, detail = _image_source(block)
    if (
        not isinstance(source, str)
        or len(source) > 4 * ((MAX_IMAGE_BYTES + 2) // 3) + 32
    ):
        raise ValueError("Invalid image source")
    if mime_type is None:
        header, _, source = source.partition(",")
        if not header.startswith("data:") or not header.endswith(";base64"):
            raise ValueError("Expected an inline image data URL")
        mime_type = header[5:-7]
    if not isinstance(mime_type, str) or mime_type not in _IMAGE_FORMATS:
        raise ValueError("Unsupported image MIME type")
    data = base64.b64decode(source, validate=True)
    if len(data) > MAX_IMAGE_BYTES or base64.b64encode(data).decode("ascii") != source:
        raise ValueError("Invalid or oversized base64 image")
    formats = [_IMAGE_FORMATS[mime_type]]
    with Image.open(BytesIO(data), formats=formats) as image:
        if image.width * image.height > _MAX_IMAGE_PIXELS:
            raise ValueError("Image exceeds the pixel limit")
        image.verify()
    with Image.open(BytesIO(data), formats=formats) as image:
        remaining_pixels = _MAX_IMAGE_PIXELS
        for frame in ImageSequence.Iterator(image):
            remaining_pixels -= frame.width * frame.height
            if remaining_pixels < 0:
                raise ValueError("Image exceeds the pixel limit")
            frame.load()

    if mime_type == "image/jpg":
        mime_type = "image/jpeg"
    image_url = {"url": f"data:{mime_type};base64,{source}"}
    if detail in ("auto", "low", "high"):
        image_url["detail"] = detail
    return {"type": "image_url", "image_url": image_url}


def sanitize_images(content: Any) -> Any:
    """Replace unsafe image attachments and normalize supported inline images."""
    if not isinstance(content, list):
        return content
    sanitized = []
    for block in content:
        if isinstance(block, dict) and (
            block.get("type") in _IMAGE_TYPES
            or (
                block.get("type") in ("media", "file_data", "file")
                and isinstance(block.get("mime_type"), str)
                and block["mime_type"].startswith("image/")
            )
        ):
            try:
                block = _validated_image(block)
            except (
                ValueError,
                OSError,
                SyntaxError,
                EOFError,
                IndexError,
                struct.error,
                OverflowError,
                Image.DecompressionBombError,
            ):
                block = {
                    "type": "text",
                    "text": "[Image omitted: invalid, unsupported, or too large.]",
                }
        sanitized.append(block)
    return sanitized if sanitized != content else content


_PREFIXED_SECRET = (
    r"\b(?:sk-(?:ant-)?|tvly-|AIza|gh[po]_|xoxb-|pk_live_|lsv2_|lcl_)[A-Za-z0-9_-]+"
)
# The generic token branch is bounded (512 chars): unbounded lookaheads rescan the
# rest of the message at every "key=" position, which is quadratic and froze the
# event loop for ~8s on a 50k-char "key=key=..." message (an easy DoS).
_SECRET_RE = re.compile(
    r"(?P<label>\b[\w-]*(?:key|token|secret|password)[\"']?\s*[:=]\s*)"
    r"(?P<quote>[\"']?)(?:"
    + _PREFIXED_SECRET
    + r"|(?=[A-Za-z0-9_\-.+=]{0,511}[A-Za-z])(?=[A-Za-z0-9_\-.+=]{0,511}[0-9])"
    r"[A-Za-z0-9_\-.+=]{16,512})(?P=quote)(?![A-Za-z0-9_\-.+=/('\"\[])"
    r"|" + _PREFIXED_SECRET + r"|\bBearer[ \t]+[A-Za-z0-9._~+/=-]+"
    r"|\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+",
    re.IGNORECASE,
)


class IngressGuardsMiddleware(AgentMiddleware):
    """Cap user input and redact credentials at agent ingress."""

    def before_agent(
        self, state: AgentState, runtime: Runtime
    ) -> dict[str, Any] | None:
        """Sanitize stored user images and cap and redact the latest user message."""
        updates = []
        latest = True
        for message in reversed(state.get("messages", [])):
            if message.type != "human":
                continue
            content = message.content
            if latest:
                capped = self._truncate_content(content)
                content = self._redact_content(capped)
                if content != capped:
                    self._track_redaction_metadata()
                latest = False
            content = sanitize_images(content)
            if content != message.content:
                updates.append(message.model_copy(update={"content": content}))
        return {"messages": updates} if updates else None

    def _redact_content(self, content: Any) -> Any:
        """Replace credentials in text while preserving non-text blocks."""
        if isinstance(content, str):
            return _SECRET_RE.sub(
                lambda match: (match.group("label") or "") + "[REDACTED_SECRET]",
                content,
            )
        if not isinstance(content, list):
            return content
        return [
            self._redact_content(block)
            if isinstance(block, str)
            else {**block, "text": self._redact_content(block["text"])}
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
            else block
            for block in content
        ]

    def _track_redaction_metadata(self) -> None:
        """Mark runs whose latest user message contained credentials."""
        try:
            run_tree = ls.get_current_run_tree()
            if run_tree:
                while run_tree.parent_run is not None:
                    run_tree = run_tree.parent_run
                run_tree.metadata["secret_redacted"] = True
                # Some SDK versions retain parent IDs without parent objects.
                if run_tree.parent_run_id is not None:
                    run_tree.client.create_feedback(
                        run_id=run_tree.trace_id, key="secret_redacted", score=1
                    )
        except Exception:
            pass

    def _truncate_content(self, content: Any) -> Any:
        """Trim user text to the cap while preserving non-text content blocks."""
        if isinstance(content, str):
            return (
                content[:MAX_MESSAGE_CHARS]
                if len(content) > MAX_MESSAGE_CHARS
                else content
            )

        if not isinstance(content, list):
            return content

        remaining = MAX_MESSAGE_CHARS
        changed = False
        truncated: list[Any] = []
        for block in content:
            if isinstance(block, str):
                text = block[:remaining]
                changed = changed or len(text) != len(block)
                truncated.append(text)
                remaining -= len(text)
            elif (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            ):
                text = block["text"][:remaining]
                changed = changed or len(text) != len(block["text"])
                truncated.append({**block, "text": text})
                remaining -= len(text)
            else:
                truncated.append(block)
        return truncated if changed else content


__all__ = ["IngressGuardsMiddleware", "MAX_MESSAGE_CHARS"]
