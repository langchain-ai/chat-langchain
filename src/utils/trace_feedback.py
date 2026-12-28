"""Send feedback on a trace's root run without slowing down the turn."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

# The project lookup is a blocking request, so it stays off the event loop.
# One worker also means turns that start together share a single lookup.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trace-feedback")


@lru_cache(maxsize=8)
def _read_project_id(client: Any, project_name: str) -> Any:
    # lru_cache does not store exceptions, so a failed lookup is tried again.
    return client.read_project(project_name=project_name).id


def _project_id(run_tree: Any) -> Any:
    """Return the ID of the project that stores the trace under its own ID."""
    try:
        # A primary replica keeps the run ID but can name another project.
        for replica in run_tree.replicas or ():
            if replica.get("primary") and replica.get("project_name"):
                return _read_project_id(run_tree.client, replica["project_name"])
        return run_tree.session_id or _read_project_id(
            run_tree.client, run_tree.session_name
        )
    except Exception as exc:
        logger.warning("Could not read the trace's project ID: %r", exc)
        return None


def _send(run_tree: Any, feedback: list[dict[str, Any]]) -> None:
    try:
        # The server needs the project ID to find the run.
        session_id = _project_id(run_tree)
        for item in feedback:
            run_tree.client.create_feedback(
                run_id=run_tree.trace_id,
                trace_id=run_tree.trace_id,
                session_id=session_id,
                **item,
            )
    except Exception:
        logger.debug("Could not send trace feedback", exc_info=True)


def send_trace_feedback(run_tree: Any, feedback: list[dict[str, Any]]) -> None:
    """Queue ``feedback`` (``key`` plus ``score`` or ``value``) on the root run."""
    _worker.submit(_send, run_tree, feedback)


__all__ = ["send_trace_feedback"]
