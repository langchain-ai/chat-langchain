"""Trace feedback carries the project ID and never blocks or fails the turn."""

import threading
from types import SimpleNamespace

import pytest
from langsmith.run_trees import RunTree

from src.utils import trace_feedback
from src.utils.trace_feedback import send_trace_feedback


class _Client:
    def __init__(self):
        self.lookups = []
        self.sent = []
        self.fail_lookup = False
        self.gate = threading.Event()
        self.gate.set()

    def read_project(self, *, project_name):
        self.gate.wait(5)
        self.lookups.append(project_name)
        if self.fail_lookup:
            raise RuntimeError("lookup down")
        return SimpleNamespace(id=f"id-of-{project_name}")

    def create_feedback(self, *, run_id, trace_id, session_id, key, score):
        assert run_id == trace_id
        self.sent.append(session_id)


@pytest.fixture
def client():
    return _Client()


def _turn(client, **kwargs):
    root = RunTree(name="turn", project_name="chat", **kwargs)
    root.ls_client = client
    send_trace_feedback(root, [{"key": "label", "score": 1}])


def _flush():
    trace_feedback._worker.submit(lambda: None).result(timeout=10)


def test_project_is_looked_up_once_across_turns(client):
    for _ in range(3):
        _turn(client)
    _flush()
    assert client.sent == ["id-of-chat"] * 3
    assert client.lookups == ["chat"]


def test_failed_lookup_still_sends_and_is_retried(client):
    client.fail_lookup = True
    _turn(client)
    _flush()
    client.fail_lookup = False
    _turn(client)
    _flush()
    assert client.sent == [None, "id-of-chat"]


def test_slow_lookup_does_not_block_the_turn(client):
    client.gate.clear()
    _turn(client)  # returns while the lookup is still waiting
    assert client.sent == []
    client.gate.set()
    _flush()
    assert client.sent == ["id-of-chat"]


def test_primary_replica_project_is_used(client):
    _turn(client, replicas=[{"project_name": "primary-project", "primary": True}])
    _flush()
    assert client.sent == ["id-of-primary-project"]
