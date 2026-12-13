"""Tests for host tools (harness-core section 2.5): finish, ask_operator, spawn_agent."""
from __future__ import annotations

from hiagent.backends.model.base import Text
from hiagent.tools.builtin import AskOperatorTool, FinishTool, SpawnAgentTool
from hiagent.types import Observation

OBS = Observation(instruction="task")


def test_finish_records_without_awarding_success():
    tool = FinishTool()
    parts, failed = tool.call({"summary": "placed the mug", "outcome": "success"}, OBS)
    assert not failed
    assert tool.declared == {"summary": "placed the mug", "outcome": "success"}
    assert isinstance(parts[0], Text)
    assert "does not" in parts[0].text


def test_finish_requires_summary():
    _, failed = FinishTool().call({"outcome": "success"}, OBS)
    assert failed


def test_ask_operator_without_responder_returns_no_operator():
    parts, failed = AskOperatorTool().call({"question": "which bin?"}, OBS)
    assert not failed
    assert "no operator" in parts[0].text.lower()


def test_ask_operator_uses_responder():
    tool = AskOperatorTool(responder=lambda q: f"answer to: {q}")
    parts, failed = tool.call({"question": "which bin?"}, OBS)
    assert not failed
    assert parts[0].text == "answer to: which bin?"


def test_spawn_agent_unavailable_by_default():
    parts, failed = SpawnAgentTool().call({"task": "sub"}, OBS)
    assert failed
    assert "not available" in parts[0].text


def test_spawn_agent_runs_callback():
    seen = {}

    def runner(task, options):
        seen["task"] = task
        seen["options"] = options
        return "sub done"

    tool = SpawnAgentTool(runner=runner)
    parts, failed = tool.call({"task": "inspect the shelf", "agent": "shell_runs"}, OBS)
    assert not failed
    assert parts[0].text == "sub done"
    assert seen == {"task": "inspect the shelf", "options": {"agent": "shell_runs"}}
