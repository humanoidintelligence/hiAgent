"""The run spec / config hash: deterministic, and sensitive to what changes the model's input."""
from __future__ import annotations

from hiagent.backends.model.base import ToolDef
from hiagent.runspec import HASH_LEN, config_hash, run_spec

T1 = ToolDef("get_observation", "read the scene", {"type": "object", "properties": {}})
T2 = ToolDef("send_actions", "move the robot", {"type": "object", "properties": {"a": {}}})


def test_hash_is_deterministic():
    a = config_hash(agent="tool_calls", prompt="do it", tools=[T1, T2], model="m", version="0.0.1")
    b = config_hash(agent="tool_calls", prompt="do it", tools=[T1, T2], model="m", version="0.0.1")
    assert a == b
    assert len(a) == HASH_LEN
    assert all(c in "0123456789abcdef" for c in a)


def test_hash_tracks_prompt():
    a = config_hash(agent="x", prompt="one", tools=[T1])
    b = config_hash(agent="x", prompt="two", tools=[T1])
    assert a != b


def test_hash_tracks_agent_model_version():
    base = {"prompt": "p", "tools": [T1]}
    assert config_hash(agent="a", **base) != config_hash(agent="b", **base)
    assert config_hash(agent="a", model="m1", **base) != config_hash(agent="a", model="m2", **base)
    assert config_hash(agent="a", version="1", **base) != config_hash(agent="a", version="2", **base)


def test_hash_tracks_tool_schema_and_description():
    a = config_hash(agent="x", prompt="p", tools=[T1])
    renamed = config_hash(agent="x", prompt="p", tools=[ToolDef("get_observation", "DIFFERENT",
                                                               {"type": "object", "properties": {}})])
    reschema = config_hash(agent="x", prompt="p", tools=[ToolDef("get_observation", "read the scene",
                                                                {"type": "object",
                                                                 "properties": {"z": {}}})])
    assert a != renamed
    assert a != reschema


def test_hash_ignores_tool_order():
    assert config_hash(agent="x", prompt="p", tools=[T1, T2]) == \
           config_hash(agent="x", prompt="p", tools=[T2, T1])


def test_hash_accepts_host_tools_via_definition():
    class HostTool:
        def __init__(self, definition):
            self.definition = definition

    via_def = config_hash(agent="x", prompt="p", tools=[HostTool(T1)])
    direct = config_hash(agent="x", prompt="p", tools=[T1])
    assert via_def == direct


def test_run_spec_shape_and_consistency():
    spec = run_spec(agent="tool_calls", prompt="p", tools=[T1], model="m", version="0.0.1")
    assert set(spec) == {"agent", "model", "hiagent_version", "config_hash"}
    assert spec["agent"] == "tool_calls"
    assert spec["model"] == "m"
    assert spec["hiagent_version"] == "0.0.1"
    assert spec["config_hash"] == config_hash(agent="tool_calls", prompt="p", tools=[T1],
                                             model="m", version="0.0.1")
