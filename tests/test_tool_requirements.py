"""Each agent declares the tools its caller must provide, and callers check them before running.

``AgentSpec.tools`` names the hiRobot / hiVLA MCP tools an agent needs; ``AgentSpec.tools_via``
says whether they reach the model as host tools or through the cell's ``robot`` bridge.
``check_tools`` fails up front when a name is missing. The ``run_on_robot`` tests need the
``hiagent[bench]`` extra (hibench + hirobot) and skip without it.
"""
from __future__ import annotations

import pytest

from hiagent.agents import (
    ROBOT_TOOLS,
    AgentSpec,
    check_tools,
    get_agent,
    list_agents,
    missing_tools,
)
from hiagent.agents._registry import TOOLS_VIA
from hiagent.backends.model.base import Turn
from hiagent.backends.model.echo import EchoSession

#: Tools hiVLA serves (its public MCP contract); hiAgent declares them by name only.
HIVLA_TOOLS = ("describe_model", "predict_actions", "reset_session")


def test_missing_tools_lists_the_absent_names_in_declared_order():
    assert missing_tools("rpent", ["get_observation"]) == ["describe_robot", "send_actions"]
    assert missing_tools("rpent", [*ROBOT_TOOLS, "hold"]) == []
    assert missing_tools("tool_calls", []) == []


def test_check_tools_raises_with_missing_and_available():
    with pytest.raises(ValueError) as info:
        check_tools("uni_robot_agent", ["describe_robot", "get_observation"])
    msg = str(info.value)
    assert "uni_robot_agent" in msg
    assert "send_actions" in msg and "hold" in msg
    assert "available" in msg and "get_observation" in msg


def test_check_tools_passes_when_all_present():
    check_tools("gpt_as_policy", [*ROBOT_TOOLS, "predict_actions", "extra"])


def test_discover_first_tools_are_never_required():
    """Optional, discovered-at-runtime robot tools must never sit in AgentSpec.tools.

    move_to_pose (served only on a robot with a cartesian action mode) and check_reachable (served
    only on a robot whose IK layer can answer it, e.g. mink_ik) are reached dynamically via MCP
    discovery, never declared. Requiring either would make check_tools reject the agent on a robot
    that does not serve it before the model ever runs. Their presence is a configuration concern, not
    agent content.
    """
    for tool in ("move_to_pose", "check_reachable"):
        for spec in list_agents():
            assert tool not in spec.tools, f"{spec.name} must not require {tool}"
    # the tool-call recipes still check out with only the three base tools present
    for name in ("rpent", "openeta", "roborsi", "zetta", "uni_robot_agent"):
        check_tools(name, [*get_agent(name).tools])


def test_check_tools_unknown_agent():
    with pytest.raises(ValueError, match="unknown agent"):
        check_tools("no_such_agent", [])


def test_tools_via_is_validated():
    with pytest.raises(ValueError, match="tools_via"):
        AgentSpec(name="x", build=lambda *a, **k: None, tools_via="pipe")


def test_every_agent_declares_a_known_tools_via():
    for spec in list_agents():
        assert spec.tools_via in TOOLS_VIA, spec.name
        assert isinstance(spec.tools, tuple), spec.name


@pytest.mark.parametrize("name,via", [
    ("rpent", "tools"), ("openeta", "tools"), ("roborsi", "tools"), ("zetta", "tools"),
    ("uni_robot_agent", "tools"), ("gpt_as_policy", "tools"), ("tool_calls", "tools"),
    ("code_writes", "bridge"), ("cap_x", "bridge"), ("pyrua_lean", "bridge"),
    ("hexashell", "bridge"), ("fast_rua", "bridge"), ("shell_runs", "bridge"),
    ("roboharness", "bridge"),
])
def test_tools_via_per_agent(name, via):
    assert get_agent(name).tools_via == via


def test_cli_lists_required_tools(capsys):
    from hiagent.cli import main

    assert main(["agents"]) == 0
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if " uni_robot_agent " in ln)
    assert "tools(tools)=describe_robot,get_observation,send_actions,hold" in line
    line = next(ln for ln in out.splitlines() if " tool_calls " in ln)
    assert "tools(tools)=-" in line


def test_declared_robot_tools_exist_in_hirobot():
    pytest.importorskip("hirobot")
    from hirobot.mcp.config import CATEGORIES, McpSettings
    from hirobot.mcp.tools import tool_specs

    served = {s.name for s in tool_specs(McpSettings(tools=tuple(CATEGORIES)))}
    try:
        from hivla.serving.mcp import tool_specs as vla_tool_specs
    except ImportError:
        # hiVLA not installed: its names are taken on trust from its documented contract.
        served |= set(HIVLA_TOOLS)
    else:
        served |= {s.name for s in vla_tool_specs(None)}
    for spec in list_agents():
        unknown = [t for t in spec.tools if t not in served]
        assert not unknown, f"{spec.name} declares tools hiRobot/hiVLA do not serve: {unknown}"


# --- run_on_robot: the check runs before the model, and tools_via routes the tools -------------

def _robot():
    from hirobot import make_robot

    cfg = {"assembly": {"name": "cell", "parts": {
        "body": {"from": "body/ur/ur5e", "overrides": {"driver": {"type": "toy"}}},
        "scene": {"device": "camera", "width": 64, "height": 48, "driver": {"type": "array"}}}},
        "safety": {"max_joint_step": 0.5},
        "mcp": {"tools": ["observe", "act", "episode"], "max_steps": 5}}
    return make_robot(cfg)


def _bench():
    pytest.importorskip("hibench")
    pytest.importorskip("hirobot")
    from hiagent.bench import run_on_robot

    return run_on_robot


def test_run_on_robot_rejects_missing_tools_before_the_model_runs():
    run_on_robot = _bench()
    calls = []

    def responder(session: EchoSession) -> Turn:
        calls.append(session)
        return session.new_call("finish", {"summary": "x", "outcome": "success"})

    robot = _robot()
    robot.connect()
    try:
        with pytest.raises(ValueError, match="send_actions"):
            run_on_robot(robot, "hold still",
                         config={"agent": "rpent", "backend": "echo", "categories": ("observe",),
                                 "backend_options": {"responder": responder}})
    finally:
        robot.disconnect()
    assert calls == []


def test_run_on_robot_gives_uni_robot_agent_the_robot_tools():
    run_on_robot = _bench()
    seen: list[str] = []
    steps = iter([
        ("describe_robot", {}),
        ("hold", {}),
        ("finish", {"summary": "done", "outcome": "success"}),
    ])

    def responder(session: EchoSession) -> Turn:
        if not seen:
            seen.extend(t.name for t in session.tools)
        name, args = next(steps)
        return session.new_call(name, args)

    robot = _robot()
    robot.connect()
    try:
        result = run_on_robot(robot, "hold still",
                              config={"agent": "uni_robot_agent", "backend": "echo",
                                      "backend_options": {"responder": responder}})
    finally:
        robot.disconnect()
    assert set(get_agent("uni_robot_agent").tools) <= set(seen)
    assert result.stop_reason == "finished"
