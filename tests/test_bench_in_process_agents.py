"""In-process hiRobot coverage for the remaining tool-call agents.

``tests/test_bench.py`` drives ``rpent`` / ``openeta`` and the cell agents on a real in-process
hiRobot (a ``toy`` UR5e driver, no hardware) through ``run_on_robot``. This file extends that layer
to the tool-call agents it did not cover:

- ``uni_robot_agent`` — its extra ``hold`` tool is served under the default categories, so it runs
  on the toy robot directly.
- ``tool_calls`` — the generic engine with no declared tools, driven the same way.
- ``gpt_as_policy`` — needs a VLA ``predict_actions`` tool that hiRobot does not serve; a stub VLA
  host tool is appended to the real robot tools so the review->send recipe runs in the real loop
  without a hivla install.

Like ``test_bench.py`` these need the ``hiagent[bench]`` extra (hibench + hirobot) and are skipped
without it. The ``echo`` backend plays the model with a scripted responder; no real model, MCP
server, or hardware.
"""
from __future__ import annotations

import pytest

pytest.importorskip("hibench")
pytest.importorskip("hirobot")

from hibench.evaluator import Evaluator
from hibench.types import Episode, Task
from hirobot import make_robot

from hiagent.backends.model.base import Part, Text, ToolDef
from hiagent.backends.model.echo import EchoSession
from hiagent.bench import _robot_tools, run_on_robot
from hiagent.serve import build_and_run
from hiagent.tools.base import HostTool
from hiagent.types import Observation


def _robot():
    cfg = {"assembly": {"name": "cell", "parts": {
        "body": {"from": "body/ur/ur5e", "overrides": {"driver": {"type": "toy"}}},
        "scene": {"device": "camera", "width": 64, "height": 48, "driver": {"type": "array"}}}},
        "safety": {"max_joint_step": 0.5},
        "mcp": {"tools": ["observe", "act", "episode"], "max_steps": 5}}
    return make_robot(cfg)


def _episode(max_steps=5):
    task = Task(task_id=0, name="toy", instruction="hold the arm still", max_steps=max_steps)
    return Episode(benchmark="toy", task=task, trial=0, seed=3, max_steps=max_steps, max_wall_s=None)


_HOLD = {"mode": "position", "joint_target": [0.0] * 6}


def _responder(steps):
    it = iter(steps)

    def responder(session: EchoSession):
        name, args = next(it)
        return session.new_call(name, args)

    return responder


def _run(agent, steps, *, extra_host=None, categories=None):
    """Drive ``agent`` on a fresh toy robot through a hiBench evaluator with a scripted responder."""
    robot = _robot()
    ev = Evaluator(robot)
    ev.begin(_episode())
    ev.connect()
    try:
        ev.reset(3)
        config = {"agent": agent, "backend": "echo",
                  "backend_options": {"responder": _responder(steps)}}
        if extra_host is None:
            if categories:
                config["categories"] = categories
            return run_on_robot(ev, "hold the arm still", config=config)
        # gpt_as_policy path: real robot tools plus a stub VLA tool build_and_run never gets from
        # the robot, so append it here and drive through the shared core directly.
        cats = categories or ("observe", "act", "skill")
        robot_tools, host = _robot_tools(ev, cats)
        try:
            return build_and_run([*host, *extra_host], "hold the arm still",
                                 config={**config, "episode_id": "test"},
                                 cameras=[c.name for c in robot.embodiment.cameras])
        finally:
            robot_tools.close()
    finally:
        ev.disconnect()


def test_run_on_robot_drives_uni_robot_agent_with_hold():
    """uni_robot_agent's extra hold tool is served under the default categories, so it runs here."""
    result = _run("uni_robot_agent", [
        ("describe_robot", {}),
        ("get_observation", {}),
        ("hold", {}),
        ("send_actions", {"actions": [_HOLD]}),
        ("finish", {"summary": "held still", "outcome": "success"}),
    ])
    assert result.stop_reason in ("finished", "episode_over", "budget_exhausted")
    assert result.steps >= 1


def test_run_on_robot_drives_tool_calls_engine():
    """The generic tool_calls engine (no declared tools) drives the toy robot the same way."""
    result = _run("tool_calls", [
        ("describe_robot", {}),
        ("get_observation", {}),
        ("send_actions", {"actions": [_HOLD]}),
        ("finish", {"summary": "done", "outcome": "success"}),
    ])
    assert result.stop_reason in ("finished", "episode_over", "budget_exhausted")
    assert result.steps >= 1


class _StubVlaTool(HostTool):
    """A stub hiVLA predict_actions tool: proposes a hold chunk the recipe then reviews and sends."""

    def __init__(self) -> None:
        self.definition = ToolDef(
            name="predict_actions", description="Propose an action chunk for an observation.",
            input_schema={"type": "object", "properties": {"image": {"format": "image"}}})
        self.calls: list = []

    def call(self, arguments, observation: Observation) -> tuple[list[Part], bool]:
        self.calls.append(arguments)
        return [Text('{"mode": "position", "actions": [{"joint_target": [0,0,0,0,0,0]}]}')], False


def test_run_on_robot_drives_gpt_as_policy_with_stub_vla():
    """gpt_as_policy reviews a stub VLA chunk and sends it, in the real robot loop (no hivla)."""
    predict = _StubVlaTool()
    result = _run("gpt_as_policy", [
        ("describe_robot", {}),
        ("get_observation", {}),
        ("predict_actions", {"image": "camera:scene"}),
        ("send_actions", {"actions": [_HOLD]}),
        ("finish", {"summary": "sent the reviewed chunk", "outcome": "success"}),
    ], extra_host=[predict])
    assert result.stop_reason in ("finished", "episode_over", "budget_exhausted")
    assert result.steps >= 1
    # the VLA was actually consulted inside the real-robot loop
    assert predict.calls
