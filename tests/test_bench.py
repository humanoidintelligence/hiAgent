"""``hiagent.bench``: run each agent on a robot and score it through hiBench, offline.

A real in-process hiRobot robot (a ``toy`` UR5e driver with an array camera, no hardware) is wrapped
in a hiBench ``Evaluator`` so the full policy path runs: ``HiAgentPolicy.rollout`` connects the
evaluator, resets it to the episode seed, and calls ``run_on_robot``, which wraps the robot as the
agent's tools and drives the agent on the ``echo`` backend. The responder plays a discover-first
episode (describe -> observe -> send_actions -> finish) for both agent shapes: the tool-call agents
(``rpent``, ``openeta``) call the tools directly; the cell agents (``cap_x`` and the lineage) call
them through an ``McpBridge`` from a Python cell. No model, MCP server or real robot.

These need the ``hiagent[bench]`` extra (hibench + hirobot). Skipped if they are not installed.
"""
from __future__ import annotations

import json

import pytest

hibench = pytest.importorskip("hibench")
pytest.importorskip("hirobot")

from _glue import load_glue
from hibench.evaluator import Evaluator
from hibench.types import Episode, Task
from hirobot import make_robot

from hiagent.backends.model.base import Turn
from hiagent.backends.model.echo import EchoSession
from hiagent.bench import run_on_robot

HiAgentPolicy = load_glue().HiAgentPolicy

CELL_AGENTS = ("cap_x", "pyrua_lean", "hexashell", "fast_rua")
TOOL_AGENTS = ("rpent", "openeta")


def _robot():
    cfg = {"assembly": {"name": "cell", "parts": {
        "body": {"from": "body/ur/ur5e", "overrides": {"driver": {"type": "toy"}}},
        "scene": {"device": "camera", "width": 64, "height": 48, "driver": {"type": "array"}}}},
        "safety": {"max_joint_step": 0.5},
        "mcp": {"tools": ["observe", "act", "episode"], "max_steps": 5}}
    return make_robot(cfg)


def _episode(max_steps=4):
    task = Task(task_id=0, name="toy", instruction="hold the arm still", max_steps=max_steps)
    return Episode(benchmark="toy", task=task, trial=0, seed=3, max_steps=max_steps, max_wall_s=None)


# A hold action the toy UR5e accepts: keep every joint at 0.
_HOLD = {"mode": "position", "joint_target": [0.0] * 6}


def _tool_script():
    """describe -> observe -> send_actions(hold) -> finish, as direct tool calls."""
    steps = [
        ("describe_robot", {}),
        ("get_observation", {}),
        ("send_actions", {"actions": [_HOLD]}),
        ("finish", {"summary": "done", "outcome": "success"}),
    ]
    it = iter(steps)

    def responder(session: EchoSession) -> Turn:
        name, args = next(it)
        return session.new_call(name, args)

    return responder


def _cell_script():
    """The same episode, but the cell writes Python that calls the robot proxy."""
    hold = json.dumps(_HOLD)
    cells = [
        "print(robot.describe_robot())",
        "print(robot.get_observation() is not None)",
        f"print(robot.send_actions(actions=[{hold}]))",
    ]
    steps = [("python", {"code": c}) for c in cells]
    steps.append(("finish", {"summary": "done", "outcome": "success"}))
    it = iter(steps)

    def responder(session: EchoSession) -> Turn:
        name, args = next(it)
        return session.new_call(name, args)

    return responder


@pytest.mark.parametrize("agent", TOOL_AGENTS + CELL_AGENTS)
def test_run_on_robot_drives_each_agent(agent):
    responder = _cell_script() if agent in CELL_AGENTS else _tool_script()
    robot = _robot()
    ev = Evaluator(robot)
    ev.begin(_episode())
    ev.connect()
    try:
        ev.reset(3)
        result = run_on_robot(ev, "hold the arm still",
                              config={"agent": agent, "backend": "echo",
                                      "backend_options": {"responder": responder}})
    finally:
        ev.disconnect()
    assert result.stop_reason in ("finished", "episode_over", "budget_exhausted")
    assert result.steps >= 1


def _overrun_script():
    """Keep sending actions forever: the evaluator ends the episode at max_steps."""
    def responder(session: EchoSession) -> Turn:
        return session.new_call("send_actions", {"actions": [_HOLD]})

    return responder


def test_episode_over_when_referee_ends_the_episode():
    responder = _overrun_script()
    robot = _robot()
    ev = Evaluator(robot)
    ev.begin(_episode(max_steps=2))
    ev.connect()
    try:
        ev.reset(3)
        result = run_on_robot(ev, "hold the arm still",
                              config={"agent": "rpent", "backend": "echo",
                                      "backend_options": {"responder": responder},
                                      # a policy-call ceiling so the agent stops after the referee does
                                      "settings": {"max_steps": 6}})
    finally:
        ev.disconnect()
    assert ev.done
    assert result.stop_reason == "episode_over"


def test_policy_rollout_scores_through_evaluator():
    responder = _tool_script()
    robot = _robot()
    ev = Evaluator(robot)
    ev.begin(_episode())
    policy = HiAgentPolicy(agent="rpent", backend="echo",
                           backend_options={"responder": responder})
    report = policy.rollout(ev, _episode())
    # The verdict is the evaluator's; the policy's self-report is recorded, not scored.
    assert report is not None
    assert isinstance(ev.success, bool) or ev.success is None


def test_self_report_records_usage_steps_and_tool_stats():
    from hibench.types import SelfReport

    _self_report = load_glue()._self_report

    report = _self_report(SelfReport, answer="placed the block", stop_reason="finished",
                          summary={"finish": {"summary": "placed the block", "outcome": "success"}},
                          usage={"input_tokens": 1200, "output_tokens": 300, "requests": 4},
                          steps=7, latency_s=12.5, cost_usd=0.03,
                          tool_stats={"multi_tool_turns": 2, "tool_calls_executed": 9,
                                      "tool_calls_skipped": 1})
    # success comes from the agent's own finish outcome.
    assert report.success is True
    # The structured numbers land in metrics (-> the record's self_metrics)...
    assert report.metrics["steps"] == 7
    assert report.metrics["usage"] == {"input_tokens": 1200, "output_tokens": 300, "requests": 4}
    assert report.metrics["latency_s"] == 12.5 and report.metrics["cost_usd"] == 0.03
    assert report.metrics["multi_tool_turns"] == 2
    assert report.metrics["tool_calls_executed"] == 9 and report.metrics["tool_calls_skipped"] == 1
    # ...and a legible line is also folded into the summary string.
    assert report.summary.startswith("placed the block")
    assert "steps=7" in report.summary
    assert "in=1200" in report.summary and "out=300" in report.summary
    assert "latency_s=12.5" in report.summary and "cost_usd=0.03" in report.summary
    assert "executed=9" in report.summary and "skipped=1" in report.summary


def test_self_report_outcome_maps_to_success():
    from hibench.types import SelfReport

    _self_report = load_glue()._self_report

    # success is read from the agent's finish verdict at summary["finish"]["outcome"].
    assert _self_report(SelfReport, answer="", stop_reason="finished",
                        summary={"finish": {"summary": "done", "outcome": "success"}}).success is True
    assert _self_report(SelfReport, answer="", stop_reason="finished",
                        summary={"finish": {"summary": "nope", "outcome": "failure"}}).success is False
    assert _self_report(SelfReport, answer="", stop_reason="finished",
                        summary={"finish": {"summary": "dunno", "outcome": "unknown"}}).success is None
    # No finish call (agent ran out of budget / never declared) -> no claim.
    assert _self_report(SelfReport, answer="", stop_reason="budget_exhausted",
                        summary={"finish": None}).success is None
    assert _self_report(SelfReport, answer="", stop_reason="budget_exhausted",
                        summary={}).success is None
    assert _self_report(SelfReport, answer="", stop_reason="budget_exhausted",
                        summary=None).success is None
    # The finish summary text is what surfaces (self_summary), not just the raw answer.
    r = _self_report(SelfReport, answer="raw", stop_reason="finished",
                     summary={"finish": {"summary": "placed onto plate", "outcome": "success"}})
    assert r.summary.startswith("placed onto plate")


def test_reset_is_not_served_to_the_agent():
    robot = _robot()
    ev = Evaluator(robot)
    ev.begin(_episode())
    from hiagent.bench import _robot_tools
    _tools, host = _robot_tools(ev, ("observe", "act", "skill"))
    try:
        assert "reset" not in {t.definition.name for t in host}
        assert {"describe_robot", "get_observation", "send_actions"} <= {t.definition.name for t in host}
    finally:
        _tools.close()
