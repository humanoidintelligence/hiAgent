"""The ``pyrua_lean`` lean program-as-policy cell agent end to end through ``hiagent.run.run``.

A scripted echo backend plays the model: it emits ``python`` tool calls whose code calls the
``robot`` proxy, then ``finish``. A fake :class:`Bridge` plays the task's world (a counter the cell
moves). This exercises the whole code-driven path for the PyRUA-Lean engine: run() dispatch to
run_episode, the kernel subprocess, call forwarding to the bridge, and the finish summary. No model,
MCP or robot. The agent is built directly via ``hiagent.agents.pyrua_lean.build`` (registry coverage
lives in test_run.py once it is registered).
"""
from __future__ import annotations

from hiagent.agents.pyrua_lean import PyruaLeanAgent, build
from hiagent.backends.model.base import Turn, create_backend
from hiagent.backends.model.echo import EchoSession
from hiagent.run import Bridge, CodeTask, Limits, run
from hiagent.types import ActionSpec, EpisodeContext, Observation

SPEC = ActionSpec(size=1, names=("x",), description="x position")


class CounterBridge(Bridge):
    """A toy world: ``robot.add(n)`` moves a counter; ``robot.value()`` reads it."""

    def __init__(self) -> None:
        self.value_ = 0
        self.calls: list = []

    def observe(self) -> Observation:
        return Observation(instruction="Add up to 3 then finish.")

    def call(self, name, args=(), kwargs=None):
        kwargs = kwargs or {}
        self.calls.append((name, tuple(args), dict(kwargs)))
        if name == "add":
            self.value_ += args[0]
            return self.value_
        if name == "value":
            return self.value_
        raise ValueError(f"unknown {name}")

    def done(self) -> bool:
        return False


def _script(*turns):
    steps = iter(turns)

    def responder(session: EchoSession) -> Turn:
        return next(steps)(session)

    return responder


def _py(code):
    return lambda s: s.new_call("python", {"code": code})


def _finish(summary):
    return lambda s: s.new_call("finish", {"summary": summary, "outcome": "success"})


def _task():
    ctx = EpisodeContext(action_spec=SPEC)
    return CodeTask(context=ctx, bridge=CounterBridge(), episode_id="pyrua-lean-ep")


def _pyrua_lean_agent(responder):
    backend = create_backend("echo", {"responder": responder})
    return build(backend, agent_id="pyrua_lean")


def test_pyrua_lean_agent_composes_cell_and_finishes():
    # The lean habit: one cell composes several primitives with a local check.
    responder = _script(
        _py("print(robot.add(2)); print('total', robot.value())"),
        _py("print(robot.add(1)); print('total', robot.value())"),
        _finish("counter is at 3"),
    )
    task = _task()
    result = run(task, agent=_pyrua_lean_agent(responder), backend="echo")
    assert result.stop_reason == "finished"
    assert result.answer == "counter is at 3"
    assert task.bridge.value_ == 3
    assert ("add", (2,), {}) in task.bridge.calls
    assert result.steps == 3  # two python cells + finish


def test_pyrua_lean_agent_reports_identity_and_sandbox():
    # The kernel starts lazily on the first cell, so run a cell before finishing.
    result = run(_task(), agent=_pyrua_lean_agent(_script(_py("pass"), _finish("done"))), backend="echo")
    assert result.summary["agent"] == "pyrua_lean"
    assert "landlock" in result.summary["sandbox"]


def test_pyrua_lean_agent_respects_call_budget():
    responder = _script(_py("robot.add(1)"), _py("robot.add(1)"), _py("robot.add(1)"),
                        _finish("never reached"))
    result = run(_task(), agent=_pyrua_lean_agent(responder), backend="echo",
                 limits=Limits(max_policy_calls=2))
    assert result.stop_reason == "budget_exhausted"
    assert result.steps == 2


def test_pyrua_lean_build_returns_agent():
    backend = create_backend("echo", {"responder": _script(_finish("done"))})
    agent = build(backend, agent_id="pyrua_lean")
    assert isinstance(agent, PyruaLeanAgent)
    assert agent.agent_id == "pyrua_lean"
