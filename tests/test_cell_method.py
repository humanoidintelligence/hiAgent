"""The tier-B cell agent end to end through ``hiagent.run.run``.

A scripted echo backend plays the model: it emits ``python`` tool calls whose code calls the
``robot`` proxy, then ``finish``. A fake :class:`Bridge` plays the task's world (a counter the
cell moves). This exercises the whole code-driven path: run() dispatch to run_episode, the kernel
subprocess, call forwarding to the bridge, and the finish summary. No model, MCP or robot.
"""
from __future__ import annotations

from hiagent.agents import build_agent, get_agent
from hiagent.backends.model.base import Turn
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
    return CodeTask(context=ctx, bridge=CounterBridge(), episode_id="cell-ep")


def _code_writes_agent(responder):
    from hiagent.backends.model.base import create_backend
    backend = create_backend("echo", {"responder": responder})
    return build_agent("code_writes", backend, agent_id="code_writes")


def test_code_writes_agent_runs_cells_and_finishes():
    responder = _script(
        _py("print(robot.add(2))"),
        _py("print(robot.add(1)); print('total', robot.value())"),
        _finish("counter is at 3"),
    )
    task = _task()
    result = run(task, agent=_code_writes_agent(responder), backend="echo")
    assert result.stop_reason == "finished"
    assert result.answer == "counter is at 3"
    assert task.bridge.value_ == 3
    assert ("add", (2,), {}) in task.bridge.calls
    assert result.steps == 3  # two python cells + finish


def test_code_writes_agent_reports_identity_and_sandbox():
    # The kernel starts lazily on the first cell, so run a cell before finishing.
    result = run(_task(), agent=_code_writes_agent(_script(_py("pass"), _finish("done"))), backend="echo")
    assert result.summary["agent"] == "code_writes"
    assert "landlock" in result.summary["sandbox"]


def test_code_writes_agent_respects_call_budget():
    responder = _script(_py("robot.add(1)"), _py("robot.add(1)"), _py("robot.add(1)"),
                        _finish("never reached"))
    result = run(_task(), agent=_code_writes_agent(responder), backend="echo",
                 limits=Limits(max_policy_calls=2))
    assert result.stop_reason == "budget_exhausted"
    assert result.steps == 2


def test_cell_registered():
    spec = get_agent("code_writes")
    assert spec.name == "code_writes"
    assert spec.wired is True
