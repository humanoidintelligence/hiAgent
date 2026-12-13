"""The tier-C coding-agent agent end to end through ``hiagent.run.run``.

A scripted echo backend plays the model: it writes files, runs shell, reads back, then finishes. A
persistent :class:`Workspace` is shared across two runs to exercise a campaign (skills/memory carry
over). No model, MCP or robot. spawn_agent is checked with a stub runner.
"""
from __future__ import annotations

from hiagent.agents import build_agent, get_agent
from hiagent.backends.model.base import Turn, create_backend
from hiagent.backends.model.echo import EchoSession
from hiagent.run import CodeTask, run
from hiagent.types import ActionSpec, EpisodeContext
from hiagent.workspace import Workspace

SPEC = ActionSpec(size=1, description="n/a for coding agent")


def _script(*turns):
    steps = iter(turns)

    def responder(session: EchoSession) -> Turn:
        return next(steps)(session)

    return responder


def _tool(name, args):
    return lambda s: s.new_call(name, args)


def _finish(summary):
    return lambda s: s.new_call("finish", {"summary": summary, "outcome": "success"})


def _task():
    return CodeTask(context=EpisodeContext(action_spec=SPEC), bridge=None, episode_id="coding-ep")


def _method(responder, agent_id="shell_runs", spawn_runner=None):
    backend = create_backend("echo", {"responder": responder})
    return build_agent("shell_runs", backend, agent_id=agent_id, spawn_runner=spawn_runner)


def test_write_shell_and_read_cycle(tmp_path):
    ws = Workspace.create(tmp_path / "ws", task="Create greeting.txt with 'hi'.")
    responder = _script(
        _tool("write_file", {"path": "greeting.txt", "content": "hi"}),
        _tool("shell", {"command": "cat greeting.txt"}),
        _tool("read_file", {"path": "greeting.txt"}),
        _finish("created greeting"),
    )
    result = run(_task(), agent=_method(responder), backend="echo", workspace=ws)
    assert result.stop_reason == "finished"
    assert result.answer == "created greeting"
    assert (ws.root / "greeting.txt").read_text() == "hi"
    assert result.steps == 4


def test_path_escape_is_refused(tmp_path):
    ws = Workspace.create(tmp_path / "ws")
    responder = _script(
        _tool("write_file", {"path": "../escape.txt", "content": "x"}),
        _finish("tried to escape"),
    )
    result = run(_task(), agent=_method(responder), backend="echo", workspace=ws)
    assert result.events[0]["is_error"] is True
    assert not (tmp_path / "escape.txt").exists()


def test_campaign_state_persists_across_runs(tmp_path):
    ws = Workspace.create(tmp_path / "ws")
    first = _script(_tool("write_file", {"path": "skills/move.py", "content": "# reusable"}),
                    _finish("saved a skill"))
    r1 = run(_task(), agent=_method(first), backend="echo", workspace=ws)
    assert r1.summary["campaign"] is False  # nothing carried in on the first run

    # A fresh run on the same workspace sees the skill from the first.
    second = _script(_tool("read_file", {"path": "skills/move.py"}), _finish("reused the skill"))
    ws2 = Workspace.create(tmp_path / "ws")  # same root
    r2 = run(_task(), agent=_method(second), backend="echo", workspace=ws2)
    assert r2.summary["campaign"] is True
    assert r2.stop_reason == "finished"
    assert (ws.root / "skills" / "move.py").read_text() == "# reusable"


def test_spawn_agent_invokes_the_runner(tmp_path):
    ws = Workspace.create(tmp_path / "ws")
    seen = []

    def runner(task, options):
        seen.append((task, dict(options)))
        return "subtask done"

    responder = _script(_tool("spawn_agent", {"task": "do a subtask"}), _finish("delegated"))
    result = run(_task(), agent=_method(responder, spawn_runner=runner), backend="echo", workspace=ws)
    assert result.stop_reason == "finished"
    assert seen == [("do a subtask", {})]


def test_shell_timeout_reported(tmp_path):
    ws = Workspace.create(tmp_path / "ws")
    responder = _script(_tool("shell", {"command": "sleep 5", "timeout_s": 0.2}),
                        _finish("timed out"))
    result = run(_task(), agent=_method(responder), backend="echo", workspace=ws)
    assert result.events[0]["is_error"] is True


def test_shell_runs_registered():
    spec = get_agent("shell_runs")
    assert spec.name == "shell_runs"
    assert spec.wired is True
