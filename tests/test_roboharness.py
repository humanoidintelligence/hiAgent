"""The ``roboharness`` coding agent end to end through ``hiagent.run.run``, offline.

A scripted echo backend plays the model: it reads the workspace, writes a tool file, runs shell,
then finishes. A persistent :class:`Workspace` is shared across two runs to exercise a campaign
(skills/memory carry over). No model, MCP or robot. The agent's ``build`` is imported directly, not
through the registry.
"""
from __future__ import annotations

from hiagent.agents.roboharness import RoboharnessAgent, build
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
    return CodeTask(context=EpisodeContext(action_spec=SPEC), bridge=None, episode_id="roboharness-ep")


def _agent(responder, agent_id="roboharness", spawn_runner=None):
    backend = create_backend("echo", {"responder": responder})
    return build(backend, agent_id=agent_id, spawn_runner=spawn_runner)


def test_build_returns_roboharness_agent():
    backend = create_backend("echo", {"responder": _script()})
    agent = build(backend)
    assert isinstance(agent, RoboharnessAgent)
    assert "coding project" in agent.prompt  # the RoboHarness recipe, not the generic prompt


def test_read_workspace_patch_tool_and_finish(tmp_path):
    ws = Workspace.create(tmp_path / "ws", task="Move the arm using the workspace tools.")
    responder = _script(
        _tool("write_file", {"path": "tools/move.py", "content": "# readable, editable tool"}),
        _tool("shell", {"command": "cat tools/move.py"}),
        _tool("read_file", {"path": "tools/move.py"}),
        _finish("patched a tool and moved"),
    )
    result = run(_task(), agent=_agent(responder), backend="echo", workspace=ws)
    assert result.stop_reason == "finished"
    assert result.answer == "patched a tool and moved"
    assert (ws.root / "tools" / "move.py").read_text() == "# readable, editable tool"
    assert result.steps == 4


def test_path_escape_is_refused(tmp_path):
    ws = Workspace.create(tmp_path / "ws")
    responder = _script(
        _tool("write_file", {"path": "../escape.txt", "content": "x"}),
        _finish("tried to escape"),
    )
    result = run(_task(), agent=_agent(responder), backend="echo", workspace=ws)
    assert result.events[0]["is_error"] is True
    assert not (tmp_path / "escape.txt").exists()


def test_campaign_state_persists_across_runs(tmp_path):
    ws = Workspace.create(tmp_path / "ws")
    first = _script(_tool("write_file", {"path": "skills/pick.md", "content": "# reusable skill"}),
                    _finish("saved a skill"))
    r1 = run(_task(), agent=_agent(first), backend="echo", workspace=ws)
    assert r1.summary["campaign"] is False

    second = _script(_tool("read_file", {"path": "skills/pick.md"}), _finish("reused the skill"))
    ws2 = Workspace.create(tmp_path / "ws")  # same root
    r2 = run(_task(), agent=_agent(second), backend="echo", workspace=ws2)
    assert r2.summary["campaign"] is True
    assert r2.stop_reason == "finished"
    assert (ws.root / "skills" / "pick.md").read_text() == "# reusable skill"
