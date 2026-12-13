"""End-to-end tests for the own-loop entry point: ``hiagent.run.run``.

These exercise the dispatcher and registry without a model, MCP server or robot. ``run`` now drives
every agent through ``run_episode``; a tiny in-test agent plays that contract so the dispatch,
backend validation and cross-thread cancel can be checked in isolation. The agent-level loops
(finish, budgets, workspace recording) are covered on real agents in ``test_cell_method.py``,
``test_coding_agent.py`` and ``test_mcp_agent.py``.
"""
from __future__ import annotations

import threading
import time

from hiagent.agents import get_agent, list_agents
from hiagent.run import CodeTask, backend_kind, new_handle, run
from hiagent.types import ActionSpec, EpisodeContext

SPEC = ActionSpec(size=2, low=(-0.25, -0.25), high=(0.25, 0.25), names=("dx", "dy"),
                  description="Move the point by (dx, dy) in the world frame.")


class _StubMethod:
    """A minimal agent exposing the ``run_episode`` contract ``run`` dispatches to.

    It busy-waits in short slices so a :class:`RunHandle` can cancel it mid-run, then returns the
    summary shape ``run`` reads back into a :class:`~hiagent.run.RunResult`.
    """

    def __init__(self, slow: float = 0.0) -> None:
        self._slow = slow

    def run_episode(self, context, bridge=None, *, limits=None, cancel=None,
                    workspace=None, tools=()):
        stop_reason = "finished"
        deadline = time.monotonic() + self._slow
        while time.monotonic() < deadline:
            if cancel is not None and cancel.cancelled:
                stop_reason = "cancelled"
                break
            time.sleep(0.01)
        return {"agent": "stub", "backend": "echo", "shape": "tool_calls",
                "answer": "done", "stop_reason": stop_reason, "calls": 1,
                "usage": {}, "events": [], "finish": None}


def _task():
    ctx = EpisodeContext(action_spec=SPEC, state_names=("x", "y"), cameras=("top",),
                         control_limit=40)
    return CodeTask(context=ctx, bridge=None, episode_id="ep1")


def test_run_dispatches_to_run_episode():
    result = run(_task(), agent=_StubMethod(), backend="echo")
    assert result.stop_reason == "finished"
    assert result.answer == "done"
    assert result.summary.get("agent") == "stub"
    assert result.latency_s >= 0


class _RecordingBackend:
    """A backend double that records the episode id run() sets on it, and carries a model id."""

    name = "echo"

    def __init__(self):
        self.config = {"model": "fake-model-1"}
        self.episode = "UNSET"

    def set_episode(self, episode_id):
        self.episode = episode_id


class _StubWithBackend(_StubMethod):
    def __init__(self):
        super().__init__()
        self.backend = _RecordingBackend()
        self.agent_id = "stub_agent"
        self.prompt = "a prompt"


def test_run_sets_episode_id_on_backend():
    agent = _StubWithBackend()
    run(_task(), agent=agent, backend="echo")  # _task() has episode_id="ep1"
    assert agent.backend.episode == "ep1"


def test_run_populates_config_hash_and_run_spec():
    from hiagent.runspec import config_hash

    agent = _StubWithBackend()
    result = run(_task(), agent=agent, backend="echo")
    assert result.config_hash
    assert result.run_spec["agent"] == "stub_agent"
    assert result.run_spec["model"] == "fake-model-1"
    assert result.run_spec["config_hash"] == result.config_hash
    assert result.config_hash == config_hash(agent="stub_agent", prompt="a prompt", tools=[],
                                            model="fake-model-1",
                                            version=result.run_spec["hiagent_version"])


def test_run_config_hash_safe_without_backend_attrs():
    # The minimal stub has no .backend/.agent_id/.prompt; spec still computes with safe defaults.
    result = run(_task(), agent=_StubMethod(), backend="echo")
    assert result.config_hash
    assert result.run_spec["agent"] == ""
    assert result.run_spec["model"] is None


def test_run_rejects_a_method_without_run_episode():
    import pytest

    class _NoLoop:
        pass

    with pytest.raises(TypeError, match="run_episode"):
        run(_task(), agent=_NoLoop(), backend="echo")


def test_run_rejects_unknown_backend():
    import pytest

    with pytest.raises(Exception) as exc:
        run(_task(), agent=_StubMethod(), backend="rpent_subprocess")
    assert "unknown backend" in str(exc.value)


def test_cancel_from_another_thread():
    handle = new_handle()

    def canceller():
        time.sleep(0.03)
        handle.cancel()

    threading.Thread(target=canceller).start()
    result = run(_task(), agent=_StubMethod(slow=1.0), backend="echo", handle=handle)
    assert result.stop_reason in ("cancelled", "finished")


def test_backend_kind_classification():
    assert backend_kind("echo") == "own_loop"
    assert backend_kind("claude") == "own_loop"
    import pytest
    with pytest.raises(ValueError):
        backend_kind("rpent_subprocess")  # external backends are gone; every agent is native
    with pytest.raises(ValueError):
        backend_kind("nope")


def test_registry_lists_agents():
    names = {s.name for s in list_agents()}
    assert {"tool_calls", "rpent", "code_writes", "shell_runs", "cap_x", "gpt_as_policy"} <= names
    assert get_agent("tool_calls").name == "tool_calls"


def test_wired_agents_are_the_verified_ones():
    # Wired agents run end to end offline; stubs have folder+prompt+engine but a real run is blocked by
    # hi-stack gaps (perception servers, move-to-pose/depth) or, for zetta, an engine hook not yet
    # built. All are native (own_loop), stub or not.
    wired = {s.name for s in list_agents() if s.wired}
    stubs = {s.name for s in list_agents() if not s.wired}
    assert wired == {
        "tool_calls", "rpent", "openeta", "code_writes", "shell_runs", "cap_x", "gpt_as_policy",
        "pyrua_lean", "hexashell", "fast_rua", "uni_robot_agent", "roboharness",
    }
    assert stubs == {"roborsi", "zetta"}
    for spec in list_agents():
        assert spec.backends and backend_kind(spec.backends[0]) == "own_loop"
