"""End-to-end tests for the uni_robot_agent agent (:mod:`hiagent.agents.uni_robot_agent`).

The ``echo`` backend plays the model and stub host tools play the MCP servers (a robot body with the
Clean four-tool baseline), so the whole discover -> capture -> move -> hold -> finish loop runs
offline. They prove the self-contained engine drives the agent to ``finish``, that a
``get_observation`` image flows into a later ``camera:``/``image:`` reference, and that the agent
builds through its own ``build``.
"""
from __future__ import annotations

from hiagent.agents.uni_robot_agent import UniRobotAgent, UniRobotAgentConfig, build
from hiagent.backends.model.base import Image, Text, ToolDef
from hiagent.backends.model.echo import EchoBackend
from hiagent.run import CodeTask, Limits, run
from hiagent.tools.base import HostTool
from hiagent.types import ActionSpec, EpisodeContext, Observation

PNG = b"\x89PNG\r\n\x1a\n"
SPEC = ActionSpec(size=2, low=(-1.0, -1.0), high=(1.0, 1.0), names=("dx", "dy"), description="move")


class _StubTool(HostTool):
    """A host tool that records its calls and returns a fixed response."""

    def __init__(self, name, parts, failed=False):
        self.definition = ToolDef(name=name, description=f"{name} tool",
                                  input_schema={"type": "object", "properties": {}})
        self._parts = parts
        self._failed = failed
        self.calls: list = []

    def call(self, arguments, observation):
        self.calls.append((arguments, observation))
        return list(self._parts), self._failed


class _CaptureTool(HostTool):
    """A capture_scene tool whose ``image`` argument is a camera/image reference."""

    def __init__(self):
        self.definition = ToolDef(
            name="capture_scene", description="Capture the current scene without advancing control.",
            input_schema={"type": "object",
                          "properties": {"image": {"format": "image"}}})
        self.resolved: list = []

    def call(self, arguments, observation):
        from hiagent.tools.mcp import resolve_image
        ref = resolve_image(arguments["image"], observation)
        self.resolved.append(ref)
        return [Text("captured scene")], False


def _tools():
    describe = _StubTool("describe_robot", [Text('{"cameras":["front"],"action_mode":"delta"}')])
    observe = _StubTool("get_observation", [Text("scene"), Image(PNG, "image/png")])
    capture = _CaptureTool()
    move = _StubTool("move", [Text("executed 1 move")])
    hold = _StubTool("hold", [Text("held")])
    return describe, observe, capture, move, hold


def _script():
    """A responder walking describe -> observe -> capture(camera:front) -> move -> hold -> finish."""
    steps = [
        ("describe_robot", {}),
        ("get_observation", {}),
        ("capture_scene", {"image": "camera:front"}),
        ("move", {"mode": "delta", "actions": [[0.1, 0.1]]}),
        ("hold", {}),
        ("finish", {"summary": "done", "outcome": "success"}),
    ]
    it = iter(steps)

    def responder(session):
        name, args = next(it)
        return session.new_call(name, args)

    return responder


def test_uni_robot_agent_episode_runs_discover_capture_move_hold_finish():
    describe, observe, capture, move, hold = _tools()
    agent = build(EchoBackend({"responder": _script()}))
    ctx = EpisodeContext(action_spec=SPEC, cameras=("front",))
    summary = agent.run_episode(ctx, bridge=None, limits=Limits(),
                                tools=[describe, observe, capture, move, hold])
    assert summary["stop_reason"] == "finished"
    assert summary["agent"] == "uni_robot_agent"
    assert summary["answer"] == "done"
    assert summary["finish"] == {"summary": "done", "outcome": "success"}
    # every stub tool was reached: the full discover -> capture -> move -> hold loop ran
    assert describe.calls and observe.calls and capture.resolved and move.calls and hold.calls
    # the capture call resolved the live get_observation image, not an empty frame
    assert capture.resolved and capture.resolved[0].startswith("data:image/png;base64,")


class _Bridge:
    def observe(self):
        return Observation(instruction="pick up the cup")

    def done(self):
        return False


def test_run_drives_uni_robot_agent_with_a_bridge():
    describe, observe, capture, move, hold = _tools()
    agent = build(EchoBackend({"responder": _script()}))
    ctx = EpisodeContext(action_spec=SPEC, cameras=("front",))
    task = CodeTask(context=ctx, bridge=_Bridge(), episode_id="ep1")
    result = run(task, agent=agent, backend="echo", tools=[describe, observe, capture, move, hold])
    assert result.stop_reason == "finished"
    assert result.answer == "done"
    assert result.steps == 6  # five MCP calls plus finish


def test_build_returns_self_contained_engine():
    agent = build(EchoBackend({"responder": _script()}))
    assert isinstance(agent, UniRobotAgent)
    assert isinstance(agent.config, UniRobotAgentConfig)
    assert "describe_robot" in agent.prompt
