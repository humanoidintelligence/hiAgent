"""Offline end-to-end test for the ``roborsi`` agent (:mod:`hiagent.agents.roborsi`).

The ``echo`` backend plays the model and stub host tools play the MCP servers (a robot body and a
perception tool), so the whole discover -> observe -> perceive -> act -> finish loop runs offline:
no model, no robot, no network. It proves RoboRSI's own self-contained tool-call engine drives to
``finish``, that ``get_observation`` images flow into a later ``camera:`` reference, and that the
agent builds from its own ``build`` (not via the registry).
"""
from __future__ import annotations

from hiagent.agents.roborsi import RoborsiAgent, build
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


class _PerceptionTool(HostTool):
    """A perception tool whose ``image`` argument is a camera/image reference."""

    def __init__(self):
        self.definition = ToolDef(
            name="detect", description="Find an object.",
            input_schema={"type": "object",
                          "properties": {"image": {"format": "image"}, "label": {"type": "string"}}})
        self.resolved: list = []

    def call(self, arguments, observation):
        from hiagent.tools.mcp import resolve_image
        ref = resolve_image(arguments["image"], observation)
        self.resolved.append(ref)
        return [Text(f"found {arguments['label']}")], False


def _tools():
    describe = _StubTool("describe_robot", [Text('{"cameras":["front"],"action_mode":"delta"}')])
    observe = _StubTool("get_observation", [Text("scene"), Image(PNG, "image/png")])
    send = _StubTool("send_actions", [Text("executed 1 action")])
    detect = _PerceptionTool()
    return describe, observe, send, detect


def _script():
    """A responder that walks describe -> observe -> detect(camera:front) -> send -> finish."""
    steps = [
        ("describe_robot", {}),
        ("get_observation", {}),
        ("detect", {"image": "camera:front", "label": "cup"}),
        ("send_actions", {"mode": "delta", "actions": [[0.1, 0.1]]}),
        ("finish", {"summary": "done", "outcome": "success"}),
    ]
    it = iter(steps)

    def responder(session):
        name, args = next(it)
        return session.new_call(name, args)

    return responder


def _agent():
    return build(EchoBackend({"responder": _script()}))


def test_roborsi_build_is_self_contained_engine():
    # roborsi keeps its own tool-call engine (RoborsiAgent), not an import of ToolCallsAgent/RpentAgent.
    agent = _agent()
    assert isinstance(agent, RoborsiAgent)
    assert "describe_robot" in agent.prompt


def test_roborsi_episode_runs_discover_observe_perceive_act_finish():
    describe, observe, send, detect = _tools()
    agent = _agent()
    ctx = EpisodeContext(action_spec=SPEC, cameras=("front",))
    summary = agent.run_episode(ctx, bridge=None, limits=Limits(),
                                tools=[describe, observe, send, detect])
    assert summary["agent"] == "roborsi"
    assert summary["stop_reason"] == "finished"
    assert summary["answer"] == "done"
    assert summary["finish"] == {"summary": "done", "outcome": "success"}
    assert describe.calls and observe.calls and send.calls
    # the detect call resolved the live get_observation image, not an empty frame
    assert detect.resolved and detect.resolved[0].startswith("data:image/png;base64,")


class _Bridge:
    def observe(self):
        return Observation(instruction="pick up the cup")

    def done(self):
        return False


def test_roborsi_runs_through_run_with_a_bridge():
    describe, observe, send, detect = _tools()
    agent = _agent()
    ctx = EpisodeContext(action_spec=SPEC, cameras=("front",))
    task = CodeTask(context=ctx, bridge=_Bridge(), episode_id="ep1")
    result = run(task, agent=agent, backend="echo", tools=[describe, observe, send, detect])
    assert result.stop_reason == "finished"
    assert result.answer == "done"
    assert result.steps == 5  # four MCP calls plus finish
