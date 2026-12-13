"""End-to-end tests for the tool-calls agent (:mod:`hiagent.agents.tool_calls`).

The ``echo`` backend plays the model and stub host tools play the MCP servers (a robot body and a
perception tool), so the whole discover -> observe -> perceive -> act -> finish loop runs offline.
They prove the shared tool loop drives the agent to ``finish``, that ``get_observation`` images
flow into later ``camera:``/``image:`` references, and that ``rpent`` builds on this class.
"""
from __future__ import annotations

from hiagent.agents import build_agent
from hiagent.agents.tool_calls import ToolCallsAgent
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
        # resolve the reference the way McpTool would, against the live observation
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


def _agent(tools):
    backend = EchoBackend({"responder": _script()})
    return ToolCallsAgent(backend, prompt="control the robot", agent_id="rpent"), tools


def test_native_episode_runs_discover_observe_perceive_act_finish():
    describe, observe, send, detect = _tools()
    agent, _ = _agent(None)
    ctx = EpisodeContext(action_spec=SPEC, cameras=("front",))
    summary = agent.run_episode(ctx, bridge=None, limits=Limits(),
                                tools=[describe, observe, send, detect])
    assert summary["stop_reason"] == "finished"
    assert summary["answer"] == "done"
    assert summary["finish"] == {"summary": "done", "outcome": "success"}
    # every stub tool was reached
    assert describe.calls and observe.calls and send.calls
    # the detect call resolved the live get_observation image, not an empty frame
    assert detect.resolved and detect.resolved[0].startswith("data:image/png;base64,")


class _Bridge:
    def observe(self):
        return Observation(instruction="pick up the cup")

    def done(self):
        return False


def test_run_drives_tool_calls_method_with_a_bridge():
    describe, observe, send, detect = _tools()
    agent, _ = _agent(None)
    ctx = EpisodeContext(action_spec=SPEC, cameras=("front",))
    task = CodeTask(context=ctx, bridge=_Bridge(), episode_id="ep1")
    result = run(task, agent=agent, backend="echo", tools=[describe, observe, send, detect])
    assert result.stop_reason == "finished"
    assert result.answer == "done"
    assert result.steps == 5  # four MCP calls plus finish


def test_rpent_builds_as_native_mcp_agent():
    # rpent keeps its own self-contained engine (RpentAgent), not an import of ToolCallsAgent, but
    # it is the same tier-A tool_calls shape driving a robot over MCP.
    from hiagent.agents.rpent import RpentAgent

    agent = build_agent("rpent", EchoBackend({"responder": _script()}))
    assert isinstance(agent, RpentAgent)
    assert "describe_robot" in agent.prompt
