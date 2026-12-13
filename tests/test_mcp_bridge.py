"""The :class:`hiagent.tools.mcp_bridge.McpBridge` cell shim, offline.

A cell agent (``hexashell``) is driven by the ``echo`` backend; its ``robot.*`` calls go through an
:class:`McpBridge` holding stub MCP host tools (a robot body and a perception tool), so the whole
cell -> bridge -> MCP-tool path runs with no model, MCP or robot. These prove positional-argument
binding against a tool's schema, JSON decoding of a result, that observation images flow into a
later ``camera:`` reference, and that an unknown tool, a failed tool and an ended episode surface as
the cell errors/stop the kernel expects.
"""
from __future__ import annotations

import pytest

from hiagent.agents.hexashell import build
from hiagent.backends.model.base import Image, Text, ToolDef
from hiagent.backends.model.echo import EchoSession
from hiagent.run import CodeTask, run
from hiagent.sandbox.host import CallFailed, Stop
from hiagent.tools.base import HostTool
from hiagent.tools.mcp_bridge import McpBridge
from hiagent.types import ActionSpec, EpisodeContext

PNG = b"\x89PNG\r\n\x1a\n"
SPEC = ActionSpec(size=2, names=("dx", "dy"), description="move")


class _StubTool(HostTool):
    """A host tool recording its calls and returning fixed parts."""

    def __init__(self, name, schema, parts, failed=False):
        self.definition = ToolDef(name=name, description=f"{name} tool", input_schema=schema)
        self._parts = parts
        self._failed = failed
        self.calls: list = []

    def call(self, arguments, observation):
        self.calls.append(dict(arguments))
        return list(self._parts), self._failed


class _Detect(HostTool):
    """A perception tool whose ``image`` argument is a camera/image reference."""

    def __init__(self):
        self.definition = ToolDef(
            name="detect", description="Find an object.",
            input_schema={"type": "object",
                          "properties": {"image": {"format": "image"}, "label": {"type": "string"}}})
        self.resolved: list = []

    def call(self, arguments, observation):
        from hiagent.tools.mcp import resolve_image
        self.resolved.append(resolve_image(arguments["image"], observation))
        return [Text(f"found {arguments['label']}")], False


def _body_tools():
    observe = _StubTool("get_observation", {"type": "object", "properties": {}},
                        [Text("scene"), Image(PNG, "image/png")])
    send = _StubTool("send_actions",
                     {"type": "object",
                      "properties": {"mode": {"type": "string"}, "actions": {"type": "array"}}},
                     [Text('{"ok": true, "steps": 1}')])
    return observe, send, _Detect()


def _script(*turns):
    steps = iter(turns)

    def responder(session: EchoSession):
        return next(steps)(session)

    return responder


def _py(code):
    return lambda s: s.new_call("python", {"code": code})


def _finish(summary):
    return lambda s: s.new_call("finish", {"summary": summary, "outcome": "success"})


def _run(bridge, responder):
    from hiagent.backends.model.base import create_backend
    backend = create_backend("echo", {"responder": responder})
    agent = build(backend, agent_id="hexashell")
    task = CodeTask(context=EpisodeContext(action_spec=SPEC), bridge=bridge, episode_id="bridge-ep")
    return run(task, agent=agent, backend="echo")


def test_positional_binding_and_json_decode():
    observe, send, detect = _body_tools()
    bridge = McpBridge([observe, send, detect], instruction="do it", cameras=["front"])
    # positional args bind to schema order: mode, actions
    result = _run(bridge, _script(
        _py("r = robot.send_actions('delta', [[0.1, 0.2]]); print(r['steps'])"),
        _finish("sent"),
    ))
    assert result.stop_reason == "finished"
    assert send.calls == [{"mode": "delta", "actions": [[0.1, 0.2]]}]


def test_observation_image_flows_into_camera_reference():
    observe, send, detect = _body_tools()
    bridge = McpBridge([observe, send, detect], instruction="find cup", cameras=["front"])
    result = _run(bridge, _script(
        _py("robot.get_observation()"),
        _py("print(robot.detect(image='camera:front', label='cup'))"),
        _finish("found"),
    ))
    assert result.stop_reason == "finished"
    assert detect.resolved and detect.resolved[0].startswith("data:image/png;base64,")


def test_unknown_tool_is_a_cell_error_not_a_crash():
    observe, send, detect = _body_tools()
    bridge = McpBridge([observe, send, detect], instruction="x")
    # The cell catches CallFailed as a normal Python exception and keeps going to finish.
    result = _run(bridge, _script(
        _py("try:\n    robot.no_such_tool()\nexcept Exception as e:\n    print('caught', type(e).__name__)"),
        _finish("ok"),
    ))
    assert result.stop_reason == "finished"


def test_failed_tool_raises_callfailed():
    bad = _StubTool("send_actions", {"type": "object", "properties": {"mode": {"type": "string"}}},
                    [Text("joint limit")], failed=True)
    bridge = McpBridge([bad], instruction="x")
    with pytest.raises(CallFailed):
        bridge.call("send_actions", ("delta",))


def test_end_episode_stops_the_next_call():
    observe, send, detect = _body_tools()
    bridge = McpBridge([observe, send, detect], instruction="x")
    bridge.end_episode("done by referee")
    with pytest.raises(Stop):
        bridge.call("get_observation")


def test_duplicate_tool_names_rejected():
    a = _StubTool("get_observation", {"type": "object", "properties": {}}, [Text("1")])
    b = _StubTool("get_observation", {"type": "object", "properties": {}}, [Text("2")])
    with pytest.raises(ValueError, match="unique"):
        McpBridge([a, b], instruction="x")
